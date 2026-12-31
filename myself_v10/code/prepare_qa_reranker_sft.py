from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from prepare_locomo import SPLIT_IDS

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from memoryr2_v1.data import get_split_samples, load_locomo
from memoryr2_v1.memory import MemoryBank, QUERY_STOP_WORDS, read_memory_json
from memoryr2_v1.qa_reranker import (
    CANDIDATE_LIMIT, QA_CANDIDATE_METHODS, evidence_ids, qa_reranker_candidates,
    supervised_selection, supporting_details,
)


class LexicalEncoder:
    """Sparse lexical similarity for generating SFT candidates without model weights."""

    class Vector(Counter):
        def __matmul__(self, other):
            return sum(weight * other[token] for token, weight in self.items())

    def cached(self, text):
        words = Counter(re.findall(r"[^\W_]+", text.casefold()))
        for word in words.keys() & QUERY_STOP_WORDS:
            del words[word]
        norm = math.sqrt(sum(value * value for value in words.values())) or 1.0
        return self.Vector({word: value / norm for word, value in words.items()})


def _write_state(record):
    if record is None:
        return None
    return {key: value for key, value in record.items() if key != "citation_count"}


def read_trajectories(paths, epoch, allowed):
    banks = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["epoch"] != epoch or row["role"] != "manager" or row["branch_replay"]:
                    continue
                sample_id = row["sample_id"]
                if sample_id not in allowed:
                    raise ValueError(f"Out-of-split training trace: {sample_id}")
                records = banks[path.parent.name, sample_id]
                event = row["operation_event"]
                affected = event.get("affected_memory_id")
                if not affected or event.get("error"):
                    continue
                # QA updates citation counts outside the write event stream.
                if _write_state(records.get(affected)) != _write_state(event["before"]):
                    raise ValueError(f"Out-of-order or duplicate write in {path}: {event['operation_id']}")
                if event.get("evicted_memory_id"):
                    evicted = event["evicted_memory_id"]
                    if evicted not in records or _write_state(records[evicted]) != _write_state(event["evicted"]):
                        raise ValueError(f"Inconsistent eviction in {path}: {event['operation_id']}")
                    del records[evicted]
                if event["after"] is None:
                    del records[affected]
                else:
                    records[affected] = event["after"]
    for path in paths:
        expected_sizes = {}
        with path.with_name("questions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["epoch"] == epoch:
                    sample_id = row["sample_id"]
                    if sample_id not in allowed or sample_id in expected_sizes:
                        raise ValueError(f"Unexpected trajectory summary in {path}: {sample_id}")
                    expected_sizes[sample_id] = row["memory_records_at_end"]
        for sample_id in allowed:
            if len(banks[path.parent.name, sample_id]) != expected_sizes.get(sample_id):
                raise ValueError(f"Incomplete trajectory for {path.parent.name}, {sample_id}, epoch {epoch}")
    return banks


def read_validation_ranking(path, sample_id, records):
    rankings = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            terminal = row.get("terminal_memory") or row
            if terminal["sample_id"] != sample_id or terminal["stage"] != "terminal_memory":
                raise ValueError(f"Expected final answers from {sample_id} in {path}.")
            ids = terminal["candidate_memory_ids"]
            if any(memory_id not in records for memory_id in ids):
                raise ValueError(f"The validation ranking does not match the memory snapshot: {path}")
            if terminal["qa_sign"] in rankings or len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate question or candidate in {path}.")
            rankings[terminal["qa_sign"]] = ids
    return rankings


def make_rows(conversations, banks, encoder, split, top_k, rankings=None, candidate_method="hybrid"):
    for (trajectory, sample_id), records in sorted(banks.items()):
        memory = MemoryBank(sample_id, 5, encoder, len, 12000)
        memory.records = records
        for qa in conversations[sample_id]["questions"]:
            if not (qa["has_complete_evidence"] or qa["category"] == 5):
                continue
            if rankings is None:
                candidates = qa_reranker_candidates(memory, qa["question"], top_k, candidate_method)
            else:
                candidates = [records[memory_id] for memory_id in rankings.get(qa["qa_sign"], [])]
                if qa["qa_sign"] not in rankings:
                    candidates = qa_reranker_candidates(memory, qa["question"], top_k, candidate_method)
            if not candidates:
                continue
            pool = candidates[:CANDIDATE_LIMIT]
            expected = qa["evidence_ids"]
            answerable = qa["category"] != 5 and bool(qa["answer"])
            details = [
                supporting_details(qa["question"], qa["answer"], expected, record) if answerable else set()
                for record in pool
            ]
            target = supervised_selection(details, top_k)
            if target["selected_memory_ids"]:
                label = "positive"
            elif not answerable or not (set(expected) & evidence_ids(pool)):
                label = "empty"
            else:
                label = "uncertain"
            yield {
                "split": split,
                "sample_id": sample_id,
                "qa_sign": qa["qa_sign"],
                "trajectory": trajectory,
                "question": qa["question"],
                "answerable": answerable,
                "expected_evidence_ids": expected,
                "label": label,
                "target": target,
                "candidates": [
                    {
                        **{key: record[key] for key in ("memory_id", "fact_text", "sources")},
                        "supporting_details": sorted(coverage),
                    }
                    for record, coverage in zip(pool, details, strict=True)
                ],
                "fallback_candidates": [
                    {key: record[key] for key in ("memory_id", "fact_text", "sources")}
                    for record in candidates[CANDIDATE_LIMIT:]
                ],
            }


def main():
    parser = argparse.ArgumentParser(description="Build QA reranker SFT data from completed memory trajectories.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=14)
    parser.add_argument("--ranks", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--validation-memory", type=Path, required=True)
    parser.add_argument("--validation-results", type=Path, help="Reuse the terminal hybrid rankings from validation.")
    parser.add_argument("--candidate-method", choices=QA_CANDIDATE_METHODS, default="hybrid")
    encoder_options = parser.add_mutually_exclusive_group(required=True)
    encoder_options.add_argument("--encoder-path", type=Path, help="Use the production MiniLM encoder.")
    encoder_options.add_argument("--lexical-preview", action="store_true", help="Generate local preview data only.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.ranks)) != len(args.ranks) or min(args.ranks) < 0 or args.epoch < 1:
        parser.error("Expected distinct non-negative ranks and a positive epoch.")
    if not 1 <= args.top_k <= CANDIDATE_LIMIT:
        parser.error(f"--top-k must be between 1 and {CANDIDATE_LIMIT}.")
    if args.validation_results and args.candidate_method != "hybrid":
        parser.error("Regenerate validation candidates when using entity and time supplementation.")
    data = load_locomo(args.data_dir)
    for split, expected in SPLIT_IDS.items():
        actual = {item["sample_id"] for item in get_split_samples(data, split)}
        if actual != set(expected):
            raise ValueError(f"Unexpected {split} split: {sorted(actual)}")
    snapshot = read_memory_json(args.validation_memory)
    if snapshot["sample_id"] != SPLIT_IDS["val"][0]:
        raise ValueError("The validation snapshot must come from conv-44.")
    validation_rankings = (
        read_validation_ranking(args.validation_results, snapshot["sample_id"], snapshot["records"])
        if args.validation_results else None
    )
    paths = [args.rollouts / f"rank-{rank:02d}" / "actions.jsonl" for rank in args.ranks]
    train = read_trajectories(paths, args.epoch, set(SPLIT_IDS["train"]))
    if args.encoder_path:
        from memoryr2_v1.encoder import TextEncoder

        encoder = TextEncoder(args.encoder_path)
    else:
        encoder = LexicalEncoder()
    outputs = {}
    for split, banks in (("train", train), ("val", {("snapshot", snapshot["sample_id"]): snapshot["records"]})):
        rankings = validation_rankings if split == "val" else None
        rows = list(make_rows(data, banks, encoder, split, args.top_k, rankings, args.candidate_method))
        if {row["sample_id"] for row in rows} != set(SPLIT_IDS[split]):
            raise ValueError(f"Missing candidates in the {split} split.")
        outputs[split] = rows

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "memoryr2-qa-reranker-sft-v2",
        "split_ids": {split: SPLIT_IDS[split] for split in outputs},
        "epoch": args.epoch,
        "training_ranks": args.ranks,
        "validation_memory": args.validation_memory.name,
        "candidate_retrieval": {
            "train": "hybrid" if args.encoder_path else "lexical",
            "val": "logged_hybrid" if validation_rankings is not None else (
                "hybrid" if args.encoder_path else "lexical"
            ),
        },
        "candidate_limit": CANDIDATE_LIMIT,
        "candidate_method": args.candidate_method,
        "top_k": args.top_k,
        "labels": "Source-aligned lexical answer details. Unsupported gold-source matches are uncertain.",
        "sha256": {},
        "counts": {},
    }
    for split, rows in outputs.items():
        name = f"qa_reranker_{split}.jsonl"
        payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
        (args.output / name).write_bytes(payload.encode("utf-8"))
        manifest["sha256"][name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        manifest["counts"][split] = {
            "examples": len(rows),
            "labels": dict(Counter(row["label"] for row in rows)),
            "positive_below_top_k": sum(
                any(i > args.top_k for i in row["target"]["selected_memory_ids"]) for row in rows
            ),
        }
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
