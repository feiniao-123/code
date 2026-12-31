"""Replay a verified ADD-only archive, without loading models or answering questions."""
import argparse
import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from memoryr2_v1.memory import MemoryBank
from memoryr2_v1.retention import RetentionStudy, audit_sources, coverage, oracle_view, source_ids, stored_details


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_archive(root, count):
    logs = rows(root / "image_logs/qwen_extractor_checkpoint-0014_val.jsonl")
    ck = root / "grpo/checkpoint-0014-validated"
    snapshot = json.loads((ck / "conv-44-final-memory.json").read_text(encoding="utf-8"))
    records = list(snapshot["records"].values())
    if (snapshot.get("recovery") or snapshot["memory_version"] != len(records)
            or snapshot["next_memory_number"] != len(records) + 1
            or any(r["created_chunk"] != r["updated_chunk"] for r in records)):
        raise ValueError("Archive is not an ADD-only text-budget run")
    accepted = {r["fact_id"] for r in records}
    chunks = []
    check = MemoryBank(snapshot["sample_id"], 5, None, count, snapshot["tokens_used"])
    for x in logs:
        match = re.search(r"^Session time: (.+)$", x["model_input"], re.M)
        if not match or x["sample_id"] != check.sample_id or x["session_id"] != len(chunks) + 1:
            raise ValueError("Unexpected extraction stream")
        facts = x["accepted_facts"]
        writes = [f for f in facts if f["fact_id"] in accepted]
        for fact in writes:
            check.apply({"operation": "ADD"}, fact, set(), x["chunk_sign"], "replay")
        chunks.append(dict(turns=x["dialogue"], session_id=x["session_id"], session_time=match[1].strip(),
                           chunk_sign=x["chunk_sign"], facts=facts, writes=writes))
    def signature(record):
        return tuple(record[k] for k in ("memory_id", "created_chunk", "fact_id", "fact_text", "sources"))
    if (list(map(signature, check.records.values())) != list(map(signature, records))
            or check.tokens_used != snapshot["tokens_used"]):
        raise ValueError("Source, text, order or tokenizer mismatch")
    questions = []
    for row in rows(ck / "validation_results.jsonl"):
        q = row.get("terminal_memory") or row
        questions.append(dict(qa_sign=q["qa_sign"], answer=q["reference"], category=q["category"],
                              evidence_ids=q["expected_evidence"]))
    return chunks, questions


def replay(chunks, questions, count, budget, fraction, seeds):
    bank = MemoryBank("conv-44", 5, None, count, budget)
    study = RetentionStudy(["core", "raw", "residual"], fraction)
    randoms = [RetentionStudy(["random"], fraction, seed) for seed in range(seeds)]
    for chunk in chunks:
        for fact in chunk["writes"]:
            event = bank.apply({"operation": "ADD"}, fact, set(), chunk["chunk_sign"], "replay")
            if event["error"] and not event["budget_overflow"]:
                raise ValueError(event["error"])
        for run in [study, *randoms]:
            run.observe(bank, chunk["turns"], chunk["session_id"], chunk["session_time"])

    # All writes have finished before accessing any QA labels.
    def score(view, mode, seed=None):
        ids = source_ids(view.records.values())
        return dict(budget=budget, mode=mode, seed=seed, fraction=fraction, tokens=view.tokens_used,
                    quote_tokens=view.tokens_used - (0 if mode == "raw" else bank.tokens_used),
                    records=len(view.records), **coverage(questions, ids), **stored_details(chunks, questions, view))

    for mode in study.modes:
        yield score(study.view(bank, mode), mode)
    for run in randoms:
        yield score(run.view(bank, "random"), "random", run.seed)
    gold = {s for q in questions if q["category"] != 5 and q["answer"] for s in q["evidence_ids"]}
    yield score(oracle_view(bank, chunks, gold, study.capacity(bank)), "oracle")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--archive", type=Path, default=HERE.parents[1] / "myself_v1/memoryr2_fixed_20261211_223016_logs")
    p.add_argument("--out", type=Path, default=HERE.parent / "memory_audit/retention_20261224")
    p.add_argument("--budgets", nargs="+", type=int, default=[2000, 4000, 8000, 12000])
    p.add_argument("--fraction", type=float, default=.25)
    p.add_argument("--seeds", type=int, default=20)
    args = p.parse_args()
    if args.seeds < 1 or min(args.budgets) < 1:
        p.error("Seeds and budgets must be positive")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    @lru_cache(maxsize=4096)
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    chunks, questions = read_archive(args.archive, count)
    flags = [flag for chunk in chunks for flag in audit_sources(chunk["turns"], chunk["facts"])]
    results = [row for budget in args.budgets
               for row in replay(chunks, questions, count, budget, args.fraction, args.seeds)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "source_flags.json").write_text(json.dumps(flags, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.out / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {len(chunks)} sessions, {len(flags)} source flags. Storage only: {args.out}")


if __name__ == "__main__":
    main()
