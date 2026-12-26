from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from prepare_locomo import SPLIT_IDS

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from memoryr2_v1.data import load_locomo
from memoryr2_v1.json_utils import normalize_dia_id, valid_fact_fields
from memoryr2_v1.prompts import build_extractor_prompt, build_manager_prompt


def surface(tokens):
    return " ".join(token.text for token in sorted(tokens, key=lambda item: item.i)
                    if not token.is_punct) or 0


def split_fields(doc, subject):
    root = next((token for token in doc if token.dep_ == "ROOT"), None)
    if root is None or root.pos_ not in {"VERB", "AUX"}:
        return None
    heads = list(root.children)
    subject_head = next((token for token in heads if token.dep_ in {"nsubj", "nsubjpass"}), None)
    modifiers = {"amod", "poss", "nummod", "acl", "relcl"}
    objects = [token for token in heads if token.dep_ in {"dobj", "obj", "dative", "attr"}]
    nominal_heads = ([subject_head] if subject_head is not None else []) + objects
    attribute = [token for head in nominal_heads for child in head.children
                 if child.dep_ in modifiers for token in child.subtree]
    attributes = set(attribute)

    def part(deps):
        return surface({token for child in heads if child.dep_ in deps
                        for token in child.subtree if token not in attributes})

    return {
        "subject": subject.strip(),
        "predicate": surface([root, *(token for token in heads
                             if token.dep_ in {"aux", "auxpass", "neg", "prt"})]),
        "object": part({"dobj", "obj", "dative", "attr"}),
        "attributive": surface(attributes),
        "adverbial": part({"advmod", "advcl", "prep", "npadvmod", "tmod"}),
        "complement": part({"acomp", "oprd", "xcomp", "ccomp"}),
    }


def extractor_examples(raw, conversations, nlp, overrides):
    for entry in raw:
        sample_id = entry["sample_id"]
        for chunk in conversations[sample_id]["chunks"]:
            session_id = chunk["session_id"]
            sources = {normalize_dia_id(turn["dia_id"]): turn for turn in chunk["turns"]}
            observation = entry.get("observation", {}).get(f"session_{session_id}_observation", {})
            facts = []
            for subject, claims in observation.items():
                for text, raw_ids in claims:
                    raw_ids = raw_ids if isinstance(raw_ids, list) else [raw_ids]
                    ids = list(dict.fromkeys(normalize_dia_id(value) for value in raw_ids))
                    if not ids or any(dia_id not in sources for dia_id in ids):
                        continue
                    fields = overrides.get((sample_id, ids[0], text)) or split_fields(nlp(text), subject)
                    if valid_fact_fields(fields):
                        facts.extend(
                            {"dia_id": dia_id, "fact_text": text, "fact": fields}
                            for dia_id in ids
                        )
            if not facts:
                continue
            yield {
                "sample_id": sample_id, "session_id": session_id,
                "split": chunk["turns"][0]["split"],
                "prompt": build_extractor_prompt(sample_id, chunk),
                "target": {"facts": facts},
                "required_dia_ids": sorted({fact["dia_id"] for fact in facts}),
                "facts": [{**fact, "source_text": sources[fact["dia_id"]]["text"],
                           "session_time": chunk["session_time"], "sample_id": sample_id}
                          for fact in facts],
                "label_source": "locomo_observation_and_dependency_parse",
            }


def manager_examples(row, budget):
    if len(row["facts"]) < 2:
        return
    current, unrelated = row["facts"][:2]
    old_id = f'{row["sample_id"]}-m000001'
    old = {**current, "memory_id": old_id, "created_chunk": row["session_id"], "citation_count": 0,
           "sources": [{"dia_id": current["dia_id"], "session_time": current["session_time"]}]}
    correction = {
        **old, "fact_text": f'Earlier unconfirmed version of: {current["fact_text"]}',
        "sources": [],
    }
    stale = {**old, "fact_text": "An obsolete unverified note that should be removed."}
    for operation, candidates, new_fact, used in (
        ("ADD", [], current, 0),
        ("NOOP", [old], current, 40),
        ("UPDATE", [correction], current, 40),
        ("DELETE", [stale], unrelated, budget),
    ):
        yield {
            "sample_id": row["sample_id"], "session_id": row["session_id"], "split": row["split"],
            "prompt": build_manager_prompt(new_fact, candidates, budget, used),
            "target": {
                "operation": operation,
                "memory_id": old_id if operation in {"UPDATE", "DELETE"} else None,
                "fact_text": new_fact["fact_text"] if operation in {"ADD", "UPDATE"} else "",
                "fact": new_fact["fact"] if operation in {"ADD", "UPDATE"} else {},
                "keep_source_dia_ids": [],
            },
            "label_source": "controlled_operation_example",
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parser-model", default="en_core_web_sm")
    parser.add_argument("--field-overrides", type=Path, help="JSONL with sample_id, dia_id, fact_text and fact")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parent / "configs/train.json",
    )
    args = parser.parse_args()
    import spacy

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    conversations = load_locomo(args.data_dir)
    data_manifest = json.loads(
        (args.data_dir / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    if data_manifest.get("source_sha256") != hashlib.sha256(args.input.read_bytes()).hexdigest():
        parser.error("The input JSON does not match the source used to build the split CSVs.")
    split_ids = data_manifest["split_ids"]
    if {name: set(ids) for name, ids in split_ids.items()} != {
        name: set(ids) for name, ids in SPLIT_IDS.items()
    }:
        parser.error("Regenerate the LoCoMo CSVs with the Memory-R2 split before preparing SFT data.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if set(conversations) != {entry["sample_id"] for entry in raw}:
        parser.error("The LoCoMo JSON and CSVs contain different conversations.")
    overrides = {}
    if args.field_overrides:
        for line in args.field_overrides.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                item = json.loads(line)
                if not valid_fact_fields(item["fact"]):
                    parser.error("Each field override must contain the six valid fact fields.")
                overrides[item["sample_id"], normalize_dia_id(item["dia_id"]), item["fact_text"]] = item["fact"]
    nlp = spacy.load(args.parser_model, exclude=["ner"])
    supervised_ids = set(split_ids["train"]) | set(split_ids["val"])
    extraction = list(extractor_examples(
        (entry for entry in raw if entry["sample_id"] in supervised_ids),
        conversations, nlp, overrides,
    ))
    management = [example for row in extraction for example in manager_examples(row, config["memory_token_budget"])]
    args.output.mkdir(parents=True, exist_ok=True)
    for role, rows in (("extractor", extraction), ("manager", management)):
        for split in ("train", "val"):
            selected = [{key: value for key, value in row.items() if key != "facts"}
                        for row in rows if row["split"] == split]
            if not selected:
                parser.error(f"No examples for {role} {split}.")
            path = args.output / f"{role}_{split}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for row in selected:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{path} {len(selected)} examples")
    source_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    manifest = {
        "source": str(args.input),
        "source_sha256": source_hash,
        "split_manifest": str(args.data_dir / "dataset_manifest.json"),
        "split_ids": split_ids,
        "examples": {
            f"{role}_{split}": sum(row["split"] == split for row in rows)
            for role, rows in (("extractor", extraction), ("manager", management))
            for split in ("train", "val")
        },
        "extractor_labels": (
            "LoCoMo observation fact and evidence annotations, with six structured fields "
            "automatically initialized by spaCy dependency parsing"
        ),
        "field_overrides": (
            {
                "path": str(args.field_overrides),
                "records": len(overrides),
                "sha256": hashlib.sha256(args.field_overrides.read_bytes()).hexdigest(),
            }
            if args.field_overrides else None
        ),
        "manager_labels": (
            "Synthetic ADD, UPDATE, DELETE, and NOOP examples built from annotated session facts. "
            "They are initialization examples, not human-verified gold operation labels."
        ),
        "limitations": [
            "LoCoMo observation annotations are silver supervision.",
            "The six structured fact fields are dependency-parser output unless supplied through --field-overrides.",
            "Audit parser outputs and source support before interpreting extractor SFT as fully gold labelled.",
            "Use RL outcome rewards to refine matcher and memory operation choices.",
        ],
    }
    (args.output / "sft_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

