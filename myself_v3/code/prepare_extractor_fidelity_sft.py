"""Add independent, controlled detail-preservation examples to extractor SFT data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from memoryr2_v1.prompts import build_extractor_prompt


SAMPLE_ID = "synthetic-cov-fidelity"
NAMES = ("Mira", "Owen", "Leah", "Felix", "Jun", "Nora", "Imani", "Theo")
PROJECTS = (
    ("library archives", "Atlas", "Cedar", "Juniper"),
    ("a ceramics exhibit", "Fern", "Harbor", "Linden"),
    ("a neighborhood observatory", "Aster", "Kestrel", "Rowan"),
    ("a textile inventory", "Cobalt", "Maple", "Sable"),
    ("a community seed exchange", "Iris", "Clover", "Willow"),
    ("a workshop display", "Birch", "Flint", "Wren"),
)
MONTHS = ("January", "March", "April", "June", "September", "November")


def fact(dia_id, subject, predicate, object_text, *, adverbial=0):
    suffix = f" {adverbial}" if adverbial else ""
    return {
        "dia_id": dia_id,
        "fact_text": f"{subject} {predicate} {object_text}{suffix}.",
        "fact": {
            "subject": subject, "predicate": predicate, "object": object_text,
            "attributive": 0, "adverbial": adverbial, "complement": 0,
        },
    }


def examples():
    for index in range(len(NAMES) * len(PROJECTS)):
        speaker_index, project_index = divmod(index, len(PROJECTS))
        speaker = NAMES[speaker_index]
        listener = NAMES[(speaker_index + 1 + project_index) % len(NAMES)]
        project, first, second, third = PROJECTS[project_index]
        count = 4 + (speaker_index + 2 * project_index) % 8
        date = f"{MONTHS[(speaker_index + project_index) % len(MONTHS)]} {7 + index % 21}"
        names = f"{first}, {second}, and {third}"
        session = index + 1
        ids = [f"d{session}:{turn}" for turn in range(1, 5)]
        if index % 2:
            positive = f"I scheduled {project} for {date} and reserved {count} storage boxes."
            facts = [
                fact(ids[1], speaker, "scheduled", project, adverbial=f"for {date}"),
                fact(ids[1], speaker, "reserved", f"{count} storage boxes", adverbial=f"for {project}"),
            ]
        else:
            positive = f"I reserved {count} storage boxes for {project}. The event is on {date}."
            facts = [
                fact(ids[1], speaker, "reserved", f"{count} storage boxes", adverbial=f"for {project}"),
                fact(ids[1], project.capitalize(), "is scheduled for", date),
            ]
        facts += [
            fact(ids[3], speaker, "will label", f"three storage boxes {names}"),
            fact(ids[3], speaker, "will not lend out", f"the {first} box"),
        ]
        chunk = {
            "session_id": session,
            "turns": [
                {"dia_id": ids[0], "speaker": listener, "text": "Did you settle the plans?"},
                {"dia_id": ids[1], "speaker": speaker, "text": positive},
                {"dia_id": ids[2], "speaker": listener, "text": "How will you identify the boxes?"},
                {"dia_id": ids[3], "speaker": speaker,
                 "text": f"I will label three storage boxes {names}. I won't lend out the {first} box."},
            ],
        }
        yield {
            "sample_id": SAMPLE_ID, "session_id": session, "split": "train",
            "prompt": build_extractor_prompt(SAMPLE_ID, chunk),
            "target": {"facts": facts}, "required_dia_ids": [ids[1], ids[3]],
            "label_source": "synthetic_detail_preservation",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-dir", type=Path, required=True, help="Existing extractor augmentation directory.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the combined training data.")
    args = parser.parse_args()
    manifest = json.loads((args.sft_dir / "augmentation_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "memoryr2-extractor-augmentation-v1":
        parser.error("Expected an extractor augmentation manifest.")
    if SAMPLE_ID in manifest["synthetic_ids"]:
        parser.error("This input already contains the detail-preservation examples.")
    for filename in ("extractor_train.jsonl", "extractor_val.jsonl"):
        if hashlib.sha256((args.sft_dir / filename).read_bytes()).hexdigest() != manifest["sha256"][filename]:
            parser.error(f"Input checksum mismatch: {filename}")
    if args.output.resolve() == args.sft_dir.resolve() or args.output.exists():
        parser.error("Choose a new output directory.")
    rows = list(examples())
    args.output.mkdir(parents=True)
    shutil.copyfile(args.sft_dir / "extractor_val.jsonl", args.output / "extractor_val.jsonl")
    original = (args.sft_dir / "extractor_train.jsonl").read_text(encoding="utf-8-sig").rstrip()
    train_path = args.output / "extractor_train.jsonl"
    train_path.write_text(
        original + "\n" + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest["synthetic_ids"].append(SAMPLE_ID)
    for key, count in (
        ("synthetic_sessions", len(rows)), ("synthetic_turns", 4 * len(rows)),
        ("synthetic_facts", 4 * len(rows)), ("mixed_training_sessions", len(rows)),
    ):
        manifest[key] += count
    manifest["per_conversation_sessions"][SAMPLE_ID] = len(rows)
    manifest["sha256"] = {
        filename: hashlib.sha256((args.output / filename).read_bytes()).hexdigest()
        for filename in ("extractor_train.jsonl", "extractor_val.jsonl")
    }
    manifest["detail_preservation"] = {
        "sample_id": SAMPLE_ID, "examples": len(rows), "source_manifest": str(args.sft_dir / "augmentation_manifest.json"),
    }
    (args.output / "augmentation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"{args.output}: added {len(rows)} training examples")


if __name__ == "__main__":
    main()
