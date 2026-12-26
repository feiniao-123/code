from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path
import sys


SCENARIOS = (
    {
        "topic": "clock restoration",
        "person": "Inez",
        "colleague": "Pavel",
        "asset": "brass wall clock",
        "other_asset": "portable tide clock",
        "room": "north workshop",
        "destination": "archive cabinet",
    },
    {
        "topic": "audio exhibit preparation",
        "person": "Nia",
        "colleague": "Hugo",
        "asset": "harbor bell recording",
        "other_asset": "gallery microphone",
        "room": "west sound booth",
        "destination": "visitor desk",
    },
    {
        "topic": "old map cataloguing",
        "person": "Vera",
        "colleague": "Noel",
        "asset": "coastal survey map",
        "other_asset": "railway route chart",
        "room": "map archive",
        "destination": "reference shelf",
    },
    {
        "topic": "rain gauge inspection",
        "person": "Tamsin",
        "colleague": "Omar",
        "asset": "station four gauge",
        "other_asset": "north field thermometer",
        "room": "field office",
        "destination": "calibration bench",
    },
    {
        "topic": "tactile gallery setup",
        "person": "Dara",
        "colleague": "Milo",
        "asset": "ridge relief panel",
        "other_asset": "braille room guide",
        "room": "east gallery",
        "destination": "display rack",
    },
    {
        "topic": "archival slide review",
        "person": "Mira",
        "colleague": "Dev",
        "asset": "lantern festival slide",
        "other_asset": "garden projection slide",
        "room": "film archive",
        "destination": "sorting table",
    },
    {
        "topic": "loom workshop preparation",
        "person": "Esme",
        "colleague": "Tariq",
        "asset": "indigo weaving sample",
        "other_asset": "wool pattern card",
        "room": "dye studio",
        "destination": "teaching shelf",
    },
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def refresh_manager_prompt(row, build_prompt, budget):
    header, _, examples = row["prompt"].partition("\n\nNew fact:\n")
    fact, _, candidates = examples.partition("\n\nSelected old memories:\n")
    usage = re.search(r"The memory bank uses (\d+) of (\d+) tokens\.", header)
    if not usage:
        raise ValueError(f"Missing memory budget in sample {row['sample_id']}.")
    tokens_used = min(budget, round(int(usage[1]) * budget / int(usage[2])))
    return {**row, "prompt": build_prompt(json.loads(fact), json.loads(candidates), budget, tokens_used)}


def make_fact(sample_id, session_id, dia_id, source_text, fact_text, subject, predicate, obj,
              attributive=0, adverbial=0, complement=0):
    return {
        "fact_id": f"{sample_id}-fact-{session_id:02d}",
        "sample_id": sample_id,
        "session_id": session_id,
        "session_time": f"2031-04-{session_id + 1:02d} 10:00",
        "dia_id": dia_id,
        "source_text": source_text,
        "fact_text": fact_text,
        "fact": {
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "attributive": attributive,
            "adverbial": adverbial,
            "complement": complement,
        },
    }


def make_candidate(sample_id, memory_id, fact_text, subject, predicate, obj, dia_id,
                   session_id, attributive=0, adverbial=0, complement=0):
    fields = {
        "subject": subject, "predicate": predicate, "object": obj,
        "attributive": attributive, "adverbial": adverbial, "complement": complement,
    }
    return {
        "memory_id": f"{sample_id}-{memory_id}",
        "sample_id": sample_id,
        "fact_text": fact_text,
        "fact": fields,
        "sources": [{"dia_id": dia_id, "session_id": session_id}],
        "created_chunk": session_id,
        "citation_count": 0,
    }


def make_case(sample_id: str, scenario: dict, session_id: int, case_type: str):
    person = scenario["person"]
    colleague = scenario["colleague"]
    asset = scenario["asset"]
    other_asset = scenario["other_asset"]
    room = scenario["room"]
    destination = scenario["destination"]
    current_id = f"d{session_id}:2"
    old_session = max(session_id - 1, 1)
    old_id = f"d{old_session}:1"
    main_memory_id = f"m{session_id:03d}a"
    distractor_id = f"m{session_id:03d}b"
    new_fact = None
    pool = []
    selected_ids = []
    operation = "ADD"
    target_memory_id = None
    target_fact = None
    target_fact_text = ""
    keep_sources = []

    if case_type == "add_same_person":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} finished labeling the {asset} this morning.",
            f"{person} labeled the {asset} this morning.",
            person, "labeled", asset, adverbial="this morning",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"{person} inspected the {other_asset}.",
            person, "inspected", other_asset, old_id, old_session,
        )]

    elif case_type == "add_similar_topic":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} moved the {asset} to the {destination}.",
            f"{person} moved the {asset} to the {destination}.",
            person, "moved", asset, complement=f"to the {destination}",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"{person} repaired the {asset} in the {room}.",
            person, "repaired", asset, old_id, old_session, complement=f"in the {room}",
        )]

    elif case_type == "add_other_event":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} reserved the {destination} for next week's planning meeting.",
            f"{person} reserved the {destination} for the planning meeting next week.",
            person, "reserved", destination, adverbial="for next week",
            complement="for the planning meeting",
        )
        pool = [
            make_candidate(sample_id, main_memory_id, f"{person} checked the {asset}.",
                           person, "checked", asset, old_id, old_session),
            make_candidate(sample_id, distractor_id, f"{colleague} reserved the {room} for storage.",
                           colleague, "reserved", room, f"d{old_session}:3", old_session),
        ]

    elif case_type == "add_distinct_review":
        day = f"April {session_id + 7}"
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{colleague} booked a follow-up review of the {asset} for {day}. The first review already happened.",
            f"{colleague} booked a follow-up review of the {asset} for {day}.",
            colleague, "booked", f"a follow-up review of the {asset}", adverbial=f"for {day}",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"{colleague} completed the first review of the {asset}.",
            colleague, "completed", f"the first review of the {asset}", old_id, old_session,
        )]

    elif case_type == "add_separate_request":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} asked {colleague} to photograph the {asset} before it goes on display.",
            f"{person} asked {colleague} to photograph the {asset} before display.",
            person, "asked", colleague, complement=f"to photograph the {asset} before display",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"{person} asked {colleague} to pack the {asset} after the last review.",
            person, "asked", colleague, old_id, old_session,
            complement=f"to pack the {asset} after the last review",
        )]

    elif case_type == "update_supplement":
        old_fact_text = f"{person} inspected the {asset} in the {room}."
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} recorded serial number R-{session_id + 240} during the inspection.",
            f"{person} recorded serial number R-{session_id + 240} while inspecting the {asset} in the {room}.",
            person, "recorded", f"serial number R-{session_id + 240}",
            adverbial=f"while inspecting the {asset}", complement=f"in the {room}",
        )
        pool = [
            make_candidate(sample_id, main_memory_id, old_fact_text,
                           person, "inspected", asset, old_id, old_session, complement=f"in the {room}"),
            make_candidate(sample_id, distractor_id, f"{person} inspected the {other_asset}.",
                           person, "inspected", other_asset, f"d{old_session}:3", old_session),
        ]
        selected_ids = [pool[0]["memory_id"]]
        operation = "UPDATE"
        target_memory_id = pool[0]["memory_id"]
        target_fact_text = (
            f"{person} inspected the {asset} in the {room} and recorded serial number R-{session_id + 240}."
        )
        target_fact = make_fact(
            sample_id, session_id, current_id, new_fact["source_text"], target_fact_text,
            person, "inspected and recorded", asset,
            adverbial=f"in the {room}", complement=f"serial number R-{session_id + 240}",
        )["fact"]
        keep_sources = [old_id]

    elif case_type == "update_correction":
        old_day = f"April {session_id + 4}"
        new_day = f"April {session_id + 7}"
        old_fact_text = f"The {asset} review was scheduled for {old_day}."
        new_fact_text = f"The {asset} review was moved from {old_day} to {new_day}."
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"The notice was wrong. The review moved from {old_day} to {new_day}.",
            new_fact_text,
            f"the {asset} review", "was moved", 0,
            adverbial=f"to {new_day}", complement=f"from {old_day}",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, old_fact_text,
            f"the {asset} review", "was scheduled", 0, old_id, old_session,
            adverbial=f"for {old_day}",
        )]
        selected_ids = [pool[0]["memory_id"]]
        operation = "UPDATE"
        target_memory_id = pool[0]["memory_id"]
        target_fact_text = new_fact_text
        target_fact = new_fact["fact"]

    elif case_type == "update_hard_negative":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"During that repair in the {room}, {person} replaced the loose wheel on the {asset} cart.",
            f"{person} replaced the loose wheel during the repair of the {asset} cart in the {room}.",
            person, "replaced", "the loose wheel",
            attributive=f"on the {asset} cart", adverbial=f"during the repair in the {room}",
        )
        pool = [
            make_candidate(sample_id, main_memory_id,
                           f"{person} repaired the cart used for the {asset} in the {room}.",
                           person, "repaired", "the cart", old_id, old_session,
                           complement=f"used for the {asset} in the {room}"),
            make_candidate(sample_id, distractor_id,
                           f"{colleague} replaced a loose panel on the {other_asset}.",
                           colleague, "replaced", "a loose panel",
                           f"d{old_session}:3", old_session,
                           complement=f"on the {other_asset}"),
        ]
        selected_ids = [pool[0]["memory_id"]]
        operation = "UPDATE"
        target_memory_id = pool[0]["memory_id"]
        target_fact_text = f"{person} repaired the cart for the {asset} and replaced its loose wheel."
        target_fact = make_fact(
            sample_id, session_id, current_id, new_fact["source_text"], target_fact_text,
            person, "repaired and replaced", "the cart and its loose wheel",
            complement=f"for the {asset}",
        )["fact"]
        keep_sources = [old_id]

    elif case_type == "update_duplicate":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} confirmed that the {asset} is still stored in the {room}.",
            f"The {asset} is stored in the {room}.",
            f"the {asset}", "is stored", 0,
            adverbial=f"in the {room}",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"The {asset} is stored in the {room}.",
            f"the {asset}", "is stored", 0, old_id, old_session,
            adverbial=f"in the {room}",
        )]
        selected_ids = [pool[0]["memory_id"]]
        operation = "UPDATE"
        target_memory_id = pool[0]["memory_id"]
        target_fact_text = new_fact["fact_text"]
        target_fact = new_fact["fact"]
        keep_sources = [old_id]

    elif case_type == "noop_uncertain":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} wondered if the storage note about the {asset} was wrong and it might be at the {destination}, but nobody checked.",
            f"{person} wondered without confirmation whether the {asset} was at the {destination} instead of the {room}.",
            person, "wondered", f"whether the {asset} was at the {destination}",
            complement=f"instead of the {room}",
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"The {asset} is stored in the {room}.",
            f"the {asset}", "is stored", 0, old_id, old_session,
            adverbial=f"in the {room}",
        )]
        selected_ids = [pool[0]["memory_id"]]
        operation = "NOOP"

    elif case_type == "delete_retracted":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} withdrew the old note saying the {asset} was moved. The actual location is still unverified.",
            f"{person} withdrew the unverified claim that the {asset} was moved.",
            f"the earlier claim about the {asset}", "was retracted", 0,
        )
        pool = [make_candidate(
            sample_id, main_memory_id, f"The {asset} was moved from the {room} to the {destination}.",
            f"the {asset}", "was moved", 0, old_id, old_session,
            complement=f"from the {room} to the {destination}",
        )]
        selected_ids = [pool[0]["memory_id"]]
        operation = "DELETE"
        target_memory_id = pool[0]["memory_id"]

    elif case_type in ("update_confirmed", "update_room", "delete_expired", "noop_expiry"):
        permit = case_type in ("delete_expired", "noop_expiry")
        subject = f"the access permit for the {asset}" if permit else f"the {asset}"
        predicate = "covers" if permit else "is stored in"
        old = f"{subject.capitalize()} {predicate} the {room}."
        pool = [
            make_candidate(sample_id, main_memory_id, old, subject, predicate,
                           f"the {room}", old_id, old_session),
            make_candidate(sample_id, distractor_id, f"The {other_asset} is stored in the {room}.",
                           f"the {other_asset}", "is stored in", f"the {room}",
                           f"d{old_session}:3", old_session),
        ]
        selected_ids = [pool[0]["memory_id"]]
        if permit:
            expired = case_type == "delete_expired"
            status = "expired" if expired else "might expire"
            text = f"{subject.capitalize()} {status} today."
            new_fact = make_fact(sample_id, session_id, current_id, text, text,
                                 subject, status, 0, adverbial="today")
            operation = "DELETE" if expired else "NOOP"
            if expired:
                target_memory_id = selected_ids[0]
        else:
            duplicate = case_type == "update_confirmed"
            location = room if duplicate else destination
            text = f"The {asset} is stored in the {location}."
            source = (f"{person} verified the record. " if duplicate else
                      f"{person} corrected the old location. ") + text
            new_fact = make_fact(sample_id, session_id, current_id, source, text,
                                 subject, predicate, f"the {location}")
            operation = "UPDATE"
            target_memory_id = selected_ids[0]
            target_fact_text, target_fact = text, new_fact["fact"]
            keep_sources = [old_id] if duplicate else []

    elif case_type == "add_first":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} confirmed that the {asset} is now stored in the {destination}.",
            f"The {asset} is now stored in the {destination}.",
            f"the {asset}", "is stored", 0,
            adverbial="now", complement=f"in the {destination}",
        )

    elif case_type == "noop_ephemeral":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{colleague} briefly dropped a pencil beside the {asset} and picked it up.",
            f"{colleague} briefly dropped and picked up a pencil beside the {asset}.",
            colleague, "dropped and picked up", "a pencil",
            adverbial="briefly", complement=f"beside the {asset}",
        )
        operation = "NOOP"

    elif case_type == "update_same_event":
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} added a signed inspection tag to the {asset} after checking the {destination}.",
            f"{person} inspected the {asset}, checked the {destination}, and added a signed tag.",
            person, "inspected, checked, and tagged", asset,
            complement=f"after checking the {destination}",
        )
        pool = [
            make_candidate(sample_id, main_memory_id, f"{person} inspected the {asset}.",
                           person, "inspected", asset, old_id, old_session),
            make_candidate(sample_id, distractor_id, f"{person} checked the {other_asset}.",
                           person, "checked", other_asset, f"d{old_session}:3", old_session),
        ]
        selected_ids = [pool[0]["memory_id"]]
        operation = "UPDATE"
        target_memory_id = pool[0]["memory_id"]
        target_fact_text = new_fact["fact_text"]
        target_fact = new_fact["fact"]
        keep_sources = [old_id]

    elif case_type == "add_quantity":
        quantity = session_id + 2
        new_fact = make_fact(
            sample_id, session_id, current_id,
            f"{person} counted {quantity} labeled boxes of {asset} at the {destination}.",
            f"{person} counted {quantity} labeled boxes of {asset} at the {destination}.",
            person, "counted", f"{quantity} labeled boxes",
            complement=f"of {asset} at the {destination}",
        )
        pool = [make_candidate(sample_id, main_memory_id,
                               f"{colleague} counted two boxes of {other_asset}.",
                               colleague, "counted", "two boxes", old_id, old_session,
                               complement=f"of {other_asset}")]

    else:
        raise ValueError(f"Unknown case type {case_type!r}.")

    if new_fact is None:
        raise ValueError(f"Case {case_type!r} did not create a new fact.")
    if operation == "ADD":
        target_fact_text, target_fact = new_fact["fact_text"], new_fact["fact"]
    selected_candidates = [candidate for candidate in pool if candidate["memory_id"] in selected_ids]
    manager_target = {
        "operation": operation,
        "memory_id": target_memory_id,
        "fact_text": target_fact_text,
        "fact": target_fact if target_fact is not None else {},
        "keep_source_dia_ids": keep_sources,
    }
    return {
        "sample_id": sample_id,
        "session_id": session_id,
        "fact": new_fact,
        "candidate_pool": pool,
        "selected_memory_ids": selected_ids,
        "selected_candidates": selected_candidates,
        "manager_target": manager_target,
        "case_type": case_type,
    }


def main():
    parser = argparse.ArgumentParser(description="Build paired synthetic matcher and manager SFT warm-up data.")
    parser.add_argument("--base-sft-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.code_dir))
    sys.path.insert(0, str(args.code_dir / "src"))
    from prepare_locomo import SPLIT_IDS
    from memoryr2_v1.json_utils import valid_fact_fields
    from memoryr2_v1.prompts import build_manager_prompt, build_matcher_prompt

    config = json.loads((args.config or args.code_dir / "configs/train.json").read_text(encoding="utf-8"))
    top_k = int(config["retrieval_top_k"])
    budget = int(config["memory_token_budget"])
    split_ids = json.loads(args.split_manifest.read_text(encoding="utf-8"))["split_ids"]
    if {key: set(value) for key, value in split_ids.items()} != {
        key: set(value) for key, value in SPLIT_IDS.items()
    }:
        parser.error("Expected the fixed 2/1/7 Memory-R2 split.")
    if args.output.resolve() == args.base_sft_dir.resolve():
        parser.error("Use a new output folder so the source SFT files remain unchanged.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output folder is not empty: {args.output}")

    base_manager_train = read_jsonl(args.base_sft_dir / "manager_train.jsonl")
    base_manager_val = read_jsonl(args.base_sft_dir / "manager_val.jsonl")
    base_manifest_path = args.base_sft_dir / "sft_manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if ({row["sample_id"] for row in base_manager_train} != set(split_ids["train"])
            or {row["sample_id"] for row in base_manager_val} != set(split_ids["val"])
            or any(row["split"] != "train" for row in base_manager_train)
            or any(row["split"] != "val" for row in base_manager_val)
            or {key: set(value) for key, value in base_manifest["split_ids"].items()}
            != {key: set(value) for key, value in SPLIT_IDS.items()}):
        raise ValueError("The base manager examples must use conv-43/conv-47 for training and conv-44 for validation.")

    case_types = (
        "add_same_person",
        "add_similar_topic",
        "add_other_event",
        "add_separate_request",
        "add_distinct_review",
        "update_supplement",
        "update_correction",
        "update_hard_negative",
        "update_duplicate",
        "noop_uncertain",
        "delete_retracted",
        "add_first",
        "noop_ephemeral",
        "update_same_event",
        "update_confirmed", "update_room", "delete_expired", "noop_expiry",
    )
    train_covs, val_covs = [], []
    matcher_train, matcher_val = [], []
    synthetic_manager_train, synthetic_manager_val = [], []
    randomizer = random.Random(20261208)

    for index, scenario in enumerate(SCENARIOS, 1):
        split = "train" if index <= 5 else "val"
        sample_id = f"synthetic-memory-cov-{index:02d}"
        cov = {
            "sample_id": sample_id,
            "topic": scenario["topic"],
            "split": split,
            "sessions": [],
        }
        suffixes = iter(randomizer.sample(range(1, 500), 2 * len(case_types)))
        for session_id, case_type in enumerate(case_types, 1):
            case = make_case(sample_id, scenario, session_id, case_type)
            fact = case["fact"]
            if not valid_fact_fields(fact["fact"]):
                raise ValueError(f"Invalid fact schema in {sample_id} session {session_id}.")
            # Match the numbering used during rollout and vary candidate position.
            pool = case["candidate_pool"]
            memory_ids = {}
            for candidate in pool:
                memory_id = f"{sample_id}-m{next(suffixes):06d}"
                memory_ids[candidate["memory_id"]] = memory_id
                candidate["memory_id"] = memory_id
            randomizer.shuffle(pool)
            selected_ids = [memory_ids[memory_id] for memory_id in case["selected_memory_ids"]]
            manager_target = case["manager_target"]
            if manager_target["memory_id"] is not None:
                manager_target["memory_id"] = memory_ids[manager_target["memory_id"]]
            # Train the manager to handle a false positive from the matcher.
            manager_candidates = case["selected_candidates"]
            if case_type.startswith("add_") and session_id % 2:
                manager_candidates = pool
            matcher_prompt = build_matcher_prompt(
                fact, pool, top_k,
            )
            matcher_target = {"selected_memory_ids": selected_ids}
            manager_prompt = build_manager_prompt(
                fact, manager_candidates, budget, min(session_id * 80, budget // 2),
            )
            matcher_row = {
                "sample_id": sample_id, "session_id": session_id, "split": split,
                "prompt": matcher_prompt, "target": matcher_target,
                "label_source": "synthetic_paired_state",
                "pair_id": f"{sample_id}-session-{session_id:02d}",
                "case_type": case_type,
            }
            manager_row = {
                "sample_id": sample_id, "session_id": session_id, "split": split,
                "prompt": manager_prompt, "target": manager_target,
                "label_source": "synthetic_paired_state",
                "pair_id": matcher_row["pair_id"],
                "case_type": case_type,
            }
            if set(matcher_target["selected_memory_ids"]) - {
                candidate["memory_id"] for candidate in case["candidate_pool"]
            }:
                raise ValueError(f"Matcher label references a missing candidate in {matcher_row['pair_id']}.")
            if case["manager_target"]["operation"] in {"UPDATE", "DELETE"}:
                if case["manager_target"]["memory_id"] not in {
                    candidate["memory_id"] for candidate in manager_candidates
                }:
                    raise ValueError(f"Manager label targets an unselected candidate in {manager_row['pair_id']}.")
            if case["manager_target"]["operation"] in {"ADD", "UPDATE"} and not valid_fact_fields(
                    case["manager_target"]["fact"]):
                raise ValueError(f"Manager write target has invalid fact fields in {manager_row['pair_id']}.")

            matcher_rows, manager_rows = (
                (matcher_train, synthetic_manager_train)
                if split == "train" else (matcher_val, synthetic_manager_val)
            )
            matcher_rows.append(matcher_row)
            manager_rows.append(manager_row)
            cov["sessions"].append({
                "session_id": session_id,
                "case_type": case_type,
                "source_text": fact["source_text"],
                "fact_text": fact["fact_text"],
                "candidate_pool": pool,
                "selected_memory_ids": selected_ids,
                "manager_candidate_ids": [candidate["memory_id"] for candidate in manager_candidates],
                "manager_target": manager_target,
            })
        (train_covs if split == "train" else val_covs).append(cov)

    manager_train = [
        refresh_manager_prompt(row, build_manager_prompt, budget) for row in base_manager_train
    ] + synthetic_manager_train
    manager_val = [
        refresh_manager_prompt(row, build_manager_prompt, budget) for row in base_manager_val
    ] + synthetic_manager_val
    train_ids = [cov["sample_id"] for cov in train_covs]
    val_ids = [cov["sample_id"] for cov in val_covs]
    if len(train_ids) != 5 or len(val_ids) != 2 or set(train_ids) & set(val_ids):
        raise ValueError("Expected five synthetic training conversations and two held-out synthetic validation conversations.")

    args.output.mkdir(parents=True, exist_ok=True)
    files = {
        "matcher_train.jsonl": matcher_train,
        "matcher_val.jsonl": matcher_val,
        "manager_train.jsonl": manager_train,
        "manager_val.jsonl": manager_val,
    }
    for filename, rows in files.items():
        write_jsonl(args.output / filename, rows)
    source_dir = args.output / "source_manager_sft"
    source_dir.mkdir()
    for filename in ("manager_train.jsonl", "manager_val.jsonl", "sft_manifest.json"):
        shutil.copyfile(args.base_sft_dir / filename, source_dir / filename)
    write_json(args.output / "synthetic_memory_cases.json", {
        "train_conversations": train_covs,
        "validation_conversations": val_covs,
    })
    manifest = {
        "schema": "memoryr2-memory-role-augmentation-v1",
        "locomo_train_ids": split_ids["train"],
        "locomo_validation_ids": split_ids["val"],
        "synthetic_train_ids": train_ids,
        "synthetic_validation_ids": val_ids,
        "synthetic_conversations": len(SCENARIOS),
        "cases_per_conversation": len(case_types),
        "synthetic_matcher_examples": len(matcher_train) + len(matcher_val),
        "synthetic_manager_examples": len(synthetic_manager_train) + len(synthetic_manager_val),
        "manager_base_train_examples": len(base_manager_train),
        "manager_base_validation_examples": len(base_manager_val),
        "total_manager_train_examples": len(manager_train),
        "total_manager_validation_examples": len(manager_val),
        "matcher_selected_candidate_examples": sum(
            bool(row["target"]["selected_memory_ids"]) for row in matcher_train + matcher_val
        ),
        "matcher_empty_selection_examples": sum(
            not row["target"]["selected_memory_ids"] for row in matcher_train + matcher_val
        ),
        "manager_operation_labels": dict(Counter(row["target"]["operation"]
                                                  for row in synthetic_manager_train + synthetic_manager_val)),
        "total_manager_train_operation_labels": dict(Counter(row["target"]["operation"] for row in manager_train)),
        "total_manager_validation_operation_labels": dict(Counter(row["target"]["operation"] for row in manager_val)),
        "case_types": dict(Counter(row["case_type"] for row in matcher_train + matcher_val)),
        "base_manager_source": str(args.base_sft_dir),
        "base_manager_source_sha256": {
            name: sha256(args.base_sft_dir / name)
            for name in ("manager_train.jsonl", "manager_val.jsonl")
        },
        "sha256": {
            filename: sha256(args.output / filename)
            for filename in (*files.keys(), "synthetic_memory_cases.json")
        },
        "label_notes": [
            "All synthetic candidate choices and operations are constructed from explicit paired cases.",
            "Training and synthetic validation conversations are separated by synthetic conversation ID.",
            "The existing LoCoMo manager examples retain the fixed conv-43/conv-47 train and conv-44 validation split.",
            "Synthetic validation uses held-out scenarios with the same case templates.",
        ],
    }
    write_json(args.output / "memory_role_augmentation_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
