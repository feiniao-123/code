#!/usr/bin/env python3
"""Prepare the LoCoMo source JSON for session-level memory-RL training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_INPUT = Path(
    r"D:\github_download\locomo-main\locomo-main\data\locomo10.json"
)
DEFAULT_OUTPUT = Path(r"D:\github_download\locomo-main\lomoco_v1")

SPLIT_IDS = {
    "train": ("conv-43", "conv-47"),
    "val": ("conv-44",),
    "test": ("conv-41", "conv-49", "conv-50", "conv-42", "conv-48", "conv-30", "conv-26"),
}

SESSION_RE = re.compile(r"^session_(\d+)$")
EVIDENCE_RE = re.compile(r"D\s*(\d+)\s*:\s*(\d+)", re.IGNORECASE)


def normalize_dia_id(value: str) -> str:
    """Normalize a dialogue reference for matching while retaining raw values."""
    match = EVIDENCE_RE.fullmatch(value.strip())
    if not match:
        return ""
    session_id, turn_id = match.groups()
    return f"d{int(session_id)}:{int(turn_id)}"


def parse_evidence_refs(value: Any) -> tuple[list[str], list[str]]:
    """Return normalized references and non-empty fragments with no valid ID."""
    if value is None:
        return [], []
    if isinstance(value, list):
        raw_parts = [str(item) for item in value if item is not None]
    else:
        raw_parts = [str(value)]

    found: list[str] = []
    invalid: list[str] = []
    for raw_part in raw_parts:
        matches = list(EVIDENCE_RE.finditer(raw_part))
        if matches:
            for match in matches:
                found.append(f"d{int(match.group(1))}:{int(match.group(2))}")
            remainder = EVIDENCE_RE.sub("", raw_part)
            remainder = re.sub(r"[\s,;|/]+", "", remainder)
            if remainder:
                invalid.append(raw_part)
        elif raw_part.strip():
            invalid.append(raw_part)
    return list(dict.fromkeys(found)), invalid


def to_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def load_source(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("The LoCoMo root JSON value must be a list.")
    return data, digest


def resolve_splits(sample_ids: list[str]) -> dict[str, str]:
    split_by_id = {sample_id: split for split, ids in SPLIT_IDS.items() for sample_id in ids}
    if set(split_by_id) != set(sample_ids):
        missing = sorted(set(sample_ids) - split_by_id.keys())
        unknown = sorted(split_by_id.keys() - set(sample_ids))
        raise ValueError(
            "The source sample IDs differ from the fixed LoCoMo split. "
            f"Unassigned={missing}, absent_from_source={unknown}."
        )
    if sum(map(len, SPLIT_IDS.values())) != len(split_by_id):
        raise ValueError("The fixed split contains duplicate sample IDs.")
    return split_by_id


def get_sessions(conversation: dict[str, Any]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    sessions: list[tuple[int, str, list[dict[str, Any]]]] = []
    for key, turns in conversation.items():
        match = SESSION_RE.fullmatch(key)
        if not match:
            continue
        if not isinstance(turns, list):
            raise ValueError(f"{key} must contain a list of dialogue turns.")
        session_number = int(match.group(1))
        sessions.append((session_number, key, turns))
    return sorted(sessions, key=lambda item: item[0])


def csv_write(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: to_csv_cell(row.get(name)) for name in fieldnames})


def make_rows(data: list[dict[str, Any]], split_by_id: dict[str, str]) -> dict[str, Any]:
    cov_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    chunk_rows: list[dict[str, Any]] = []
    evidence_issues: list[dict[str, Any]] = []

    all_turn_keys: set[str] = set()
    all_qa_keys: set[str] = set()
    chunk_sign_by_turn: dict[tuple[str, str], int] = {}
    chunk_turns: dict[int, list[dict[str, Any]]] = {}
    chunk_session: dict[tuple[str, int], int] = {}

    next_chunk_sign = 1
    next_qa_sign = 1
    for item in data:
        sample_id = str(item["sample_id"])
        conversation = item.get("conversation") or {}
        speaker_a = conversation.get("speaker_a", "")
        speaker_b = conversation.get("speaker_b", "")
        for session_id, session_key, turns in get_sessions(conversation):
            session_time = conversation.get(f"{session_key}_date_time", "")
            chunk_sign = next_chunk_sign
            next_chunk_sign += 1
            chunk_session[(sample_id, session_id)] = chunk_sign
            chunk_turns[chunk_sign] = []

            for turn_index, turn in enumerate(turns, start=1):
                if not isinstance(turn, dict):
                    raise ValueError(f"{sample_id}/{session_key} contains a non-object turn.")
                dia_id = str(turn.get("dia_id", ""))
                normalized = normalize_dia_id(dia_id)
                if not normalized:
                    raise ValueError(f"Invalid or missing dia_id in {sample_id}/{session_key}: {dia_id!r}")
                key = (sample_id, normalized)
                if key in chunk_sign_by_turn:
                    raise ValueError(f"Duplicate dia_id in {sample_id}: {dia_id}")
                chunk_sign_by_turn[key] = chunk_sign
                all_turn_keys.update(turn.keys())

                row = {
                    "sample_id": sample_id,
                    "speaker_a": speaker_a,
                    "speaker_b": speaker_b,
                    "session_id": session_id,
                    "session_time": session_time,
                    "turn_index": turn_index,
                    "split": split_by_id[sample_id],
                    **turn,
                }
                cov_rows.append(row)
                chunk_turns[chunk_sign].append(row)

        for qa in item.get("qa", []):
            if not isinstance(qa, dict):
                raise ValueError(f"{sample_id} contains a non-object QA row.")
            all_qa_keys.update(qa.keys())
            raw_evidence = qa.get("evidence", [])
            evidence_ids, malformed_parts = parse_evidence_refs(raw_evidence)
            matched_chunk_signs: set[int] = set()
            evidence_sessions: set[int] = set()
            unmatched_ids: list[str] = []
            for evidence_id in evidence_ids:
                chunk_sign = chunk_sign_by_turn.get((sample_id, evidence_id))
                if chunk_sign is None:
                    unmatched_ids.append(evidence_id)
                    continue
                matched_chunk_signs.add(chunk_sign)
                for (candidate_sample, candidate_session), candidate_chunk in chunk_session.items():
                    if candidate_sample == sample_id and candidate_chunk == chunk_sign:
                        evidence_sessions.add(candidate_session)
                        break

            complete_evidence = bool(evidence_ids) and not malformed_parts and not unmatched_ids
            last_evidence_chunk = max(matched_chunk_signs) if complete_evidence and matched_chunk_signs else ""
            row = {
                "sample_id": sample_id,
                "qa_sign": next_qa_sign,
                "split": split_by_id[sample_id],
                **qa,
                "evidence_ids_normalized": evidence_ids,
                "evidence_sessions": sorted(evidence_sessions),
                "last_evidence_chunk": last_evidence_chunk,
                "unmatched_evidence_ids": unmatched_ids,
                "malformed_evidence_parts": malformed_parts,
            }
            qa_rows.append(row)
            for chunk_sign in matched_chunk_signs:
                chunk_turns[chunk_sign][0].setdefault("related_qa_ids", set()).add(next_qa_sign)
                chunk_turns[chunk_sign][0].setdefault("session_evidence_ids", set()).update(
                    evidence_id
                    for evidence_id in evidence_ids
                    if chunk_sign_by_turn.get((sample_id, evidence_id)) == chunk_sign
                )
            if not evidence_ids or malformed_parts or unmatched_ids:
                evidence_issues.append(
                    {
                        "sample_id": sample_id,
                        "qa_sign": next_qa_sign,
                        "evidence": raw_evidence,
                        "normalized_ids": evidence_ids,
                        "malformed_parts": malformed_parts,
                        "unmatched_ids": unmatched_ids,
                    }
                )
            next_qa_sign += 1

    cov_base = [
        "sample_id", "speaker_a", "speaker_b", "session_id", "session_time",
        "turn_index", "speaker", "dia_id", "text", "split",
    ]
    cov_extra = sorted(all_turn_keys - {"speaker", "dia_id", "text"})
    cov_fields = list(dict.fromkeys(cov_base + cov_extra))
    for row in cov_rows:
        row["dia_id"] = normalize_dia_id(str(row["dia_id"]))

    qa_fields_base = [
        "sample_id", "qa_sign", "split", "question", "answer", "evidence", "category",
        "evidence_ids_normalized", "evidence_sessions", "last_evidence_chunk",
        "unmatched_evidence_ids", "malformed_evidence_parts",
    ]
    qa_fields = list(dict.fromkeys(qa_fields_base + sorted(all_qa_keys)))

    chunk_fields = cov_fields + ["chunk_sign", "related_qa", "session_evidences"]
    for chunk_sign, rows in chunk_turns.items():
        if not rows:
            continue
        related = sorted(rows[0].get("related_qa_ids", set()))
        session_evidence_ids = sorted(rows[0].get("session_evidence_ids", set()))
        for row in rows:
            chunk_rows.append(
                {
                    **row,
                    "chunk_sign": chunk_sign,
                    "related_qa": " ".join(map(str, related)),
                    "session_evidences": session_evidence_ids,
                }
            )

    return {
        "cov_rows": cov_rows,
        "qa_rows": qa_rows,
        "chunk_rows": chunk_rows,
        "evidence_issues": evidence_issues,
        "cov_fields": cov_fields,
        "qa_fields": qa_fields,
        "chunk_fields": chunk_fields,
        "chunk_count": len(chunk_turns),
        "chunk_sign_by_turn": chunk_sign_by_turn,
        "split_by_id": split_by_id,
    }


def validate_rows(prepared: dict[str, Any], expected_samples: int) -> None:
    cov_rows = prepared["cov_rows"]
    qa_rows = prepared["qa_rows"]
    chunk_rows = prepared["chunk_rows"]
    if len(cov_rows) != len(chunk_rows):
        raise ValueError("COV_all.csv and CHUNK_all.csv must have the same turn count.")
    if len(prepared["split_by_id"]) != expected_samples:
        raise ValueError("The fixed split does not cover all source conversations.")
    if sorted({row["chunk_sign"] for row in chunk_rows}) != list(range(1, prepared["chunk_count"] + 1)):
        raise ValueError("chunk_sign values must be globally continuous from 1.")
    qa_signs = [row["qa_sign"] for row in qa_rows]
    if qa_signs != list(range(1, len(qa_rows) + 1)):
        raise ValueError("qa_sign values must be globally continuous from 1.")
    for row in qa_rows:
        evidence = row.get("evidence_ids_normalized", [])
        if row.get("last_evidence_chunk") and not evidence:
            raise ValueError("A QA with a last evidence chunk must contain evidence IDs.")


def write_dataset(input_path: Path, output_dir: Path) -> dict[str, Any]:
    data, source_sha256 = load_source(input_path)
    sample_ids = [str(item["sample_id"]) for item in data]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample_id values must be unique.")
    split_by_id = resolve_splits(sample_ids)
    prepared = make_rows(data, split_by_id)
    validate_rows(prepared, len(sample_ids))

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_write(output_dir / "COV_all.csv", prepared["cov_rows"], prepared["cov_fields"])
    csv_write(output_dir / "QA_all.csv", prepared["qa_rows"], prepared["qa_fields"])
    csv_write(output_dir / "CHUNK_all.csv", prepared["chunk_rows"], prepared["chunk_fields"])
    csv_write(
        output_dir / "evidence_issues.csv",
        prepared["evidence_issues"],
        ["sample_id", "qa_sign", "evidence", "normalized_ids", "malformed_parts", "unmatched_ids"],
    )

    counts_by_split = {
        split: {
            "conversations": sum(value == split for value in split_by_id.values()),
            "turns": sum(row["split"] == split for row in prepared["cov_rows"]),
            "questions": sum(row["split"] == split for row in prepared["qa_rows"]),
        }
        for split in SPLIT_IDS
    }
    report = {
        "source_path": str(input_path.resolve()),
        "source_sha256": source_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_ids": sample_ids,
        "split_ids": SPLIT_IDS,
        "rows": {
            "conversations": len(sample_ids),
            "turns": len(prepared["cov_rows"]),
            "questions": len(prepared["qa_rows"]),
            "session_chunks": prepared["chunk_count"],
            "evidence_issues": len(prepared["evidence_issues"]),
        },
        "by_split": counts_by_split,
        "evidence_policy": (
            "last_evidence_chunk is blank when evidence is empty, malformed, or any reference is unmatched."
        ),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        report = write_dataset(args.input, args.output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
