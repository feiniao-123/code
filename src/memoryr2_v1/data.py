from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _json_list(value: str | None) -> list[Any]:
    if not value:
        return []
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return []
    return decoded if isinstance(decoded, list) else []


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_locomo(data_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load the generated CSVs into ordered conversation/session records."""
    data_root = Path(data_dir)
    cov_rows = _read_csv(data_root / "COV_all.csv")
    chunk_rows = _read_csv(data_root / "CHUNK_all.csv")
    qa_rows = _read_csv(data_root / "QA_all.csv")

    conversations: dict[str, dict[str, Any]] = {}
    for row in cov_rows:
        sample_id = row["sample_id"]
        conversations.setdefault(sample_id, {"sample_id": sample_id, "turns": []})
        conversations[sample_id]["turns"].append(row)

    chunk_groups: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in chunk_rows:
        chunk_groups[(row["sample_id"], int(row["chunk_sign"]))].append(row)

    for (sample_id, chunk_sign), rows in chunk_groups.items():
        first = rows[0]
        chunk = {
            "chunk_sign": chunk_sign,
            "session_id": int(first["session_id"]),
            "session_time": first.get("session_time", ""),
            "turns": sorted(rows, key=lambda item: int(item["turn_index"])),
            "related_qa": [int(item) for item in first.get("related_qa", "").split() if item],
            "session_evidences": _json_list(first.get("session_evidences")),
        }
        conversations[sample_id].setdefault("chunks", []).append(chunk)

    for sample_id, conversation in conversations.items():
        conversation["chunks"] = sorted(conversation.get("chunks", []), key=lambda item: item["chunk_sign"])
        conversation["turns"] = sorted(
            conversation["turns"],
            key=lambda item: (int(item["session_id"]), int(item["turn_index"])),
        )

    for row in qa_rows:
        sample_id = row["sample_id"]
        if sample_id not in conversations:
            raise ValueError(f"QA row refers to unknown sample_id {sample_id!r}.")
        answer = row.get("answer", "") or ""
        last_evidence = row.get("last_evidence_chunk", "")
        qa = {
            "qa_sign": int(row["qa_sign"]),
            "split": row.get("split", ""),
            "question": row.get("question", ""),
            "answer": answer,
            "category": int(row["category"]) if row.get("category", "").isdigit() else None,
            "evidence_ids": _json_list(row.get("evidence_ids_normalized")),
            "evidence_sessions": _json_list(row.get("evidence_sessions")),
            "last_evidence_chunk": int(last_evidence) if last_evidence.isdigit() else None,
            "has_complete_evidence": bool(last_evidence),
        }
        conversations[sample_id].setdefault("questions", []).append(qa)

    for conversation in conversations.values():
        conversation["questions"] = sorted(
            conversation.get("questions", []), key=lambda item: item["qa_sign"]
        )
        conversation["questions_by_last_chunk"] = defaultdict(list)
        for question in conversation["questions"]:
            if question["last_evidence_chunk"] is not None:
                conversation["questions_by_last_chunk"][question["last_evidence_chunk"]].append(question)

    return conversations


def get_split_samples(
    conversations: dict[str, dict[str, Any]], split: str
) -> list[dict[str, Any]]:
    return [
        conversation
        for conversation in conversations.values()
        if conversation["chunks"] and conversation["chunks"][0]["turns"][0].get("split") == split
    ]
