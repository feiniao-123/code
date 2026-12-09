from __future__ import annotations

import json
import re
from typing import Any


DIA_RE = re.compile(r"D\s*(\d+)\s*:\s*(\d+)", re.IGNORECASE)


def normalize_dia_id(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    match = DIA_RE.fullmatch(value.strip())
    if not match:
        return ""
    return f"d{int(match.group(1))}:{int(match.group(2))}"


def parse_json_object(text: str) -> dict[str, Any] | None:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    for index, character in enumerate(candidate):
        if character != "{":
            continue
        try:
            result, _ = decoder.raw_decode(candidate[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    return None


FACT_FIELDS = ("subject", "predicate", "object", "attributive", "adverbial", "complement")


def valid_fact_fields(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == set(FACT_FIELDS)
        and all((isinstance(item, str) and item.strip()) or type(item) is int and item == 0
                for item in value.values())
        and all(isinstance(value[field], str) for field in ("subject", "predicate"))
    )


def parse_fact_list(text: str) -> tuple[list[dict[str, Any]], bool]:
    parsed = parse_json_object(text)
    if parsed is None or not isinstance(parsed.get("facts"), list):
        return [], False
    facts = [item for item in parsed["facts"] if isinstance(item, dict)]
    return facts, len(facts) == len(parsed["facts"])


def parse_selected_memory_ids(text: str) -> tuple[list[str], bool]:
    parsed = parse_json_object(text)
    if parsed is None or not isinstance(parsed.get("selected_memory_ids"), list):
        return [], False
    return [str(item) for item in parsed["selected_memory_ids"]], True


def parse_memory_operation(text: str) -> tuple[dict[str, Any], bool]:
    parsed = parse_json_object(text)
    if parsed is None:
        return {"operation": "NOOP"}, False
    if not isinstance(parsed.get("operation"), str):
        return {"operation": "NOOP"}, False
    return parsed, True


def parse_answer(text: str) -> tuple[str, list[str], str]:
    parsed = parse_json_object(text)
    if parsed is None:
        return text.strip(), [], ""
    answer = parsed.get("answer", "")
    citations = parsed.get("citations", [])
    ids = []
    if isinstance(citations, list):
        for item in citations:
            if isinstance(item, dict):
                item = item.get("memory_id") or item.get("id")
            if isinstance(item, str) and item.strip():
                ids.append(item.strip())
    return str(answer), ids, str(parsed.get("reason", ""))
