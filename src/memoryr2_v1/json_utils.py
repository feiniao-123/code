from __future__ import annotations

from dataclasses import dataclass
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


QA_ANSWER_FORMATS = ("compact", "legacy")
DEFAULT_QA_ANSWER_FORMAT = "compact"
ANSWER_FIRST = re.compile(r'^\{\s*"answer"\s*:\s*')


def _unique_json_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise DuplicateJSONField("Duplicate object key in QA output")
    return fields


class DuplicateJSONField(ValueError):
    pass


@dataclass
class QAResponse:
    answer: str
    citations: list[str]
    reason: str
    status: str
    format_valid: bool

    def diagnostics(self, answer_format: str) -> dict[str, str | bool]:
        return {
            "qa_answer_format": answer_format,
            "qa_output_status": self.status,
            "qa_output_format_valid": self.format_valid,
        }


def _recover_first_answer(candidate: str) -> str:
    candidate = re.sub(r"^\x60{3}(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    match = ANSWER_FIRST.match(candidate)
    if match is None:
        return ""
    try:
        answer, end = json.JSONDecoder().raw_decode(candidate, match.end())
    except json.JSONDecodeError:
        return ""
    trailing = candidate[end:].lstrip()
    return answer.strip() if isinstance(answer, str) and (not trailing or trailing.startswith(",")) else ""


def parse_qa_response(text: str, answer_format: str = DEFAULT_QA_ANSWER_FORMAT) -> QAResponse:
    candidate = text.strip()
    fenced = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        candidate = fenced[1]
    try:
        envelope = json.loads(candidate, object_pairs_hook=_unique_json_fields) if candidate else None
    except DuplicateJSONField:
        return QAResponse("", [], "", "format_error", False)
    except json.JSONDecodeError:
        envelope = None
    fields = envelope if isinstance(envelope, dict) else {}
    answer = fields.get("answer")
    citations = fields.get("citations")
    valid_citations = isinstance(citations, list) and all(
        isinstance(item, str) and item.strip() for item in citations
    )
    format_valid = isinstance(answer, str) and valid_citations

    if answer_format == "legacy":
        prediction, ids, reason = parse_answer(text)
        format_valid = format_valid and set(fields) == {"answer", "reason", "citations"} and isinstance(
            fields.get("reason"), str,
        )
        first_line, _, explanation = prediction.strip().partition("\n")
        abstained = first_line.strip().lower().rstrip(".") in {"i don't know", "i do not know"} and (
            not explanation.strip() or explanation.lstrip().lower().startswith("reason:")
        )
    else:
        if answer_format != DEFAULT_QA_ANSWER_FORMAT:
            raise ValueError(f"Unknown QA answer format: {answer_format!r}")
        format_valid = format_valid and set(fields) == {"answer", "citations"}
        prediction = answer.strip() if isinstance(answer, str) else ""
        if envelope is None and candidate:
            prediction = _recover_first_answer(candidate)
        ids = [
            item.strip() for item in citations if isinstance(item, str) and item.strip()
        ] if isinstance(citations, list) else []
        reason = ""
        if text.strip().casefold().rstrip(".") in {"i don't know", "i do not know"}:
            prediction = text.strip()
        abstained = prediction.casefold().rstrip(".") in {"i don't know", "i do not know"}

    if abstained:
        status = "abstained"
    elif prediction.strip():
        status = "answered"
    elif candidate and not isinstance(answer, str) and answer_format != "legacy":
        status = "format_error"
    else:
        status = "empty"
    return QAResponse(prediction, ids, reason, status, format_valid)
