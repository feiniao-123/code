from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any


TOKEN_RE = re.compile(r"\w+", re.UNICODE)
ARTICLES = {"a", "an", "the"}


def normalize_answer(text: str) -> list[str]:
    normalized = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [token for token in TOKEN_RE.findall(normalized) if token not in ARTICLES]


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_answer(prediction)
    reference_tokens = normalize_answer(reference)
    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)
    common = Counter(predicted_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def set_f1(predicted: set[str], expected: set[str]) -> float:
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    overlap = len(predicted & expected)
    return 2 * overlap / (len(predicted) + len(expected))


def evidence_recall(expected: set[str], found: set[str]) -> float:
    if not expected:
        return 0.0
    return len(expected & found) / len(expected)


def evidence_change_reward(gained: set[str], lost: set[str], weight: float) -> float:
    return weight * (len(gained) - len(lost))


def compare_evidence_claims(before: dict[str, set[str]], after: dict[str, set[str]]) -> tuple[set[str], set[str]]:
    gained = after.keys() - before.keys()
    lost = {dia_id for dia_id, claims in before.items() if not claims <= after.get(dia_id, set())}
    return gained, lost


def add_to_running_mean(
    values: dict[str, float], counts: dict[str, int], name: str, value: float,
) -> float:
    previous_mean = float(values.get(name, 0.0))
    count = int(counts.get(name, 0))
    current_mean = (previous_mean * count + float(value)) / (count + 1)
    values[name] = current_mean
    counts[name] = count + 1
    return current_mean - previous_mean


def uncited_evidence_ids(
    retrieved_ids: set[str], cited_ids: set[str], expected_ids: set[str],
) -> set[str]:
    return (retrieved_ids & expected_ids) - cited_ids


def citation_metrics(
    cited_memory_ids: list[str], retrieved_memory_ids: list[str], expected_dia_ids: set[str],
    memories_by_id: dict[str, dict[str, Any]],
) -> dict[str, float]:
    cited = set(cited_memory_ids)
    retrieved = set(retrieved_memory_ids)
    valid_citations = cited & retrieved
    cited_sources = {
        source.get("dia_id")
        for memory_id in valid_citations
        for source in memories_by_id.get(memory_id, {}).get("sources", [])
        if source.get("dia_id")
    }
    return {
        "citation_f1": (
            set_f1(cited_sources, expected_dia_ids) if expected_dia_ids else float(not cited)
        ),
        "citation_precision": len(cited_sources & expected_dia_ids) / max(len(cited_sources), 1),
        "citation_recall": len(cited_sources & expected_dia_ids) / max(len(expected_dia_ids), 1),
        "citation_validity": len(valid_citations) / max(len(cited), 1),
        "context_evidence_recall": evidence_recall(expected_dia_ids, {
            source.get("dia_id")
            for memory_id in retrieved
            for source in memories_by_id.get(memory_id, {}).get("sources", [])
            if source.get("dia_id")
        }),
    }


def question_reward(
    prediction: str, reference: str, cited_memory_ids: list[str],
    retrieved_memory_ids: list[str], expected_dia_ids: set[str],
    memories_by_id: dict[str, dict[str, Any]], citation_weight: float,
) -> dict[str, float]:
    answer_score = token_f1(prediction, reference)
    citations = citation_metrics(
        cited_memory_ids, retrieved_memory_ids, expected_dia_ids, memories_by_id
    )
    return {
        "answer_f1": answer_score,
        **citations,
        "total": answer_score + citation_weight * citations["citation_f1"],
    }
