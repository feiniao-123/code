from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .json_utils import valid_fact_fields


class MemoryBank:
    """A versioned memory bank with deterministic vector candidate retrieval."""

    def __init__(self, sample_id: str, top_k: int, encoder, token_count, budget: int):
        self.sample_id = sample_id
        self.top_k = top_k
        self.records: dict[str, dict[str, Any]] = {}
        self.operation_history: list[dict[str, Any]] = []
        self.next_memory_number = 1
        self._memory_version = 0
        self.encoder = encoder
        self.token_count = token_count
        self.budget = budget
        self.tokens_used = 0

    def export_state(self, include_history: bool = False) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "top_k": self.top_k,
            "records": copy.deepcopy(self.records),
            "operation_history": copy.deepcopy(self.operation_history) if include_history else [],
            "next_memory_number": self.next_memory_number,
            "memory_version": self._memory_version,
            "tokens_used": self.tokens_used,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], encoder, token_count, budget: int) -> "MemoryBank":
        bank = cls(str(state["sample_id"]), int(state["top_k"]), encoder, token_count, budget)
        bank.records = copy.deepcopy(state["records"])
        bank.operation_history = copy.deepcopy(state["operation_history"])
        bank.next_memory_number = int(state["next_memory_number"])
        bank._memory_version = int(state.get("memory_version", 0))
        bank.tokens_used = int(state["tokens_used"]) if "tokens_used" in state else sum(
            token_count(record["fact_text"]) for record in bank.records.values()
        )
        return bank

    def _new_memory_id(self) -> str:
        value = f"{self.sample_id}-m{self.next_memory_number:06d}"
        self.next_memory_number += 1
        return value

    def search(self, query: str, top_k: int | None = None) -> list[tuple[dict[str, Any], float]]:
        if not self.records or not query.strip():
            return []
        query_vector = self.encoder.cached(query)
        scores = (
            (memory_id, float(query_vector @ self.encoder.cached(record["fact_text"])))
            for memory_id, record in self.records.items()
        )
        ranked = sorted(
            scores, key=lambda item: (-item[1], item[0])
        )
        limit = self.top_k if top_k is None else top_k
        return [
            ({**copy.deepcopy(self.records[memory_id]), "similarity": float(score)}, float(score))
            for memory_id, score in ranked[:limit]
            if score > 0.0
        ]

    def apply(
        self,
        operation: dict[str, Any],
        fact: dict[str, Any],
        selected_candidate_ids: set[str],
        chunk_sign: int,
        role_action_id: str,
        matcher_action_id: str = "",
    ) -> dict[str, Any]:
        action = str(operation.get("operation", "NOOP")).strip().upper()
        target_id = str(operation.get("memory_id") or "")
        source_id = str(fact.get("dia_id", ""))
        fact_id = str(fact.get("fact_id", ""))
        before = copy.deepcopy(self.records.get(target_id)) if target_id else None
        evicted_id = str(operation.get("evict_memory_id") or "")
        evicted_before = copy.deepcopy(self.records.get(evicted_id)) if evicted_id else None
        affected_id: str | None = None
        error = ""
        lineage = [
            action_id
            for action_id in (fact.get("extractor_action_id"), matcher_action_id, role_action_id)
            if action_id
        ]
        written_text = str(
            (operation.get("fact_text") if action == "UPDATE" else None) or fact.get("fact_text", "")
        ).strip()
        written_fields = (operation.get("fact") if action == "UPDATE" else None) or fact.get("fact")
        if action == "ADD" and evicted_id and (
            evicted_id not in selected_candidate_ids or evicted_before is None
        ):
            error = "ADD eviction target must be one of the selected candidates."
        old_target = before if action in {"UPDATE", "DELETE"} else evicted_before if action == "ADD" else None
        old_tokens = self.token_count(old_target["fact_text"]) if old_target else 0
        new_tokens = self.token_count(written_text) if action in {"ADD", "UPDATE"} else 0
        projected = self.tokens_used - old_tokens + new_tokens
        overflow = max(0, projected - self.budget)

        if error:
            pass
        elif action in {"UPDATE", "DELETE"} and (target_id not in selected_candidate_ids or before is None):
            error = f"{action} target must be one of the selected candidates."
        elif action in {"ADD", "UPDATE"} and (not source_id or not written_text):
            error = f"{action} requires a source dia_id and fact_text."
        elif action in {"ADD", "UPDATE"} and not valid_fact_fields(written_fields):
            error = f"{action} requires a valid structured fact."
        elif action in {"ADD", "UPDATE"} and overflow:
            error = "The write would exceed the memory token budget."
        elif action == "ADD":
            if evicted_id:
                del self.records[evicted_id]
            affected_id = self._new_memory_id()
            self.records[affected_id] = {
                    "memory_id": affected_id,
                    "sample_id": self.sample_id,
                    "fact_id": fact_id,
                    "source_fact_ids": [fact_id] if fact_id else [],
                    "fact": copy.deepcopy(written_fields),
                    "fact_text": written_text,
                    "sources": [{
                        "dia_id": source_id,
                        "session_id": fact.get("session_id"),
                        "session_time": fact.get("session_time", ""),
                    }],
                    "source_facts": {source_id: fact_id},
                    "source_actions": {source_id: lineage},
                    "created_chunk": chunk_sign,
                    "updated_chunk": chunk_sign,
                    "citation_count": 0,
            }
        elif action == "DELETE":
            affected_id = target_id
            del self.records[target_id]
        elif action == "UPDATE":
            if before is not None:
                affected_id = target_id
                old_record = self.records[target_id]
                old_sources = old_record.get("sources", [])
                raw_keep_ids = operation.get("keep_source_dia_ids") or []
                if not isinstance(raw_keep_ids, list):
                    raw_keep_ids = []
                keep_ids = {
                    str(value)
                    for value in raw_keep_ids
                    if isinstance(value, str)
                }
                allowed_old_ids = {item.get("dia_id") for item in old_sources}
                keep_ids &= allowed_old_ids
                new_sources = [item for item in old_sources if item.get("dia_id") in keep_ids]
                if source_id and source_id not in {item.get("dia_id") for item in new_sources}:
                    new_sources.append({
                        "dia_id": source_id,
                        "session_id": fact.get("session_id"),
                        "session_time": fact.get("session_time", ""),
                    })
                old_record["fact"] = copy.deepcopy(written_fields)
                old_record["fact_text"] = written_text
                old_record["sources"] = new_sources
                previous_actions = old_record.get("source_actions", {})
                update_actions = [role_action_id, matcher_action_id] if matcher_action_id else [role_action_id]
                old_record["source_actions"] = {
                    dia_id: list(dict.fromkeys(previous_actions.get(dia_id, []) + update_actions))
                    for dia_id in keep_ids
                }
                old_record["source_actions"][source_id] = list(
                    dict.fromkeys(old_record["source_actions"].get(source_id, []) + lineage + update_actions)
                )
                previous_facts = old_record.get("source_facts", {})
                old_record["source_facts"] = {
                    **{dia_id: previous_facts[dia_id] for dia_id in keep_ids if dia_id in previous_facts},
                    source_id: fact_id,
                }
                old_record["source_fact_ids"] = list(dict.fromkeys(old_record["source_facts"].values()))
                old_record["updated_chunk"] = chunk_sign
        elif action != "NOOP":
            error = f"Unsupported operation {action!r}."

        if affected_id and not error:
            self._memory_version += 1
            self.tokens_used = projected
        after = copy.deepcopy(self.records.get(affected_id)) if affected_id else None
        event = {
            "operation_id": f"{role_action_id}:memory",
            "role_action_id": role_action_id,
            "sample_id": self.sample_id,
            "chunk_sign": chunk_sign,
            "fact_id": fact_id,
            "source_dia_id": source_id,
            "selected_candidate_ids": sorted(selected_candidate_ids),
            "operation": action if not error else "INVALID",
            "target_memory_id": target_id or None,
            "affected_memory_id": affected_id,
            "before": before,
            "after": after,
            "error": error,
            "budget_overflow": overflow if action in {"ADD", "UPDATE"} else 0,
            "evicted_memory_id": evicted_id if affected_id and action == "ADD" else None,
            "evicted": evicted_before if affected_id and action == "ADD" else None,
        }
        self.operation_history.append(event)
        return event

    def mark_citations(self, memory_ids: list[str]) -> None:
        for memory_id in set(memory_ids):
            if memory_id in self.records:
                self.records[memory_id]["citation_count"] = int(
                    self.records[memory_id].get("citation_count", 0)
                ) + 1

    def answer_context(self, question: str, top_k: int = 10) -> list[dict[str, Any]]:
        return [record for record, _ in self.search(question, top_k=top_k)]


def write_memory_json(directory: Path, name: str, payload):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return path


def read_memory_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
