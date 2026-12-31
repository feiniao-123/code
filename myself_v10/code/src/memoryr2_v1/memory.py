from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .json_utils import valid_fact_fields


QUERY_STOP_WORDS = frozenset(
    "a an and are as at be been by did do does for from had has have how i in is it of on or "
    "so that the their them they this to was were what when where which who why will with".split()
)


def _claim_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _verified_update(before, fact, proposed_text, requested_ids):
    """Keep provenance only for complete claims that are still present."""
    old_ids = {source["dia_id"] for source in before["sources"]}
    old_claims = before.get("source_claims")
    if old_claims is None:
        # A legacy multi-source record does not tell us which source backs which claim.
        old_claims = {dia_id: [before["fact_text"]] for dia_id in old_ids} if len(old_ids) == 1 else {}
    retained = {
        dia_id: claims for dia_id, claims in old_claims.items()
        if dia_id in old_ids and dia_id in requested_ids
    }
    incoming = str(fact.get("fact_text", "")).strip()
    incoming_key = _claim_key(incoming)
    known = {_claim_key(claim): claim for claims in retained.values() for claim in claims}
    known[incoming_key] = incoming
    proposed_key = _claim_key(proposed_text)
    old_text = before["fact_text"]
    if proposed_key in known:
        keys = [proposed_key]
    elif proposed_key == _claim_key(f"{old_text} {incoming}"):
        old_key = _claim_key(old_text)
        keys = [old_key] if old_key in known else [_claim_key(line) for line in old_text.splitlines() if line.strip()]
        keys.append(incoming_key)
    else:
        keys = [_claim_key(line) for line in proposed_text.splitlines() if line.strip()]
    if not incoming_key or incoming_key not in keys or any(key not in known for key in keys):
        return None
    claims_by_source = {
        dia_id: list(dict.fromkeys(known[_claim_key(claim)] for claim in claims if _claim_key(claim) in keys))
        for dia_id, claims in retained.items()
    }
    claims_by_source = {dia_id: claims for dia_id, claims in claims_by_source.items() if claims}
    keep_ids = set(claims_by_source)
    incoming_claims = claims_by_source.setdefault(str(fact["dia_id"]), [])
    if incoming not in incoming_claims:
        incoming_claims.append(incoming)
    return "\n".join(known[key] for key in dict.fromkeys(keys)), claims_by_source, keep_ids


class MemoryBank:
    """A versioned memory bank with deterministic vector candidate retrieval."""

    def __init__(self, sample_id: str, top_k: int, encoder, token_count, budget: int, recovery=None):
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
        self.recovery = dict(recovery or {})
        self.residual_tokens = 0
        if self.recovery:
            if not 0 <= self.recovery["fraction"] <= 1:
                raise ValueError("Invalid residual fraction")
            from functools import lru_cache
            self.token_count = lru_cache(maxsize=2048)(token_count)

    def core_cost(self, row):
        if not self.recovery:
            return self.token_count(row["fact_text"])
        payload = {k: row[k] for k in ("memory_id", "fact_text", "fact", "sources", "source_claims")}
        return self.token_count(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    def _rebalance(self, target, fact, action):
        from .residual import rebalance
        rebalance(self, target, fact, action)


    def export_state(self, include_history: bool = False) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "top_k": self.top_k,
            "records": copy.deepcopy(self.records),
            "recovery": self.recovery.copy(), "residual_tokens": self.residual_tokens,
            "operation_history": copy.deepcopy(self.operation_history) if include_history else [],
            "next_memory_number": self.next_memory_number,
            "memory_version": self._memory_version,
            "tokens_used": self.tokens_used,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], encoder, token_count, budget: int) -> "MemoryBank":
        bank = cls(str(state["sample_id"]), int(state["top_k"]), encoder, token_count, budget, state.get("recovery"))
        bank.residual_tokens = int(state.get("residual_tokens", 0))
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
        written_fields = fact.get("fact")
        if action == "ADD" and evicted_id and (
            evicted_id not in selected_candidate_ids or evicted_before is None
        ):
            error = "ADD eviction target must be one of the selected candidates."
        verified_claims = {}
        keep_ids = set()
        if action == "UPDATE" and before is not None and target_id in selected_candidate_ids and source_id and written_text:
            raw_keep_ids = operation.get("keep_source_dia_ids")
            requested_ids = {value for value in raw_keep_ids if isinstance(value, str)} if isinstance(raw_keep_ids, list) else set()
            update = _verified_update(before, fact, written_text, requested_ids)
            if update is None:
                error = "UPDATE text must include the new fact and may only reuse complete supported old claims."
            else:
                written_text, verified_claims, keep_ids = update
        old_target = before if action in {"UPDATE", "DELETE"} else evicted_before if action == "ADD" else None
        old_tokens = self.core_cost(old_target) if old_target else 0
        new_tokens = self.token_count(written_text) if action in {"ADD", "UPDATE"} else 0
        if self.recovery and action in ("ADD", "UPDATE"):
            if action == "ADD":
                number = self.next_memory_number
                mid = self._new_memory_id()
                self.next_memory_number = number
            else:
                mid = target_id
            sources = [s for s in (before or {}).get("sources", []) if s["dia_id"] in keep_ids]
            if not any(s["dia_id"] == source_id for s in sources):
                sources.append(dict(dia_id=source_id, session_id=fact.get("session_id"),
                                    session_time=fact.get("session_time", "")))
            new_tokens = self.core_cost(dict(memory_id=mid, fact_text=written_text, fact=written_fields,
                                              sources=sources, source_claims=verified_claims if action == "UPDATE"
                                              else {source_id: [written_text]}))
        projected = self.tokens_used - self.residual_tokens - old_tokens + new_tokens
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
                    "source_claims": {source_id: [written_text]},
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
                old_record["source_claims"] = verified_claims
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
            if self.recovery:
                self._rebalance(affected_id, fact, action)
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
        if self.recovery:
            event["residual_tokens"] = self.residual_tokens
            event["core_tokens"] = self.tokens_used - self.residual_tokens
        self.operation_history.append(event)
        return event

    def mark_citations(self, memory_ids: list[str]) -> None:
        for memory_id in set(memory_ids):
            if memory_id in self.records:
                self.records[memory_id]["citation_count"] = int(
                    self.records[memory_id].get("citation_count", 0)
                ) + 1

    def evidence_claims(self, evidence_ids: set[str]) -> dict[str, set[str]]:
        claims = {}
        for record in self.records.values():
            source_claims = record.get("source_claims", {})
            for source in record["sources"]:
                dia_id = source["dia_id"]
                if dia_id in evidence_ids:
                    claims.setdefault(dia_id, set()).update(
                        _claim_key(text) for text in source_claims.get(dia_id, [record["fact_text"]])
                    )
        return claims

    def answer_context(
        self, question: str, top_k: int | None = 10, *, method: str = "hybrid",
    ) -> list[dict[str, Any]]:
        if top_k is not None and top_k < 1:
            return []
        if self.recovery and self.residual_tokens:
            from .residual import read_view
            view = copy.copy(self)
            view.records = {mid: read_view(row) for mid, row in self.records.items()}
            view.residual_tokens = 0
            return view.answer_context(question, top_k, method=method)
        if method == "vector":
            return [record for record, _ in self.search(question, top_k=len(self.records) if top_k is None else top_k)]
        if method != "hybrid":
            raise ValueError(f"Unknown QA retrieval method {method!r}.")
        if not self.records or not question.strip():
            return []

        def terms(text):
            return set(re.findall(r"[^\W_]+", text.casefold())) - QUERY_STOP_WORDS

        query_terms = terms(question)
        documents = [
            (record, terms(record["fact_text"]) | terms(" ".join(
                str(source.get("session_time") or "") for source in record.get("sources", [])
            )))
            for record in self.records.values()
        ]
        frequency = Counter(term for _, words in documents for term in words & query_terms)
        weights = {
            term: math.log1p((len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5))
            for term in frequency
        }
        weight_total = sum(weights.values()) or 1.0
        query_vector = self.encoder.cached(question)
        ranked = []
        for record, words in documents:
            similarity = float(query_vector @ self.encoder.cached(record["fact_text"]))
            lexical = sum(weights[term] for term in sorted(words & weights.keys())) / weight_total
            if similarity > 0 or lexical > 0:
                score = 0.75 * max(0.0, similarity) + 0.25 * lexical
                ranked.append((score, record["memory_id"], record))

        covered_sources: dict[str, set[str]] = {}
        candidates = []
        for _, _, record in sorted(ranked, key=lambda item: (-item[0], item[1])):
            text = " ".join(record["fact_text"].casefold().split())
            sources = {source["dia_id"] for source in record.get("sources", []) if source.get("dia_id")}
            if text in covered_sources and sources <= covered_sources[text]:
                continue
            covered_sources.setdefault(text, set()).update(sources)
            candidates.append(record)
            if len(candidates) == top_k:
                break
        return candidates

    def evidence_candidates(self, expected_ids: set[str]) -> list[dict[str, Any]]:
        """Rank gold-source candidates, retaining distinct facts from the same source."""
        candidates = []
        for record in self.records.values():
            evidence = {source["dia_id"] for source in record["sources"]} & expected_ids
            if evidence:
                from .residual import read_view
                candidates.append((read_view(record), evidence))
        missing = set(expected_ids)
        chosen = []
        seen = set()
        while candidates:
            index = max(
                range(len(candidates)),
                key=lambda i: (len(candidates[i][1] & missing), len(candidates[i][1])),
            )
            record, evidence = candidates.pop(index)
            key = (_claim_key(record["fact_text"]), frozenset(evidence))
            if key in seen:
                continue
            chosen.append(record)
            seen.add(key)
            missing -= evidence
        return chosen


def write_memory_json(directory: Path, name: str, payload):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return path


def read_memory_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
