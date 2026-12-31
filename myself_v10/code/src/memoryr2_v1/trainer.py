from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import fmean
from time import monotonic
from typing import Any

import torch.distributed as dist

from .write_feedback import candidate_quality, manager_options, historical_feedback, shared_schedule
from .data import load_locomo
from .branching import group_relative_advantages, local_branch_advantages, stable_signature
from .fidelity import fact_fidelity
from .json_utils import (
    DEFAULT_QA_ANSWER_FORMAT,
    normalize_dia_id,
    parse_qa_response,
    parse_fact_list,
    parse_memory_operation,
    parse_selected_memory_ids,
    valid_fact_fields,
)
from .memory import MemoryBank, write_memory_json
from .policy import ActionRecord, MultiRolePolicy
from .future_value import make_probe
from .joint_read import read_question, training_questions
from .prompts import (
    pack_answer_context,
    build_extractor_prompt,
    build_manager_prompt,
    build_matcher_prompt,
)
from .rewards import (
    add_to_running_mean,
    compare_evidence_claims,
    evidence_change_reward,
    evidence_recall,
    question_reward,
    set_f1,
    uncited_evidence_ids,
)


ProgressCallback = Callable[[str, int, int], None]
REWARD_COMPONENT_NAMES = (
    "extractor_evidence",
    "source_grounding",
    "extractor_detail_coverage",
    "extractor_detail_error",
    "ungrounded_fact",
    "matcher_evidence_effect",
    "matcher_candidate_quality",
    "matcher_unnecessary_candidates",
    "matcher_delayed_retrieval",
    "manager_evidence_delta",
    "manager_replay_outcome",
    "manager_delayed_retrieval",
    "memory_token_cost",
    "memory_budget",
    "invalid_operation",
    "format_error",
    "qa_answer",
    "qa_cross_session",
    "read_cross_session",
    "qa_retrieval",
    "qa_citation",
    "qa_missing_citation",
    "qa_retrieval_gap",
    "qa_wrong_citation",
    "rare_branch",
    "future_prediction",
    "read_answer",
    "read_citation",
    "read_context",
)
QA_REWARD_COMPONENTS = tuple(name for name in REWARD_COMPONENT_NAMES if name.startswith("qa_"))


class MemoryRLTrainer:
    """Group-relative training on sequential conversation rollouts."""

    def __init__(self, config: dict[str, Any], accelerator: Any, encoder):
        self.config = config
        self.accelerator = accelerator
        self.joint = config.get("joint_memory", {})
        self.future = self.joint.get("future", {})
        self.future_idf = {}
        self.policy = MultiRolePolicy(config, accelerator)
        self.top_k = int(config["retrieval_top_k"])
        self.qa_top_k = int(config["qa_retrieval_top_k"])
        self.qa_retrieval = config.get("qa_retrieval_method", "vector")
        self.qa_answer_format = config.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT)
        self.local_branch = config.get("local_branch_replay", {})
        self.exploration = config.get("exploration", {})
        self.exploration_temperature_start = float(self.exploration.get("temperature_start", 1.0))
        self.exploration_temperature_end = float(self.exploration.get("temperature_end", 1.0))
        self.exploration_anneal_epochs = max(1, int(self.exploration.get("anneal_epochs", 1)))
        if not all(0.05 <= value <= 2.0 for value in (
                self.exploration_temperature_start, self.exploration_temperature_end)):
            raise ValueError("Exploration temperatures must be between 0.05 and 2.0.")
        self.replay_samples = int(self.local_branch.get("samples", 4))
        self.replay_limit = int(self.local_branch.get("anchors_per_conversation", 0))
        self.replay_interval = int(self.local_branch.get("chunk_interval", 7))
        self.replay_horizon = int(self.local_branch.get("lookahead_chunks", 0))
        self.replay_future_facts = int(self.local_branch.get("lookahead_facts_per_chunk", 1))
        self.replay_lookahead_weight = float(self.local_branch.get("lookahead_weight", 0.3))
        if (self.replay_samples < 2 or self.replay_limit < 0 or self.replay_interval < 1
                or self.replay_horizon < 0 or self.replay_future_facts < 1 or self.replay_lookahead_weight < 0):
            raise ValueError("Invalid local replay sample count, limit, interval or lookahead settings.")
        terminal_limit = config.get("terminal_cross_session_questions")
        if terminal_limit is not None and (not isinstance(terminal_limit, int) or terminal_limit < 0):
            raise ValueError("The terminal cross-session question count must be a nonnegative integer.")
        self.memory_budget = int(config["memory_token_budget"])
        self.weights = config["reward_weights"]
        self.encoder = encoder
        self.memory_root = Path(config["output_dir"]) / "memory" / f"rank-{accelerator.process_index:02d}"
        self.token_count = lambda text: len(self.policy.tokenizer.encode(text, add_special_tokens=False))

    def exploration_temperature(self, epoch: int) -> float:
        """Anneal training-time sampling without changing deterministic evaluation."""
        progress = min(1.0, max(0.0, (int(epoch) - 1) / self.exploration_anneal_epochs))
        return self.exploration_temperature_start + progress * (
            self.exploration_temperature_end - self.exploration_temperature_start
        )

    @staticmethod
    def _canonical_text(value: Any) -> str:
        text = unicodedata.normalize("NFKC", str(value)).casefold()
        return " ".join(text.split())

    @staticmethod
    def _add_reward(record: ActionRecord, name: str, value: float) -> None:
        value = float(value)
        if not value:
            return
        components = record.metadata.setdefault("reward_components", {})
        components[name] = float(components.get(name, 0.0)) + value
        record.reward += value

    @staticmethod
    def _add_question_reward(record: ActionRecord, name: str, value: float) -> None:
        value = float(value)
        components = record.metadata.setdefault("reward_components", {})
        counts = record.metadata.setdefault("reward_component_counts", {})
        record.reward += add_to_running_mean(components, counts, name, value)

    @classmethod
    def _memory_branch_identity(cls, record: dict[str, Any]) -> dict[str, Any]:
        return {
            "fact_text": cls._canonical_text(record.get("fact_text", "")),
            "source_dia_ids": sorted(
                str(source.get("dia_id", ""))
                for source in record.get("sources", [])
                if source.get("dia_id")
            ),
            "fact": record.get("fact", {}),
        }

    @staticmethod
    def _set_branch_signature(
        record: ActionRecord, context: Any, outcome: Any, outcome_summary: str,
        context_summary: str,
    ) -> None:
        record.metadata["branch_context_signature"] = stable_signature(context)
        record.metadata["branch_outcome_signature"] = stable_signature(outcome)
        record.metadata["branch_context_summary"] = context_summary[:240]
        record.metadata["branch_outcome_summary"] = outcome_summary[:240]

    @staticmethod
    def _memory_evidence_ids(memory: MemoryBank, evidence_ids: set[str]) -> set[str]:
        return {
            str(source.get("dia_id"))
            for record in memory.records.values()
            for source in record.get("sources", [])
            if source.get("dia_id") in evidence_ids
        }

    @staticmethod
    def _lineage_action_ids(memory_record: dict[str, Any], dia_ids: set[str]) -> set[str]:
        return {
            str(action_id)
            for dia_id, action_ids in memory_record.get("source_actions", {}).items()
            if dia_id in dia_ids
            for action_id in action_ids
        }

    def _assign_question_reward(
        self,
        result: dict[str, Any],
        records: list[ActionRecord],
        reward_weight: float = 1.0,
    ) -> None:
        evidence_ids = set(result.get("expected_evidence_ids", []))
        if not evidence_ids:
            return

        record_by_id = {
            record.action_id: record
            for record in records
            if record.valid and not record.metadata.get("branch_replay")
        }
        rewards_by_action: dict[str, dict[str, float]] = defaultdict(dict)

        def distribute(
            action_ids: set[str], component: str, value: float, *, retrieval_cap: float | None = None,
        ) -> None:
            linked = action_ids & record_by_id.keys()
            if not linked:
                return
            share = reward_weight * value / len(linked)
            for action_id in linked:
                components = rewards_by_action[action_id]
                components[component] = (
                    max(share, -retrieval_cap * components.get("qa_retrieval", 0.0))
                    if retrieval_cap is not None else share
                )

        support_ids = set(result.get("retrieved_correct_action_ids", []))
        if result["qa_output_status"] == "answered":
            distribute(support_ids, "qa_answer", result["answer_reward"])
        distribute(support_ids, "qa_retrieval", result["retrieval_reward"])
        distribute(support_ids, "qa_cross_session", result.get("cross_session_reward", 0.0))
        cited_support_ids = set(result.get("cited_correct_action_ids", []))
        citation_observable = result["qa_output_format_valid"] and result["qa_output_status"] == "answered"
        if citation_observable:
            distribute(cited_support_ids, "qa_citation", result["citation_reward"])
        uncited_action_ids = set(result.get("uncited_correct_action_ids", [])) if citation_observable else set()
        uncited_recall = len(result.get("uncited_correct_evidence_ids", [])) / len(evidence_ids)
        citation_omission_scale = min(1.0, max(0.0, float(self.weights.get("citation_omission_penalty", 0.25))))
        distribute(
            uncited_action_ids,
            "qa_missing_citation",
            -citation_omission_scale * float(self.weights["citation"]) * uncited_recall,
            retrieval_cap=citation_omission_scale,
        )

        missing = set(result.get("stored_but_not_retrieved_action_ids", []))
        missing_scale = float(self.weights.get("retrieval_gap_penalty", 0.2))
        distribute(
            missing,
            "qa_retrieval_gap",
            -missing_scale * float(self.weights.get("retrieval_evidence", 0.65))
            * len(result["stored_but_not_retrieved_evidence_ids"]) / len(evidence_ids),
        )
        wrong_citations = set(result.get("wrong_citation_action_ids", [])) if citation_observable else set()
        wrong_citation_penalty = min(
            float(self.weights.get("wrong_citation_max", 0.2)),
            float(self.weights.get("wrong_citation_penalty", 0.25))
            * float(self.weights["citation"])
            * (1.0 - float(result["citation_precision"])),
        )
        distribute(
            wrong_citations,
            "qa_wrong_citation",
            -wrong_citation_penalty,
        )
        for action_id, components in rewards_by_action.items():
            record = record_by_id[action_id]
            for name in QA_REWARD_COMPONENTS:
                self._add_question_reward(record, name, components.get(name, 0.0))

    def _score_question(
        self, question: dict[str, Any], memory: MemoryBank, memories: list[dict[str, Any]],
        response: str, *, mark=True,
    ) -> dict[str, Any]:
        retrieved_ids = [record["memory_id"] for record in memories]
        parsed = parse_qa_response(response, self.qa_answer_format)
        prediction, citations, reason = parsed.answer, parsed.citations, parsed.reason
        scored = question_reward(
            prediction=prediction,
            reference=question.get("answer", ""),
            cited_memory_ids=citations,
            retrieved_memory_ids=retrieved_ids,
            expected_dia_ids=set(question.get("evidence_ids", [])),
            memories_by_id=memory.records,
            citation_weight=float(self.weights["citation"]),
        )
        answerable = bool(str(question.get("answer") or "").strip()) and question["category"] != 5
        if not answerable:
            scored["answer_f1"] = 0.0
        expected_ids = set(question.get("evidence_ids", []))
        retrieved_source_ids = {
            str(source.get("dia_id"))
            for memory_id in retrieved_ids
            for source in memory.records[memory_id].get("sources", [])
            if source.get("dia_id")
        }
        correct_retrieved_sources = retrieved_source_ids & expected_ids
        context_precision = len(correct_retrieved_sources) / max(len(retrieved_source_ids), 1)
        context_recall = len(correct_retrieved_sources) / max(len(expected_ids), 1)
        context_f1 = set_f1(retrieved_source_ids, expected_ids) if expected_ids else 0.0
        retrieved_correct_action_ids = {
            action_id
            for memory_id in retrieved_ids
            for action_id in self._lineage_action_ids(memory.records[memory_id], expected_ids)
        }
        cited_ids = set(citations) & set(retrieved_ids)
        cited_correct_action_ids = {
            action_id
            for memory_id in cited_ids
            for action_id in self._lineage_action_ids(memory.records[memory_id], expected_ids)
        }
        cited_source_ids = {
            str(source.get("dia_id"))
            for memory_id in cited_ids
            for source in memory.records[memory_id].get("sources", [])
            if source.get("dia_id")
        }
        uncited_correct_evidence_ids = uncited_evidence_ids(
            retrieved_source_ids, cited_source_ids, expected_ids
        )
        uncited_correct_action_ids = {
            action_id
            for memory_id in retrieved_ids
            for action_id in self._lineage_action_ids(
                memory.records[memory_id], uncited_correct_evidence_ids
            )
        }
        wrong_citation_action_ids = {
            action_id
            for memory_id in cited_ids
            for action_id in self._lineage_action_ids(
                memory.records[memory_id],
                {
                    str(source.get("dia_id"))
                    for source in memory.records[memory_id].get("sources", [])
                    if source.get("dia_id") and source.get("dia_id") not in expected_ids
                },
            )
        }
        stored_missing_ids = (
            self._memory_evidence_ids(memory, expected_ids) - correct_retrieved_sources
        )
        stored_but_not_retrieved_action_ids = {
            action_id
            for memory_record in memory.records.values()
            for action_id in self._lineage_action_ids(memory_record, stored_missing_ids)
        } - retrieved_correct_action_ids
        valid_citations = set(citations) & set(retrieved_ids)
        if mark:
            memory.mark_citations(list(valid_citations))
        answer_component = float(self.weights.get("answer", 0.35)) * scored["answer_f1"]
        retrieval_component = float(self.weights.get("retrieval_evidence", 0.65)) * context_f1
        citation_component = float(self.weights["citation"]) * scored["citation_f1"] if expected_ids else 0.0
        complete_cross = (answerable and question.get("has_complete_evidence")
                          and len({source.split(":", 1)[0] for source in expected_ids}) > 1
                          and expected_ids <= retrieved_source_ids)
        cross = float(self.weights.get("cross_session", 0.0)) if complete_cross else 0.0
        total = answer_component + retrieval_component + citation_component + cross
        return {
            "qa_sign": question["qa_sign"],
            "answerable": answerable,
            "prediction": prediction,
            "raw_answer": response,
            "reason": reason,
            **parsed.diagnostics(self.qa_answer_format),
            "citations": citations,
            "retrieved_memory_ids": retrieved_ids,
            "context_evidence_ids": sorted(retrieved_source_ids),
            "expected_evidence_ids": sorted(expected_ids),
            "context_evidence_precision": context_precision,
            "context_evidence_recall": context_recall,
            "context_evidence_f1": context_f1,
            "retrieved_correct_action_ids": sorted(retrieved_correct_action_ids),
            "cited_correct_action_ids": sorted(cited_correct_action_ids),
            "uncited_correct_action_ids": sorted(uncited_correct_action_ids),
            "uncited_correct_evidence_ids": sorted(uncited_correct_evidence_ids),
            "stored_but_not_retrieved_action_ids": sorted(stored_but_not_retrieved_action_ids),
            "stored_but_not_retrieved_evidence_ids": sorted(stored_missing_ids),
            "wrong_citation_action_ids": sorted(wrong_citation_action_ids),
            "answer_reward": answer_component,
            "cross_session_reward": cross,
            "retrieval_reward": retrieval_component,
            "citation_reward": citation_component,
            **scored,
            "total": total,
        }

    def _score_questions(
        self, questions, memory, records, reward_weight, stage, progress, chunk_sign, *, terminal=False,
    ) -> list[dict[str, Any]]:
        if progress and questions:
            progress(stage, 0, len(questions))
        results = []
        if self.joint:
            for question in questions:
                results.append(read_question(self, question, memory, records, reward_weight, chunk_sign, terminal))
                if progress:
                    progress(stage, len(results), len(questions))
            return results
        batch_size = self.policy.qa_batch_size
        for start in range(0, len(questions), batch_size):
            batch = questions[start:start + batch_size]
            packed = [
                pack_answer_context(
                    self.policy.tokenizer, question["question"],
                    memory.answer_context(question["question"], None, method=self.qa_retrieval),
                    int(self.config["max_prompt_tokens"]), top_k=self.qa_top_k,
                    answer_format=self.qa_answer_format,
                )
                for question in batch
            ]
            answers = self.policy.answer_ids_batch([ids for ids, _ in packed])
            for question, (ids, context), response in zip(batch, packed, answers, strict=True):
                result = self._score_question(question, memory, context, response)
                result["qa_prompt_tokens"] = len(ids)
                self._assign_question_reward(result, records, reward_weight)
                results.append(result)
            if progress:
                progress(stage, len(results), len(questions))
        return results

    def _build_facts(
        self,
        raw_facts: list[dict[str, Any]],
        chunk: dict[str, Any],
        source_text: dict[str, str],
        sample_id: str,
        rank: int,
    ) -> tuple[list[dict[str, Any]], int, int]:
        chunk_dia_ids = set(source_text)
        facts: list[dict[str, Any]] = []
        ungrounded = 0
        malformed = 0
        for fact_index, raw_fact in enumerate(raw_facts):
            dia_id = normalize_dia_id(raw_fact.get("dia_id"))
            fact_text = str(raw_fact.get("fact_text", "")).strip()
            if dia_id not in chunk_dia_ids or not fact_text:
                ungrounded += 1
                continue
            if not valid_fact_fields(raw_fact.get("fact")):
                malformed += 1
                continue
            facts.append(
                {
                    **raw_fact,
                    "fact_id": f"global:{sample_id}:{chunk['chunk_sign']}:{rank}:{fact_index}",
                    "sample_id": sample_id,
                    "dia_id": dia_id,
                    "fact_text": fact_text,
                    "source_text": source_text[dia_id],
                    "session_time": chunk.get("session_time", ""),
                    "session_id": chunk["session_id"],
                    "chunk_sign": chunk["chunk_sign"],
                }
            )
        return facts, ungrounded, malformed

    def _matcher_selection(self, record, candidate_ids):
        selected, valid = parse_selected_memory_ids(record.metadata["completion_text"])
        unique = list(dict.fromkeys(selected))
        valid = valid and len(unique) <= self.top_k and set(unique) <= candidate_ids
        return [memory_id for memory_id in unique[:self.top_k] if memory_id in candidate_ids], valid

    def _evidence_delta(self, gained, lost):
        return evidence_change_reward(gained, lost, float(self.weights["manager_evidence"]))

    def _budget_overflow_penalty(self, overflow):
        scale = max(float(self.weights.get("memory_token_cost_scale", 64)), 1.0)
        return float(self.weights["memory_budget"]) * min(overflow / scale, 1.0)

    def _token_delta_reward(self, delta):
        scale = max(float(self.weights.get("memory_token_cost_scale", 64)), 1.0)
        return -float(self.weights.get("memory_token_cost", 0.05)) * max(-1.0, min(1.0, delta / scale))

    def _candidate_feedback(self, record, fact, pool, selected):
        weight = float(self.local_branch.get("candidate_weight", 0.0))
        quality = weight * candidate_quality(fact, pool, selected) if weight else 0.0
        record.metadata["candidate_advantage"] = quality
        if quality:
            self._add_reward(record, "matcher_candidate_quality", quality)

    def _replay_write(
        self, memory, fact, matcher, matcher_prompt, candidate_ids, manager, manager_prompt,
        selected_ids, evidence, replay_questions, future_chunks, remaining_facts, probe=None, *, pool,
    ):
        """Sample both roles at this write point without changing the live trajectory."""
        snapshot = memory.export_state()
        sources_of_interest = {fact["dia_id"]}
        for memory_id in candidate_ids:
            sources_of_interest.update(source["dia_id"] for source in memory.records[memory_id]["sources"])
        horizon = future_chunks[-1]["chunk_sign"] if future_chunks else fact["chunk_sign"]
        questions = [
            question for question in replay_questions
            if sources_of_interest.intersection(question["evidence_ids"])
            and question.get("has_complete_evidence")
            and question.get("last_evidence_chunk") is not None
            and question["last_evidence_chunk"] <= horizon
        ][:int(self.local_branch.get("questions_per_anchor", 2))]
        before_evidence = memory.evidence_claims(evidence)

        def visible_recall(bank, question):
            _, visible = pack_answer_context(
                self.policy.tokenizer, question["question"],
                bank.answer_context(question["question"], None, method=self.qa_retrieval),
                int(self.config["max_prompt_tokens"]), top_k=self.qa_top_k,
                answer_format=self.qa_answer_format,
            )
            if bank.recovery and question.get("answer") and question.get("category") != 5:
                from .rewards import normalize_answer
                expected = set(question["evidence_ids"])
                hits = [r for r in visible if any(s["dia_id"] in expected for s in r["sources"])]
                words = set(normalize_answer(question["answer"]))
                support = set(normalize_answer(" ".join(r["fact_text"] for r in hits)))
                if words:
                    coverage = evidence_recall(expected, {s["dia_id"] for r in hits for s in r["sources"]})
                    return 0.75 * coverage + 0.25 * len(words & support) / len(words)
            return evidence_recall(
                set(question["evidence_ids"]),
                {source["dia_id"] for record in visible for source in record["sources"]},
            )

        before_recalls = [visible_recall(memory, question) for question in questions]
        has_lookahead = bool(future_chunks and questions and self.replay_lookahead_weight)
        future_facts = list(remaining_facts[:self.replay_future_facts]) if has_lookahead else []
        lookahead_generations = 0
        if has_lookahead:
            future_evidence = {source for question in questions for source in question["evidence_ids"]}
            for chunk in future_chunks:
                response = self.policy.sample(
                    "extractor", build_extractor_prompt(memory.sample_id, chunk, chunk["replay_previous_turns"]),
                    "", "", stochastic=False,
                )
                lookahead_generations += 1
                raw, _ = parse_fact_list(response.metadata["completion_text"])
                source_text = {
                    normalize_dia_id(turn["dia_id"]): str(turn.get("text", "")) for turn in chunk["turns"]
                }
                source_text.pop("", None)
                extracted, _, _ = self._build_facts(
                    raw, chunk, source_text, memory.sample_id, self.accelerator.process_index,
                )
                extracted = extracted[:int(self.config["max_facts_per_chunk"])]
                extracted.sort(key=lambda item: item["dia_id"] not in future_evidence)
                future_facts.extend(extracted[:self.replay_future_facts])

        continuation_cache = {}

        def delayed_recall(bank):
            nonlocal lookahead_generations
            if not future_facts:
                return 0.0
            key = stable_signature([
                bank.next_memory_number, bank.tokens_used,
                [[record["memory_id"], record["fact"], record["fact_text"], record["sources"],
                  record.get("source_claims", {}), record.get("residuals", [])] for record in bank.records.values()],
            ])
            if key in continuation_cache:
                return continuation_cache[key]
            for next_fact in future_facts:
                pool = [record for record, _ in bank.search(next_fact["fact_text"], self.top_k)]
                match = self.policy.sample(
                    "matcher", build_matcher_prompt(next_fact, pool, self.top_k), "", "", stochastic=False,
                )
                selected, _ = self._matcher_selection(match, {record["memory_id"] for record in pool})
                change = self.policy.sample(
                    "manager", build_manager_prompt(next_fact, [bank.records[mid] for mid in selected],
                                                    self.memory_budget, bank.tokens_used),
                    "", "", stochastic=False,
                )
                operation, _ = parse_memory_operation(change.metadata["completion_text"])
                bank.apply(operation, next_fact, set(selected), next_fact["chunk_sign"], "replay:continuation")
                lookahead_generations += 2
            evidence_ids = {source for question in questions for source in question["evidence_ids"]}
            stored = bank.evidence_claims(evidence_ids)
            recall = fmean(
                0.75 * visible_recall(bank, question)
                + 0.25 * evidence_recall(set(question["evidence_ids"]), stored.keys())
                for question in questions
            )
            continuation_cache[key] = recall
            return recall

        probe_before = probe.score(memory) if probe else None

        def write_outcome(operation_record, selected):
            operation, valid_json = parse_memory_operation(operation_record.metadata["completion_text"])
            bank = MemoryBank.from_state(snapshot, self.encoder, memory.token_count, self.memory_budget)
            event = bank.apply(operation, fact, set(selected), fact["chunk_sign"], operation_record.action_id)
            gained, lost = compare_evidence_claims(before_evidence, bank.evidence_claims(evidence))
            token_delta = bank.tokens_used - memory.tokens_used
            score = self._evidence_delta(gained, lost) + self._token_delta_reward(token_delta)
            if not valid_json:
                score -= float(self.weights["format_error"])
            if event["error"]:
                score -= float(self.weights["invalid_operation"])
            if event["budget_overflow"]:
                score -= self._budget_overflow_penalty(event["budget_overflow"])
            if not valid_json or event["error"]:
                operation_record.metadata["invalid_action"] = True
            if operation_record.metadata.get("branch_replay"):
                operation_record.metadata["operation_event"] = event
            retrieval_deltas = [
                visible_recall(bank, question) - before
                for question, before in zip(questions, before_recalls, strict=True)
            ]
            if retrieval_deltas:
                immediate = fmean(retrieval_deltas)
                score += float(self.local_branch.get("retrieval_weight", 0.15)) * immediate
            outcome = {
                "operation": event["operation"],
                "target": event["target_memory_id"],
                "evicted": event["evicted_memory_id"],
                "token_delta_direction": (token_delta > 0) - (token_delta < 0),
                "sources": sorted(source["dia_id"] for source in (event["after"] or {}).get("sources", [])),
                "fact_text": (event["after"] or {}).get("fact_text"),
            } if not event["error"] and valid_json else {"operation": "INVALID"}
            # delayed_recall mutates its private bank, so score BEFORE the continuation.
            future = probe.gain(bank, probe_before) if probe else 0.0
            delayed = delayed_recall(bank)
            return score, stable_signature(outcome), delayed, future

        downstream = {}

        def candidate_value(selected):
            key = tuple(selected)
            if key not in downstream:
                prompt = build_manager_prompt(
                    fact, [memory.records[memory_id] for memory_id in selected],
                    self.memory_budget, memory.tokens_used,
                )
                fixed_manager = self.policy.sample(
                    "manager", prompt, manager.action_id, manager.group_key,
                    stochastic=False,
                )
                value, _, delayed, future = write_outcome(fixed_manager, selected)
                downstream[key] = value, delayed, future
            return downstream[key]

        alternatives = []
        generation_calls = 0
        requested_manager_operations = []
        if manager.role == "manager" and bool(self.local_branch.get("explicit_action_branches", True)):
            original_operation, _ = parse_memory_operation(
                manager.metadata.get("completion_text", "")
            )
            current_operation = str(original_operation.get("operation", "NOOP")).upper()
            requested_manager_operations = manager_options(fact, selected_ids, current_operation)
        for original, prompt in ((matcher, matcher_prompt), (manager, manager_prompt)):
            samples = [original]
            for index in range(1, self.replay_samples):
                generation_calls += 1
                requested_operation = (
                    requested_manager_operations[index - 1]
                    if original.role == "manager" and index <= len(requested_manager_operations)
                    else None
                )
                branch_prompt = prompt
                target = selected_ids[0] if requested_operation in ("UPDATE", "DELETE") else None
                if requested_operation:
                    branch_prompt = (
                        f"{prompt}\n\nCounterfactual branch requirement: return a valid JSON operation "
                        f"with operation exactly {requested_operation}. Keep all other fields grounded in the prompt."
                        f" Set memory_id to {json.dumps(target)}."
                    )
                if requested_operation and hasattr(prompt,"forced"):
                    branch_prompt=prompt.forced(requested_operation)
                sample = self.policy.sample(
                    original.role, branch_prompt, f"{original.action_id}:replay:{index}", original.group_key,
                    metadata={
                        "chunk_sign": fact["chunk_sign"],
                        "branch_replay": True,
                        "requested_operation": requested_operation,
                        "requested_target": target,
                        "exploration_temperature": self.exploration_temperature(
                            getattr(self, "current_epoch", 1)
                        ),
                    },
                )
                if sample.completion_ids:
                    sample.fact_id = fact["fact_id"]
                    sample.source_dia_ids = {fact["dia_id"]}
                    samples.append(sample)
                    alternatives.append(sample)
            scores = []
            outcomes = []
            delayed_scores = []
            actions = []
            accepted = []
            for sample in samples:
                if sample.role == "matcher":
                    selected, valid = self._matcher_selection(sample, candidate_ids)
                    if valid and sample is not original:
                        self._candidate_feedback(sample, fact, pool, selected)
                    action_name = "SELECT" if selected else "EMPTY"
                    sample.selected_memory_ids = set(selected)
                    sample.metadata["candidate_pool_ids"] = sorted(candidate_ids)
                    key = stable_signature(selected if valid else {"invalid": True})
                    value = delayed = future = 0.0
                    if selected and valid:
                        chosen, chosen_delayed, chosen_future = candidate_value(selected)
                        empty, empty_delayed, empty_future = candidate_value([])
                        future = max(-1.0, min(1.0, chosen_future - empty_future))
                        value = chosen - empty
                        delayed = chosen_delayed - empty_delayed
                    value = max(-0.4, min(0.4, value))
                    self._add_reward(sample, "matcher_evidence_effect", value)
                    if selected and not sample.metadata.get("candidate_advantage") and max(abs(value), abs(delayed), abs(future)) < 1e-8:
                        cost = float(self.local_branch.get("unnecessary_candidate_cost", 0.01))
                        self._add_reward(sample, "matcher_unnecessary_candidates", -cost)
                        value -= cost
                    if not valid:
                        sample.metadata["invalid_action"] = True
                        penalty = float(self.weights["format_error"])
                        value -= penalty
                        if sample is not original:
                            self._add_reward(sample, "format_error", -penalty)
                else:
                    value, key, delayed, future = write_outcome(sample, selected_ids)
                    op, _ = parse_memory_operation(sample.metadata["completion_text"])
                    action_name = op["operation"].upper()
                    request = sample.metadata.get("requested_operation")
                    if request:
                        event = sample.metadata["operation_event"]
                        matched = (not sample.metadata.get("invalid_action") and event["operation"] == request
                                   and event["target_memory_id"] == sample.metadata["requested_target"])
                        sample.metadata["request_matched"] = matched
                        if not matched:
                            continue
                    if sample is not original:
                        self._add_reward(sample, "manager_replay_outcome", value)
                accepted.append(sample)
                actions.append(None if sample.metadata.get("invalid_action") else action_name)
                if probe:
                    value += self._future_reward(sample, probe, future)
                scores.append(value)
                outcomes.append(key)
                delayed_scores.append(delayed)
            samples = accepted
            if future_facts:
                # The continuation is shared. Center the delayed component so a
                # common outcome does not inflate all actions' logged rewards.
                center = fmean(delayed_scores)
                component = f"{original.role}_delayed_retrieval"
                for index, sample in enumerate(samples):
                    delta = self.replay_lookahead_weight * (delayed_scores[index] - center)
                    self._add_reward(sample, component, delta)
                    scores[index] += delta
            # Candidate quality enters the optimizer directly once, including outside replay.
            history = self.write_history[original.metadata["history_key"]]
            feedback = historical_feedback(
                history, actions, [v + r.metadata.get("candidate_advantage", 0.0)
                                   for v, r in zip(scores, samples, strict=True)],
                float(self.local_branch.get("rarity_weight", 0.0)),
                float(self.weights.get("branch_value_scale", 0.5)),
            )
            adjusted = [v + row["adjustment"] for v, row in zip(scores, feedback, strict=True)]
            comparisons = local_branch_advantages(
                adjusted, outcomes, weight=0.0,
                value_scale=float(self.weights.get("branch_value_scale", 0.5)),
                std_floor=float(self.weights.get("reward_std_floor", 0.1)),
                clip=float(self.weights.get("advantage_clip", 2.0)),
            )
            for comparison, row in zip(comparisons, feedback, strict=True):
                comparison.update(row)
            for sample, comparison, value, outcome, delayed in zip(
                samples, comparisons, scores, outcomes, delayed_scores, strict=True,
            ):
                sample.metadata.update({
                    "branch_comparison_mode": "local_replay",
                    "branch_comparison_samples": len(samples),
                    "branch_local_outcome": outcome,
                    "branch_local_reward": value,
                    "branch_local_question_count": len(questions),
                    "branch_lookahead_facts": len(future_facts),
                    "branch_delayed_retrieval": delayed if future_facts else None,
                    "branch_outcome_count": len(set(outcomes)),
                    "branch_outcome_samples": sum(item == outcome for item in outcomes),
                    "branch_rarity": comparison["rarity"],
                    "branch_mean_reward": comparison["outcome_mean_reward"],
                    "branch_dominant_mean_reward": comparison["dominant_mean_reward"],
                    "branch_quality_delta": comparison["quality_delta"],
                    "local_branch_adjustment": comparison["adjustment"],
                    "local_branch_advantage": comparison["advantage"],
                })
        return alternatives, generation_calls + len(downstream) + lookahead_generations

    def _future_reward(self, record, probe, gain):
        delta = self.future["weight"] * gain
        self._add_reward(record, "future_prediction", delta)
        record.metadata["future_probe"] = {
            "target_chunk": probe.chunk_sign, "scored_tokens": sum(probe.mask), "gain": gain,
        }
        return delta

    def _process_chunk(
        self,
        sample_id: str,
        chunk: dict[str, Any],
        questions: list[dict[str, Any]],
        memory: MemoryBank,
        records: list[ActionRecord],
        conversation_evidence: set[str],
        previous_turns: list[dict[str, Any]],
        stage: str,
        *,
        epoch: int = 1,
        allow_local_replay: bool = False,
        allow_ordinary_replay: bool = False,
        replay_questions: tuple = (),
        future_chunks: tuple = (),
        probe=None,
        progress: ProgressCallback | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        start = monotonic()
        self.current_epoch = int(epoch)
        chunk_sign = chunk["chunk_sign"]
        probe_before = probe.score(memory) if probe else None
        action_prefix = f"{sample_id}:global:{chunk_sign}"
        exploration_temperature = self.exploration_temperature(epoch)
        current_dia_ids = {
            normalize_dia_id(str(turn.get("dia_id", ""))) for turn in chunk["turns"]
        }
        source_text = {
            normalize_dia_id(str(turn.get("dia_id", ""))): str(turn.get("text", ""))
            for turn in chunk["turns"]
            if normalize_dia_id(str(turn.get("dia_id", "")))
        }
        expected_evidence = set(chunk.get("session_evidences", [])) & current_dia_ids

        def action(role, slot, prompt, metadata=None):
            group_key = f"{action_prefix}:{role}"
            action_id = f"{group_key}:{slot}" if slot >= 0 else group_key
            return self.policy.sample(
                role, prompt, action_id, group_key,
                metadata={
                    **(metadata or {}),
                    "chunk_sign": chunk_sign,
                    "exploration_temperature": exploration_temperature,
                },
            )

        if progress:
            progress(f"{stage} extract facts", 0, 1)
        extractor_record = action(
            "extractor", -1, build_extractor_prompt(sample_id, chunk, previous_turns),
        )
        records.append(extractor_record)

        raw_facts, valid_json = parse_fact_list(extractor_record.metadata["completion_text"])
        facts, ungrounded_count, malformed = self._build_facts(
            raw_facts, chunk, source_text, sample_id, self.accelerator.process_index
        )
        facts = facts[:int(self.config["max_facts_per_chunk"])]
        extracted_ids = {fact["dia_id"] for fact in facts}
        extractor_record.source_dia_ids = extracted_ids
        facts_per_source = dict(sorted(Counter(fact["dia_id"] for fact in facts).items()))
        self._set_branch_signature(
            extractor_record,
            {"role": "extractor", "chunk": chunk_sign},
            {"evidence_dia_ids": sorted(extracted_ids), "facts_per_dia_id": facts_per_source},
            f"accepted facts={len(facts)} from evidence lines={len(extracted_ids)}",
            f"chunk={chunk_sign}",
        )
        for fact in facts:
            fact["extractor_action_id"] = extractor_record.action_id
        if expected_evidence:
            recall = evidence_recall(expected_evidence, extracted_ids)
            self._add_reward(
                extractor_record,
                "extractor_evidence",
                float(self.weights["extractor_evidence"]) * (2.0 * recall - 1.0),
            )
            extractor_record.metadata["evidence_recall"] = recall
        if not valid_json or malformed:
            self._add_reward(extractor_record, "format_error", -float(self.weights["format_error"]))
        if facts:
            similarities = [
                max(0.0, self.encoder.cosine(fact["fact_text"], fact["source_text"]))
                for fact in facts
            ]
            mean_similarity = sum(similarities) / len(similarities)
            extractor_record.metadata["source_similarity"] = mean_similarity
            self._add_reward(
                extractor_record,
                "source_grounding",
                float(self.weights["grounding"]) * (2.0 * mean_similarity - 1.0),
            )
        if ungrounded_count:
            invalid_fraction = min(1.0, ungrounded_count / max(len(raw_facts), 1))
            self._add_reward(
                extractor_record,
                "ungrounded_fact",
                -float(self.weights["ungrounded_fact"]) * invalid_fraction,
            )

        fidelity = fact_fidelity(facts, chunk["turns"], expected_evidence)
        extractor_record.metadata["fidelity"] = fidelity
        if fidelity["detail_total"]:
            self._add_reward(
                extractor_record, "extractor_detail_coverage",
                float(self.weights.get("extractor_detail_coverage", 0.0))
                * fidelity["detail_hits"] / fidelity["detail_total"],
            )
        if facts:
            self._add_reward(
                extractor_record, "extractor_detail_error",
                -float(self.weights.get("extractor_detail_error", 0.0))
                * fidelity["contradictions"] / len(facts),
            )

        replay_used = False
        ordinary_replay_used = False
        replay_seconds = 0.0
        replay_generations = 0
        facts_started = monotonic()
        if progress:
            progress(f"{stage} extract facts", 1, 1)
            progress(f"{stage} match and write", 0, len(facts))
        for fact_index, fact in enumerate(facts):
            retrieved_candidates = [record for record, _ in memory.search(fact.get("fact_text", ""), self.top_k)]
            candidate_ids = {record["memory_id"] for record in retrieved_candidates}
            if getattr(self, "cycle", None):
                fact = self.cycle.annotate(fact)
            matcher_prompt = build_matcher_prompt(fact, retrieved_candidates, self.top_k)
            matcher_record = action(
                "matcher", fact_index, matcher_prompt,
                metadata={"candidate_pool_ids": sorted(candidate_ids), "fact_slot": fact_index},
            )
            selected_ids, matcher_json_ok = self._matcher_selection(matcher_record, candidate_ids)
            matcher_record.selected_memory_ids = set(selected_ids)
            matcher_record.fact_id = str(fact.get("fact_id", ""))
            matcher_record.source_dia_ids = {fact["dia_id"]} if fact.get("dia_id") else set()
            matcher_record.source_dia_ids.update(
                source.get("dia_id")
                for candidate in retrieved_candidates
                if candidate.get("memory_id") in matcher_record.selected_memory_ids
                for source in candidate.get("sources", [])
                if source.get("dia_id")
            )
            matcher_record.metadata["selected_memory_ids"] = selected_ids
            candidate_semantics = [
                self._memory_branch_identity(candidate)
                for candidate in retrieved_candidates
            ]
            selected_semantics = [
                self._memory_branch_identity(memory.records[memory_id])
                for memory_id in selected_ids
                if memory_id in memory.records
            ]
            selected_semantics.sort(key=stable_signature)
            matcher_context = {
                "fact_text": self._canonical_text(fact["fact_text"]),
                "fact_fields": fact["fact"],
                "source_dia_id": fact["dia_id"],
                "candidate_pool": candidate_semantics,
            }
            self._set_branch_signature(
                matcher_record,
                matcher_context,
                selected_semantics,
                f"selected {len(selected_semantics)} of {len(candidate_semantics)} candidates",
                f"source={fact['dia_id']}; candidates={len(candidate_semantics)}",
            )
            if not matcher_json_ok:
                matcher_record.metadata["invalid_action"] = True
                self._add_reward(matcher_record, "format_error", -float(self.weights["format_error"]))
            if matcher_json_ok:
                self._candidate_feedback(matcher_record, fact, retrieved_candidates, selected_ids)
            records.append(matcher_record)

            selected_candidates = [
                memory.records[memory_id]
                for memory_id in selected_ids
                if memory_id in memory.records
            ]
            manager_prompt = build_manager_prompt(fact, selected_candidates, self.memory_budget, memory.tokens_used)
            manager_record = action(
                "manager", fact_index, manager_prompt, metadata={"fact_slot": fact_index},
            )
            operation, manager_json_ok = parse_memory_operation(
                manager_record.metadata["completion_text"]
            )
            if not manager_json_ok:
                manager_record.metadata["invalid_action"] = True
                self._add_reward(manager_record, "format_error", -float(self.weights["format_error"]))
            manager_record.fact_id = str(fact.get("fact_id", ""))
            manager_record.source_dia_ids = {fact["dia_id"]} if fact.get("dia_id") else set()
            pressure = memory.tokens_used / max(self.memory_budget, 1)
            best_similarity = max((record["similarity"] for record in retrieved_candidates), default=0.0)
            high_similarity_or_pressure = (
                best_similarity >= float(self.local_branch.get("min_similarity", 0.62)) or pressure >= 0.8
            )
            matcher_record.metadata["history_key"] = ("matcher", bool(candidate_ids), high_similarity_or_pressure)
            manager_record.metadata["history_key"] = ("manager", bool(selected_ids), high_similarity_or_pressure)
            can_replay = allow_local_replay if high_similarity_or_pressure else allow_ordinary_replay
            if can_replay and not replay_used and retrieved_candidates:
                replay_started = monotonic()
                alternatives, replay_generations = self._replay_write(
                    memory, fact, matcher_record, matcher_prompt, candidate_ids, manager_record,
                    manager_prompt, selected_ids, conversation_evidence, replay_questions,
                    future_chunks, facts[fact_index + 1:], probe, pool=retrieved_candidates,
                )
                records.extend(alternatives)
                replay_used = True
                ordinary_replay_used = not high_similarity_or_pressure
                replay_seconds = monotonic() - replay_started
            pressure_band = min(3, int(pressure * 4))
            manager_context = {
                "fact_text": self._canonical_text(fact["fact_text"]),
                "fact_fields": fact["fact"],
                "source_dia_id": fact["dia_id"],
                "selected_candidates": [
                    self._memory_branch_identity(candidate)
                    for candidate in selected_candidates
                ],
                "budget_pressure_band": pressure_band,
            }
            tokens_before = memory.tokens_used
            evidence_before = memory.evidence_claims(conversation_evidence)
            records.append(manager_record)

            operation_name = str(operation.get("operation", "NOOP")).upper()
            uses_candidate = operation_name in {"UPDATE", "DELETE"} or (
                operation_name == "ADD" and bool(operation.get("evict_memory_id"))
            )
            event = memory.apply(
                operation=operation,
                fact=fact,
                selected_candidate_ids=set(selected_ids),
                chunk_sign=chunk_sign,
                role_action_id=manager_record.action_id,
                matcher_action_id=matcher_record.action_id if uses_candidate else "",
            )
            manager_record.affected_memory_ids = {
                memory_id for memory_id in
                (event.get("affected_memory_id"), event.get("evicted_memory_id"))
                if memory_id
            }
            manager_record.metadata["operation_event"] = event
            if matcher_json_ok and matcher_record.valid:
                self.write_history[matcher_record.metadata["history_key"]][
                    "SELECT" if selected_ids else "EMPTY"] += 1
            if manager_json_ok and manager_record.valid and not event["error"]:
                self.write_history[manager_record.metadata["history_key"]][event["operation"]] += 1
            for version in (event.get("before"), event.get("after")):
                if version:
                    manager_record.source_dia_ids.update(
                        source.get("dia_id")
                        for source in version.get("sources", [])
                        if source.get("dia_id")
                    )
            if event.get("evicted"):
                manager_record.source_dia_ids.update(
                    source.get("dia_id")
                    for source in event["evicted"].get("sources", [])
                    if source.get("dia_id")
                )
            evidence_gained, evidence_lost = compare_evidence_claims(
                evidence_before, memory.evidence_claims(conversation_evidence),
            )
            self._add_reward(
                manager_record, "manager_evidence_delta", self._evidence_delta(evidence_gained, evidence_lost),
            )
            manager_record.metadata["evidence_gained"] = sorted(evidence_gained)
            manager_record.metadata["evidence_lost"] = sorted(evidence_lost)

            if event.get("error"):
                manager_record.metadata["invalid_action"] = True
                self._add_reward(manager_record, "invalid_operation", -float(self.weights["invalid_operation"]))
            overflow = event["budget_overflow"]
            if overflow:
                self._add_reward(manager_record, "memory_budget", -self._budget_overflow_penalty(overflow))
            manager_record.metadata["memory_tokens_after_action"] = memory.tokens_used
            token_delta = memory.tokens_used - tokens_before
            self._add_reward(manager_record, "memory_token_cost", self._token_delta_reward(token_delta))
            manager_record.metadata["memory_token_delta"] = memory.tokens_used - tokens_before
            self._set_branch_signature(
                manager_record,
                manager_context,
                {
                    "operation": str(event.get("operation", operation_name)).upper(),
                    "target": self._memory_branch_identity(event["before"]) if event.get("before") else None,
                    "evicted_source_dia_ids": sorted(
                        source.get("dia_id", "")
                        for source in (event.get("evicted") or {}).get("sources", [])
                        if source.get("dia_id")
                    ),
                    "evidence_gained": sorted(evidence_gained),
                    "evidence_lost": sorted(evidence_lost),
                    "kept_sources": sorted(
                        source["dia_id"]
                        for source in (event.get("after") or {}).get("sources", [])
                    ),
                    "token_delta_direction": "shrink" if token_delta < 0 else "grow" if token_delta > 0 else "same",
                    "error": bool(event.get("error")),
                },
                f"{event.get('operation', operation_name)}; gained {len(evidence_gained)}, lost {len(evidence_lost)} evidence lines; token delta {memory.tokens_used - tokens_before}",
                f"source={fact['dia_id']}; selected={len(selected_candidates)}; budget_band={pressure_band}",
            )
            if progress:
                progress(f"{stage} match and write", fact_index + 1, len(facts))

        if getattr(self, "cycle", None):
            self.cycle.observe(memory, chunk, facts, extractor_record, records)
        if probe:
            self._future_reward(extractor_record, probe, probe.gain(memory, probe_before))

        completed_questions = [
            question
            for question in questions
            if question.get("last_evidence_chunk") == chunk_sign
        ]
        qa_started = monotonic()
        question_results = self._score_questions(
            completed_questions, memory, records,
            float(self.weights["completed_question"]), f"{stage} QA", progress, chunk_sign,
        )
        now = monotonic()
        answer_scores = [row["answer_f1"] for row in question_results if row["answerable"]]
        citation_scores = [row["citation_f1"] for row in question_results]
        return question_results, {
            "facts": len(facts),
            "local_replay_anchors": int(replay_used),
            "ordinary_replay_anchors": int(ordinary_replay_used),
            "local_replay_seconds": replay_seconds,
            "local_replay_generations": replay_generations,
            "questions": len(question_results),
            "extract_seconds": facts_started - start,
            "memory_seconds": qa_started - facts_started,
            "qa_seconds": now - qa_started,
            "answer_f1": fmean(answer_scores) if answer_scores else None,
            "citation_f1": fmean(citation_scores) if citation_scores else None,
        }

    def run_conversation(
        self,
        conversation: dict[str, Any],
        epoch: int = 1,
        progress: ProgressCallback | None = None,
        session_log: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        sample_id = conversation["sample_id"]
        self.write_history = defaultdict(Counter)
        questions_by_chunk = conversation["questions_by_last_chunk"]
        memory = MemoryBank(sample_id, self.top_k, self.encoder, self.token_count, self.memory_budget,
                            self.config.get("recovery"))
        path = self.memory_root / f"epoch-{epoch:04d}" / sample_id / "global"
        save_traces = self.config.get("save_rollout_traces", True)
        records: list[ActionRecord] = []
        conversation_evidence = {
            str(dia_id)
            for question in conversation["questions"]
            for dia_id in question.get("evidence_ids", [])
        }
        session_results: list[dict[str, Any]] = []
        previous_turns: list[dict[str, Any]] = []

        chunks = conversation["chunks"]
        if self.joint:
            self.read_train_ids = training_questions(
                conversation["questions"], epoch, self.joint["read_groups_per_conversation"],
            )
        replay_left = self.replay_limit
        ordinary_replay_left = min(1, max(0, replay_left - 1))
        next_replay_chunk = 1
        terminal_weight = float(self.weights.get("terminal_question", 0.0))
        terminal_limit = self.config.get("terminal_cross_session_questions")
        terminal_questions = []
        if terminal_weight > 0:
            eligible = [
                question for question in conversation["questions"]
                if question.get("has_complete_evidence") or question["category"] == 5
            ]
            if terminal_limit is None:
                terminal_questions = eligible
            elif terminal_limit > 0:
                cross_session = [
                    question for question in eligible
                    if question.get("has_complete_evidence") and len({
                        dia_id.split(":", 1)[0] for dia_id in question["evidence_ids"]
                    }) > 1
                ]
                if cross_session:
                    offset = (epoch - 1) * terminal_limit % len(cross_session)
                    ordered = cross_session[offset:] + cross_session[:offset]
                    terminal_questions = ordered[:terminal_limit]
        deferred_ids = {item["qa_sign"] for item in terminal_questions} if terminal_limit is not None else set()
        if progress:
            progress("Rollout sessions", 0, len(chunks))
        for index, chunk in enumerate(chunks, 1):
            completed_questions = [
                question for question in questions_by_chunk.get(chunk["chunk_sign"], [])
                if question["qa_sign"] not in deferred_ids
            ]
            can_replay = replay_left > 0 and index >= next_replay_chunk
            lookahead = chunks[index:index + self.replay_horizon] if can_replay else []
            future_chunks = tuple(
                {**future, "replay_previous_turns": chunks[index + offset - 1]["turns"][-4:]}
                for offset, future in enumerate(lookahead)
            )
            horizon = lookahead[-1]["chunk_sign"] if lookahead else chunk["chunk_sign"]
            replay_questions = tuple(
                sorted(
                    (question for question in conversation["questions"]
                     if question.get("has_complete_evidence") and question["category"] != 5
                     and question.get("last_evidence_chunk") is not None
                     and question["last_evidence_chunk"] <= horizon),
                    key=lambda question: (
                        question["last_evidence_chunk"] > chunk["chunk_sign"],
                        len(question.get("evidence_sessions", [])) > 1,
                        question["last_evidence_chunk"],
                    ),
                    reverse=True,
                )
            ) if can_replay else ()
            probe = None
            if self.future.get("weight", 0) and (index - 1) % self.future["interval"] == 0:
                probe = make_probe(
                    self.policy, chunk, chunks[index:index + self.future["horizon"]], self.future,
                    idf=self.future_idf, epoch=epoch,
                )
            results, stats = self._process_chunk(
                sample_id,
                chunk,
                completed_questions,
                memory,
                records,
                conversation_evidence,
                previous_turns,
                stage=f"Rollout {index}/{len(chunks)}",
                epoch=epoch,
                progress=progress,
                allow_local_replay=can_replay and replay_left > ordinary_replay_left,
                allow_ordinary_replay=can_replay and ordinary_replay_left > 0 and index >= len(chunks) // 2,
                replay_questions=replay_questions,
                future_chunks=future_chunks, probe=probe,
            )
            if stats["local_replay_anchors"]:
                replay_left -= 1
                ordinary_replay_left -= stats["ordinary_replay_anchors"]
                next_replay_chunk = index + self.replay_interval
            session_results.extend(results)
            previous_turns = chunk["turns"][-4:]
            if save_traces:
                write_memory_json(
                    path / f"session-{index:04d}", "long_term_memory",
                    memory.export_state(include_history=True),
                )
            if progress:
                progress("Rollout sessions", index, len(chunks))
            if session_log:
                session_log(index, stats)

        terminal_results: list[dict[str, Any]] = []
        if terminal_questions:
            terminal_results = self._score_questions(
                terminal_questions, memory, records, terminal_weight, "terminal QA", progress,
                chunks[-1]["chunk_sign"], terminal=True,
            )

        metrics = {
            "sample_id": sample_id,
            "global_questions": terminal_results,
            "terminal_questions": terminal_results,
            "session_questions": session_results + terminal_results,
            "chunks": len(chunks),
            "global_actions": len(records),
            "memory_records_at_end": len(memory.records),
        }
        return {"records": records, "metrics": metrics}

    def _writer_qa_credit(self, record):
        # QA components are already per-question means split by source lineage.
        # Replay siblings never executed the continuation and cannot inherit this credit.
        if (not getattr(self, "joint", None) or record.role not in ("matcher", "manager")
                or record.metadata.get("branch_replay")):
            return 0.0
        components = record.metadata.get("reward_components", {})
        credit = sum(components.get(key, 0.0) for key in QA_REWARD_COMPONENTS)
        return self.joint.get("writer_qa_weight", 0.5) * max(-1.0, min(1.0, credit))

    def update_group(
        self, records: list[ActionRecord], progress: ProgressCallback | None = None,
    ) -> list[float]:
        if progress:
            progress("Group rewards", 0, 1)
        local_records = {
            record.action_id: record for record in records if record.valid and record.completion_ids
        }
        if getattr(self,"config",{}).get("v10"):
            for record in local_records.values():
                meta=record.metadata
                if record.role=="manager" and not meta.get("branch_replay") and not meta.get("cycle_task"):
                    parts=meta.get("reward_components",{})
                    meta["write_credit"]=max(-.3,min(.3,sum(parts.get(key,0.) for key in
                        ("manager_evidence_delta","memory_token_cost","memory_budget","invalid_operation","format_error"))))
        local_scores = {
            action_id: {
                "group": record.group_key,
                "role": record.role,
                "reward": record.reward,
                "context": record.metadata.get("branch_context_signature", record.group_key),
                "outcome": record.metadata.get("branch_outcome_signature", action_id),
                "local_advantage": record.metadata.get("local_branch_advantage", 0.0),
                "writer_qa": self._writer_qa_credit(record),
                "candidate": record.metadata.get("candidate_advantage", 0.0) + record.metadata.get("cycle_credit", 0.0) + record.metadata.get("write_credit",0.),
                "forced": bool(record.metadata.get("requested_operation")),
                "invalid_action": bool(record.metadata.get("invalid_action")),
                "replay": record.metadata.get("branch_replay", False),
            }
            for action_id, record in local_records.items()
        }
        gathered = [local_scores] * self.accelerator.num_processes
        if self.accelerator.num_processes > 1:
            dist.all_gather_object(gathered, local_scores)

        entries = []
        for rank, scores in enumerate(gathered):
            for action_id, score in scores.items():
                entries.append({
                    "group": score["group"],
                    "role": score["role"],
                    "rank": rank,
                    "action_id": action_id,
                    "reward": score["reward"],
                    "context": score["context"],
                    "outcome": score["outcome"],
                    "cross_rank_branch": score["role"] == "extractor",
                    "cross_rank_advantage": score["role"] == "extractor",
                    "replay": score["replay"],
                    "local_advantage": score["local_advantage"],
                    "writer_qa": score.get("writer_qa", 0.0),
                    "candidate": score.get("candidate", 0.0),
                    "forced": score.get("forced", False),
                    "invalid_action": score.get("invalid_action", False),
                })

        branch_weight = float(self.weights.get("rare_branch", 0.1))
        minimum_branch_ranks = int(self.weights.get("branch_min_ranks", 4))
        branch_scale = float(self.weights.get("branch_value_scale", 0.5))
        comparisons = group_relative_advantages(
            [entry for entry in entries if not entry["replay"]],
            minimum_branch_ranks=minimum_branch_ranks,
            branch_weight=branch_weight,
            branch_value_scale=branch_scale,
            advantage_clip=float(self.weights.get("advantage_clip", 2.0)),
            reward_std_floor=float(self.weights.get("reward_std_floor", 0.1)),
        )
        updates_by_action = defaultdict(dict)
        update_roles = {entry["action_id"]: entry["role"] for entry in entries}
        clip = float(self.weights.get("advantage_clip", 2.0))
        local_weight = float(self.local_branch.get("advantage_weight", 0.5))
        for entry in entries:
            action_id, action_rank = entry["action_id"], entry["rank"]
            comparison = comparisons.get((action_id, action_rank), {})
            coefficient = 1.0 if entry["role"] == "qa_reranker" else local_weight
            advantage = float(comparison.get("advantage", 0.0)) + coefficient * entry["local_advantage"]
            advantage += entry["writer_qa"] + entry["candidate"]
            if entry["forced"]:
                advantage = 0.0
            if entry["invalid_action"]:
                if getattr(self,"config",{}).get("v10") and not entry["forced"]:
                    # Cap positive QA credit and guarantee a direct invalid-action penalty.
                    advantage=min(-float(self.weights["invalid_operation"]),advantage)
                else:
                    advantage = min(0.0, advantage)
            advantage = max(-clip, min(clip, advantage))
            record = local_records.get(action_id)
            if record is not None and action_rank == self.accelerator.process_index:
                if comparison.get("comparison_ranks"):
                    record.metadata.update({
                        "branch_comparison_mode": "across_ranks",
                        "branch_comparison_ranks": comparison["comparison_ranks"],
                        "branch_outcome_ranks": comparison["outcome_ranks"],
                        "branch_outcome_count": comparison["outcome_count"],
                        "branch_rarity": comparison["rarity"],
                        "branch_mean_reward": comparison["outcome_mean_reward"],
                        "branch_dominant_mean_reward": comparison["dominant_mean_reward"],
                        "branch_quality_delta": comparison["quality_delta"],
                    })
                adjustment = float(comparison.get("adjustment", 0.0))
                adjustment += float(record.metadata.get("local_branch_adjustment", 0.0))
                if adjustment:
                    self._add_reward(record, "rare_branch", adjustment)
                record.metadata["writer_qa_advantage"] = entry["writer_qa"]
                record.metadata["branch_reward_adjustment"] = adjustment
                record.metadata["group_advantage"] = advantage
            if abs(advantage) > 1e-8:
                updates_by_action[action_id][action_rank] = advantage

        updates = [
            (action_id, update_roles[action_id], advantages)
            for action_id, advantages in sorted(updates_by_action.items())
            if any(abs(value) > 1e-8 for value in advantages.values())
        ]

        if progress:
            progress("Group rewards", 1, 1)
            progress("Update LoRA", 0, len(updates))
        losses: list[float] = []
        rank = self.accelerator.process_index
        floor = (getattr(self, "joint", None) or {}).get("shared_update_floor", 1.0)
        flags = shared_schedule([role for _, role, _ in updates], floor)
        self.shared_stats = defaultdict(Counter)
        for step, (action_id, role, advantages) in enumerate(updates, 1):
            record = local_records.get(action_id)
            advantage = advantages.get(rank, 0.0)
            if record is not None:
                record.metadata["group_advantage"] = advantage
            shared = flags[step - 1]
            kwargs = {} if shared else {"update_shared": False}
            loss = self.policy.update_action(role, record, advantage, **kwargs)
            if getattr(self,"config",{}).get("v10") and record is not None and advantage:
                record.metadata["step_skipped"]=self.accelerator.optimizer_step_was_skipped
            stats = self.shared_stats[role]
            stats["steps"] += 1
            stats["scheduled"] += int(shared)
            stats["updated"] += int(getattr(self.policy, "shared_stepped", False))
            losses.append(loss)
            if record is not None and advantage != 0.0:
                record.metadata["policy_loss"] = loss
            if progress:
                progress("Update LoRA", step, len(updates))
        return losses


def read_training_samples(data_dir: str, split: str = "train") -> list[dict[str, Any]]:
    conversations = load_locomo(data_dir)
    samples = [
        conversation
        for conversation in conversations.values()
        if conversation.get("chunks")
        and conversation["chunks"][0]["turns"][0].get("split") == split
    ]
    return sorted(samples, key=lambda item: item["sample_id"])
