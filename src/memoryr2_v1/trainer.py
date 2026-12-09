from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import fmean, pstdev
from time import monotonic
from typing import Any

import torch.distributed as dist

from .data import load_locomo
from .json_utils import (
    normalize_dia_id,
    parse_answer,
    parse_fact_list,
    parse_memory_operation,
    parse_selected_memory_ids,
    valid_fact_fields,
)
from .memory import MemoryBank, write_memory_json
from .policy import ActionRecord, MultiRolePolicy, ROLE_NAMES
from .prompts import (
    build_answer_prompt,
    build_extractor_prompt,
    build_manager_prompt,
    build_matcher_prompt,
)
from .rewards import evidence_recall, question_reward


ProgressCallback = Callable[[str, int, int], None]


class MemoryRLTrainer:
    """Group-relative training on sequential conversation rollouts."""

    def __init__(self, config: dict[str, Any], accelerator: Any, encoder):
        self.config = config
        self.accelerator = accelerator
        self.policy = MultiRolePolicy(config, accelerator)
        self.top_k = int(config["retrieval_top_k"])
        self.qa_top_k = int(config["qa_retrieval_top_k"])
        self.memory_budget = int(config["memory_token_budget"])
        self.weights = config["reward_weights"]
        self.encoder = encoder
        self.memory_root = Path(config["output_dir"]) / "memory" / f"rank-{accelerator.process_index:02d}"
        self.token_count = lambda text: len(self.policy.tokenizer.encode(text, add_special_tokens=False))

    def _link_action(
        self,
        source_actions: dict[str, dict[str, list[int]]],
        role: str,
        dia_ids: set[str],
        record_index: int,
    ) -> None:
        for dia_id in dia_ids:
            source_actions[role].setdefault(dia_id, []).append(record_index)

    def _assign_question_reward(
        self,
        question: dict[str, Any],
        result: dict[str, Any],
        records: list[ActionRecord],
        source_actions: dict[str, dict[str, list[int]]],
        reward_weight: float = 1.0,
    ) -> None:
        evidence_ids = set(question.get("evidence_ids", []))
        if not evidence_ids:
            return
        credited = set(result["credited_action_ids"])
        for role in ROLE_NAMES:
            linked = {
                index
                for dia_id in evidence_ids
                for index in source_actions[role].get(dia_id, [])
                if records[index].valid
                and records[index].action_id in credited
            }
            if not linked:
                continue
            per_action_reward = reward_weight * float(result["total"]) / len(linked)
            for index in linked:
                records[index].reward += per_action_reward

    def _score_question(
        self, question: dict[str, Any], memory: MemoryBank, memories: list[dict[str, Any]],
        response: str,
    ) -> dict[str, Any]:
        retrieved_ids = [record["memory_id"] for record in memories]
        prediction, citations, reason = parse_answer(response)
        scored = question_reward(
            prediction=prediction,
            reference=question.get("answer", ""),
            cited_memory_ids=citations,
            retrieved_memory_ids=retrieved_ids,
            expected_dia_ids=set(question.get("evidence_ids", [])),
            memories_by_id=memory.records,
            citation_weight=float(self.weights["citation"]),
        )
        if not question.get("answer") or question["category"] == 5:
            scored["total"] = float(self.weights["citation"]) * scored["citation_f1"]
        if question["category"] == 5:
            scored["answer_f1"] = 0.0
            scored["total"] = float(self.weights["citation"]) * scored["citation_f1"]
        valid_citations = set(citations) & set(retrieved_ids)
        expected_ids = set(question.get("evidence_ids", []))
        credited_action_ids = sorted({
            action_id
            for memory_id in valid_citations
            for dia_id, action_ids in memory.records[memory_id].get("source_actions", {}).items()
            if dia_id in expected_ids
            for action_id in action_ids
        })
        memory.mark_citations(list(valid_citations))
        return {
            "qa_sign": question["qa_sign"],
            "answerable": bool(question.get("answer")) and question["category"] != 5,
            "prediction": prediction,
            "reason": reason,
            "citations": citations,
            "retrieved_memory_ids": retrieved_ids,
            "credited_action_ids": credited_action_ids,
            **scored,
        }

    def _score_questions(
        self, questions, memory, records, source_actions, reward_weight, stage, progress,
    ) -> list[dict[str, Any]]:
        if progress and questions:
            progress(stage, 0, len(questions))
        results = []
        batch_size = self.policy.qa_batch_size
        for start in range(0, len(questions), batch_size):
            batch = questions[start:start + batch_size]
            contexts = [memory.answer_context(question["question"], self.qa_top_k) for question in batch]
            prompts = [
                build_answer_prompt(question["question"], context, require_answer=question["category"] != 5)
                for question, context in zip(batch, contexts, strict=True)
            ]
            for question, context, response in zip(batch, contexts, self.policy.answer_batch(prompts), strict=True):
                result = self._score_question(question, memory, context, response)
                self._assign_question_reward(question, result, records, source_actions, reward_weight)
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
    ) -> tuple[list[dict[str, Any]], int, int, set[str]]:
        chunk_dia_ids = set(source_text)
        facts: list[dict[str, Any]] = []
        ungrounded = 0
        malformed = 0
        grounded_ids: set[str] = set()
        for fact_index, raw_fact in enumerate(raw_facts):
            dia_id = normalize_dia_id(raw_fact.get("dia_id"))
            fact_text = str(raw_fact.get("fact_text", "")).strip()
            if dia_id not in chunk_dia_ids or not fact_text:
                ungrounded += 1
                continue
            grounded_ids.add(dia_id)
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
        return facts, ungrounded, malformed, grounded_ids

    def _process_chunk(
        self,
        sample_id: str,
        chunk: dict[str, Any],
        questions: list[dict[str, Any]],
        memory: MemoryBank,
        records: list[ActionRecord],
        source_actions: dict[str, dict[str, list[int]]],
        previous_turns: list[dict[str, Any]],
        stage: str,
        progress: ProgressCallback | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        start = monotonic()
        chunk_sign = chunk["chunk_sign"]
        action_prefix = f"{sample_id}:global:{chunk_sign}"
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
                metadata={**(metadata or {}), "chunk_sign": chunk_sign},
            )

        if progress:
            progress(f"{stage} extract facts", 0, 1)
        extractor_record = action(
            "extractor", -1, build_extractor_prompt(sample_id, chunk, previous_turns),
        )
        extractor_index = len(records)
        records.append(extractor_record)
        self._link_action(source_actions, "extractor", current_dia_ids, extractor_index)

        raw_facts, valid_json = parse_fact_list(extractor_record.metadata["completion_text"])
        facts, ungrounded_count, malformed, grounded_ids = self._build_facts(
            raw_facts, chunk, source_text, sample_id, self.accelerator.process_index
        )
        facts = facts[:int(self.config["max_facts_per_chunk"])]
        extracted_ids = grounded_ids
        extractor_record.source_dia_ids = extracted_ids
        for fact in facts:
            fact["extractor_action_id"] = extractor_record.action_id
        if expected_evidence:
            recall = evidence_recall(expected_evidence, extracted_ids)
            extractor_record.reward += float(self.weights["extractor_evidence"]) * (2.0 * recall - 1.0)
            extractor_record.metadata["evidence_recall"] = recall
        if not valid_json or malformed:
            extractor_record.reward -= float(self.weights["format_error"])
        if facts:
            similarities = [
                max(0.0, self.encoder.cosine(fact["fact_text"], fact["source_text"]))
                for fact in facts
            ]
            mean_similarity = sum(similarities) / len(similarities)
            extractor_record.metadata["source_similarity"] = mean_similarity
            extractor_record.reward += float(self.weights["grounding"]) * (2.0 * mean_similarity - 1.0)
        if ungrounded_count:
            extractor_record.reward -= float(self.weights["ungrounded_fact"]) * ungrounded_count

        facts_started = monotonic()
        if progress:
            progress(f"{stage} extract facts", 1, 1)
            progress(f"{stage} match and write", 0, len(facts))
        for fact_index, fact in enumerate(facts):
            retrieved_candidates = [record for record, _ in memory.search(fact.get("fact_text", ""), self.top_k)]
            candidate_ids = {record["memory_id"] for record in retrieved_candidates}
            matcher_record = action(
                "matcher", fact_index, build_matcher_prompt(fact, retrieved_candidates, self.top_k),
                metadata={"candidate_pool_ids": sorted(candidate_ids), "fact_slot": fact_index},
            )
            selected_raw, matcher_json_ok = parse_selected_memory_ids(
                matcher_record.metadata["completion_text"]
            )
            selected_ids = list(dict.fromkeys(selected_raw))[: self.top_k]
            invalid_ids = set(selected_ids) - candidate_ids
            selected_ids = [memory_id for memory_id in selected_ids if memory_id in candidate_ids]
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
            if not matcher_json_ok or invalid_ids:
                matcher_record.reward -= float(self.weights["format_error"])
            matcher_index = len(records)
            records.append(matcher_record)
            self._link_action(source_actions, "matcher", matcher_record.source_dia_ids, matcher_index)

            selected_candidates = [
                memory.records[memory_id]
                for memory_id in selected_ids
                if memory_id in memory.records
            ]
            manager_record = action(
                "manager", fact_index,
                build_manager_prompt(fact, selected_candidates, self.memory_budget, memory.tokens_used),
                metadata={"fact_slot": fact_index},
            )
            operation, manager_json_ok = parse_memory_operation(
                manager_record.metadata["completion_text"]
            )
            if not manager_json_ok:
                manager_record.reward -= float(self.weights["format_error"])
            manager_record.fact_id = str(fact.get("fact_id", ""))
            manager_record.source_dia_ids = {fact["dia_id"]} if fact.get("dia_id") else set()
            manager_index = len(records)
            records.append(manager_record)

            event = memory.apply(
                operation=operation,
                fact=fact,
                selected_candidate_ids=set(selected_ids),
                chunk_sign=chunk_sign,
                role_action_id=manager_record.action_id,
                matcher_action_id=matcher_record.action_id,
            )
            manager_record.affected_memory_ids = {
                memory_id for memory_id in
                (event.get("affected_memory_id"), event.get("evicted_memory_id"))
                if memory_id
            }
            manager_record.metadata["operation_event"] = event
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
            self._link_action(
                source_actions,
                "manager",
                manager_record.source_dia_ids,
                manager_index,
            )
            if event.get("error"):
                manager_record.reward -= float(self.weights["invalid_operation"])
            overflow = event["budget_overflow"]
            if overflow:
                manager_record.reward -= (
                    float(self.weights["memory_budget"])
                    * overflow
                    / max(self.memory_budget, 1)
                )
            manager_record.metadata["memory_tokens_after_action"] = memory.tokens_used
            selected_target = str(operation.get("memory_id") or "")
            operation_name = str(operation.get("operation", "NOOP")).upper()
            if (
                operation_name in {"UPDATE", "DELETE"}
                and selected_target in selected_ids
                and not event.get("error")
            ):
                matcher_record.reward += float(self.weights["matcher_link"])
            if event.get("evicted_memory_id") in selected_ids:
                matcher_record.reward += float(self.weights["matcher_link"])
            if operation_name in {"ADD", "NOOP"} and not selected_ids:
                matcher_record.reward += float(self.weights["matcher_empty"])
            if progress:
                progress(f"{stage} match and write", fact_index + 1, len(facts))

        memory_source_ids = {
            source.get("dia_id")
            for record in memory.records.values()
            for source in record.get("sources", [])
        }
        for dia_id in expected_evidence:
            evidence_manager_indices = [
                index
                for index in source_actions["manager"].get(dia_id, [])
                if dia_id in records[index].source_dia_ids
            ]
            if evidence_manager_indices:
                reward_value = float(self.weights["manager_evidence"])
                if dia_id not in memory_source_ids:
                    reward_value = -reward_value
                share = reward_value / len(evidence_manager_indices)
                for index in evidence_manager_indices:
                    records[index].reward += share

        completed_questions = [
            question
            for question in questions
            if question.get("last_evidence_chunk") == chunk_sign
        ]
        qa_started = monotonic()
        question_results = self._score_questions(
            completed_questions, memory, records, source_actions,
            float(self.weights["completed_question"]), f"{stage} QA", progress,
        )
        now = monotonic()
        answer_scores = [row["answer_f1"] for row in question_results if row["answerable"]]
        citation_scores = [row["citation_f1"] for row in question_results]
        return question_results, {
            "facts": len(facts),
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
        questions_by_chunk = conversation["questions_by_last_chunk"]
        memory = MemoryBank(sample_id, self.top_k, self.encoder, self.token_count, self.memory_budget)
        path = self.memory_root / f"epoch-{epoch:04d}" / sample_id / "global"
        save_traces = self.config.get("save_rollout_traces", True)
        records: list[ActionRecord] = []
        source_actions: dict[str, dict[str, list[int]]] = defaultdict(dict)
        session_results: list[dict[str, Any]] = []
        previous_turns: list[dict[str, Any]] = []

        chunks = conversation["chunks"]
        if progress:
            progress("Rollout sessions", 0, len(chunks))
        for index, chunk in enumerate(chunks, 1):
            results, stats = self._process_chunk(
                sample_id,
                chunk,
                questions_by_chunk.get(chunk["chunk_sign"], []),
                memory,
                records,
                source_actions,
                previous_turns,
                stage=f"Rollout {index}/{len(chunks)}",
                progress=progress,
            )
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
        terminal_weight = float(self.weights.get("terminal_question", 0.0))
        if terminal_weight > 0:
            terminal_questions = [
                question for question in conversation["questions"]
                if question.get("has_complete_evidence") or question["category"] == 5
            ]
            terminal_results = self._score_questions(
                terminal_questions, memory, records, source_actions, terminal_weight, "terminal QA", progress,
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

    def update_group(
        self, records: list[ActionRecord], progress: ProgressCallback | None = None,
    ) -> list[float]:
        if progress:
            progress("Group rewards", 0, 1)
        local_records = {
            record.action_id: record for record in records if record.valid and record.completion_ids
        }
        local_scores = {
            action_id: (record.group_key, record.role, record.reward)
            for action_id, record in local_records.items()
        }
        gathered = [local_scores] * self.accelerator.num_processes
        if self.accelerator.num_processes > 1:
            dist.all_gather_object(gathered, local_scores)

        groups = defaultdict(list)
        for rank, scores in enumerate(gathered):
            for action_id, (group, role, reward) in scores.items():
                groups[group, role].append((rank, action_id, reward))

        updates = []
        for (_, role), actions in sorted(groups.items()):
            if len({rank for rank, _, _ in actions}) < 2:
                continue
            rewards = [reward for _, _, reward in actions]
            mean, std = fmean(rewards), pstdev(rewards)
            if std <= 1e-6:
                continue
            by_action = defaultdict(dict)
            for rank, action_id, reward in actions:
                by_action[action_id][rank] = (reward - mean) / (std + 1e-6)
            for action_id, advantages in sorted(by_action.items()):
                if any(advantages.values()):
                    updates.append((action_id, role, advantages))

        if progress:
            progress("Group rewards", 1, 1)
            progress("Update LoRA", 0, len(updates))
        losses: list[float] = []
        rank = self.accelerator.process_index
        for step, (action_id, role, advantages) in enumerate(updates, 1):
            record = local_records.get(action_id)
            advantage = advantages.get(rank, 0.0)
            if record is not None:
                record.metadata["group_advantage"] = advantage
            loss = self.policy.update_action(role, record, advantage)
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
