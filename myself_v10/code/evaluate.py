from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import sys
from time import monotonic
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from memoryr2_v1.data import get_split_samples, load_locomo
from memoryr2_v1.encoder import TextEncoder
from memoryr2_v1.json_utils import (
    DEFAULT_QA_ANSWER_FORMAT,
    QA_ANSWER_FORMATS,
    normalize_dia_id,
    parse_qa_response,
    parse_fact_list,
    parse_memory_operation,
    parse_selected_memory_ids,
    valid_fact_fields,
)
from memoryr2_v1.memory import MemoryBank, read_memory_json, write_memory_json
from memoryr2_v1.retention import MODES, RetentionStudy, audit_sources, coverage, oracle_view, source_ids, stored_details
from memoryr2_v1.policy import generate_answers
from memoryr2_v1.shared_lora import JointQwen
from memoryr2_v1.prompts import (
    build_answer_prompt,
    encode_chat_prompt,
    pack_answer_context,
    build_extractor_prompt,
    build_manager_prompt,
    build_matcher_prompt,
    trim_prompt_ids,
)
from memoryr2_v1.rewards import evidence_recall, question_reward
from memoryr2_v1.fidelity import extractor_probe_cases, fact_fidelity, score_probe
from memoryr2_v1.qa_reranker import (
    CANDIDATE_LIMIT, QA_CANDIDATE_METHODS, RESPONSE_TOKENS, apply_reranker, evidence_ids, qa_reranker_candidates,
)


def write_extractor_log(path: Path, tokenizer, sample_id, chunk, prompt_ids, output_ids, output, **details):
    row = {
        "sample_id": sample_id,
        "session_id": chunk["session_id"],
        "chunk_sign": chunk["chunk_sign"],
        "dialogue": [
            {key: turn.get(key, "") for key in ("dia_id", "speaker", "text")}
            for turn in chunk["turns"]
        ],
        "model_input": tokenizer.decode(prompt_ids, skip_special_tokens=False),
        "prompt_token_count": len(prompt_ids),
        "raw_output": output,
        "output_token_ids": output_ids,
        "output_tokens": tokenizer.convert_ids_to_tokens(output_ids),
        "expected_evidence_ids": sorted(set(chunk.get("session_evidences", []))),
        **details,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class Evaluator:
    def __init__(
        self, config: dict[str, Any], adapter_dir: Path | None, encoder, mode,
        extractor_sft: Path | None, *, policy=None, extractor_log: Path | None = None,
        qa_reranker: Path | None = None,
    ):
        self.config = config
        self.encoder = encoder
        self.mode = mode
        self.policy = policy
        self.extractor_log = extractor_log
        joint_path = adapter_dir / "joint" if mode == "joint" and adapter_dir else None
        joint = getattr(policy, "joint", False) or bool(joint_path and joint_path.is_dir())
        if joint and qa_reranker is not None:
            raise ValueError("A joint checkpoint already contains its read adapter")
        if mode == "joint" and config.get("joint_memory") and not joint:
            raise ValueError("Expected a four-role checkpoint with a joint/ subdirectory")
        self.qa_reranker = True if joint else qa_reranker
        self.memory_token_budget = int(config["memory_token_budget"])
        self.qa_top_k = int(config["qa_retrieval_top_k"])
        self.qa_batch_size = int(config.get("qa_batch_size", 2))
        self.qa_answer_format = config.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT)
        self.max_prompt_tokens = int(config["max_prompt_tokens"])
        self.qa_retrieval = config.get("qa_retrieval_method", "vector")
        self.qa_candidate_method = config.get("qa_reranker_candidate_method", "hybrid")
        if min(self.memory_token_budget, self.qa_top_k, self.qa_batch_size) < 1:
            raise ValueError("The memory token budget, QA top-k and QA batch size must be positive.")
        self.max_response_tokens = int(config["max_response_tokens"])
        if self.qa_reranker is not None and self.qa_top_k > CANDIDATE_LIMIT:
            raise ValueError("QA Top-K exceeds the reranker candidate limit")
        if policy is not None and qa_reranker is not None:
            raise ValueError("An external QA reranker needs a standalone evaluator")
        if policy is not None:
            self.tokenizer = policy.tokenizer
            return
        if not torch.cuda.is_available():
            raise RuntimeError("Evaluation requires a CUDA GPU for the configured FP16 model.")
        self.device = torch.device("cuda:0")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model_name_or_path"],
            local_files_only=bool(config.get("local_files_only", False)),
            use_fast=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            config["model_name_or_path"],
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=bool(config.get("local_files_only", False)),
        )
        if not joint:
            from peft import PeftModel
        if joint:
            self.model = JointQwen.load_joint(base, joint_path).requires_grad_(False)
        elif mode == "joint":
            self.model = PeftModel.from_pretrained(
                base, adapter_dir / "extractor", adapter_name="extractor", is_trainable=False,
            )
            self.model.load_adapter(adapter_dir / "matcher", adapter_name="matcher", is_trainable=False)
            self.model.load_adapter(adapter_dir / "manager", adapter_name="manager", is_trainable=False)
        else:
            self.model = PeftModel.from_pretrained(
                base, extractor_sft, adapter_name="extractor", is_trainable=False,
            )
        if qa_reranker is not None:
            self.model.load_adapter(qa_reranker, adapter_name="qa_reranker", is_trainable=False)
        self.model.to(self.device)
        self.model.eval()

    def _encode_prompt(self, prompt: str) -> list[int]:
        token_ids = encode_chat_prompt(self.tokenizer, prompt)
        return trim_prompt_ids(token_ids, self.max_prompt_tokens)

    def _generate(self, prompt: str, role: str | None = None) -> str:
        if self.policy is not None and role is None:
            return self.policy.answer(prompt)
        _, _, output = self._generate_tokens(prompt, role)
        return output

    def _generate_tokens(self, prompt: str, role: str | None) -> tuple[list[int], list[int], str]:
        if self.policy is not None:
            record = self.policy.sample(role, prompt, "", "", stochastic=False)
            return record.prompt_ids, record.completion_ids, record.metadata["completion_text"]
        prompt_ids = self._encode_prompt(prompt)
        return self._generate_input_ids(prompt_ids, role, self.max_response_tokens)

    def _generate_input_ids(self, prompt_ids, role, max_new_tokens):
        if self.policy is not None:
            record = self.policy.sample(role, prompt_ids, "", "", stochastic=False)
            return record.prompt_ids, record.completion_ids, record.metadata["completion_text"]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        context = self.model.disable_adapter() if role is None else nullcontext()
        if role is not None:
            self.model.set_adapter(role)
        with context, torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )[0]
        completion_ids = output_ids[len(prompt_ids) :].tolist()
        return prompt_ids, completion_ids, self.tokenizer.decode(completion_ids, skip_special_tokens=True)

    def extract_session(self, sample_id, chunk, previous_turns):
        prompt = build_extractor_prompt(sample_id, chunk, previous_turns)
        prompt_ids, output_ids, extractor_text = self._generate_tokens(prompt, "extractor")
        raw_facts, valid_json = parse_fact_list(extractor_text)
        source_text = {
            normalize_dia_id(str(turn.get("dia_id", ""))): str(turn.get("text", ""))
            for turn in chunk["turns"]
        }
        facts = []
        for fact_index, raw_fact in enumerate(raw_facts):
            dia_id = normalize_dia_id(raw_fact.get("dia_id"))
            fact_text = str(raw_fact.get("fact_text", "")).strip()
            if not dia_id or dia_id not in source_text or not fact_text or not valid_fact_fields(raw_fact.get("fact")):
                continue
            facts.append({
                **raw_fact,
                "fact_id": f"eval:{sample_id}:{chunk['chunk_sign']}:{fact_index}",
                "sample_id": sample_id,
                "dia_id": dia_id,
                "fact_text": fact_text,
                "source_text": source_text[dia_id],
                "session_time": chunk.get("session_time", ""),
                "session_id": chunk["session_id"],
            })

        facts = facts[:int(self.config["max_facts_per_chunk"])]
        expected = set(chunk.get("session_evidences", []))
        fidelity = fact_fidelity(facts, chunk["turns"], expected)
        found = {fact["dia_id"] for fact in facts}
        recall = evidence_recall(expected, found) if expected else None
        schema_rate = len(facts) / len(raw_facts) if raw_facts else float(valid_json)
        if self.extractor_log is not None:
            write_extractor_log(
                self.extractor_log, self.tokenizer, sample_id, chunk, prompt_ids, output_ids, extractor_text,
                phase="evaluation", parsed_facts=raw_facts, accepted_facts=facts,
                valid_json=valid_json, missed_evidence_ids=sorted(expected - found),
                evidence_recall=recall, fidelity=fidelity,
            )
        return facts, schema_rate, recall, fidelity

    def _run_conversation(
        self, conversation: dict[str, Any], progress=None, *, diagnostics=None, snapshot=None, snapshot_dir=None,
        diagnostic_variants=None, compare_answer_formats=False, retention=None, capture_writes=None, cycle=None,
    ) -> list[dict[str, Any]]:
        sample_id = conversation["sample_id"]
        start = monotonic()
        count_tokens = lambda text: len(self.tokenizer.encode(text, add_special_tokens=False))
        budget = self.memory_token_budget
        memory = (
            MemoryBank(sample_id, int(self.config["retrieval_top_k"]), self.encoder, count_tokens, budget, self.config.get("recovery"))
            if snapshot is None else MemoryBank.from_state(snapshot, self.encoder, count_tokens, budget)
        )
        if memory.sample_id != sample_id:
            raise ValueError(f"Memory snapshot belongs to {memory.sample_id}, expected {sample_id}.")
        if retention is not None:
            if snapshot is not None or diagnostics is None or snapshot_dir is None or memory.recovery:
                raise ValueError("Retention needs fresh diagnostic writes with baseline text accounting")
            if "core" not in retention.modes:
                raise ValueError("Retention evaluation requires the core control")
            extracted_ids, audit, trace = set(), [], []
        questions_by_chunk = conversation["questions_by_last_chunk"]
        completed: list[dict[str, Any]] = []
        schema_rates = []
        evidence_recalls = []
        detail_hits = detail_total = contradictions = accepted_facts = 0

        chunks = conversation["chunks"]
        previous_turns: list[dict[str, Any]] = []
        if progress:
            progress("Validation sessions", 0, len(chunks))
        for index, chunk in enumerate(chunks if snapshot is None else [], 1):
            facts, schema_rate, recall, fidelity = self.extract_session(sample_id, chunk, previous_turns)
            detail_hits += fidelity["detail_hits"]
            detail_total += fidelity["detail_total"]
            contradictions += fidelity["contradictions"]
            accepted_facts += len(facts)
            previous_turns = chunk["turns"][-4:]
            schema_rates.append(schema_rate)
            if recall is not None:
                evidence_recalls.append(recall)

            for fact in facts:
                if self.mode == "append":
                    memory.apply({"operation": "ADD"}, fact, set(), chunk["chunk_sign"], "eval:append")
                    continue
                pool = [record for record, _ in memory.search(fact["fact_text"], int(self.config["retrieval_top_k"]))]
                if cycle:
                    fact = cycle.annotate(fact)
                matcher_text = self._generate(
                    build_matcher_prompt(fact, pool, int(self.config["retrieval_top_k"])),
                    "matcher" if self.mode == "joint" else None,
                )
                selected, _ = parse_selected_memory_ids(matcher_text)
                allowed = {record["memory_id"] for record in pool}
                selected_ids = list(dict.fromkeys(item for item in selected if item in allowed))
                candidates = [memory.records[memory_id] for memory_id in selected_ids]
                manager_text = self._generate(
                    build_manager_prompt(fact, candidates, budget, memory.tokens_used),
                    "manager" if self.mode == "joint" else None,
                )
                operation, _ = parse_memory_operation(manager_text)
                memory.apply(
                    operation=operation,
                    fact=fact,
                    selected_candidate_ids=set(selected_ids),
                    chunk_sign=chunk["chunk_sign"],
                    role_action_id=f"eval:{sample_id}:{chunk['chunk_sign']}:{fact['fact_id']}",
                )

            if cycle:
                cycle.observe(memory, chunk, facts, None, [])
            if capture_writes is not None:
                capture_writes(index, memory, facts)
            if retention is not None:
                retention.observe(memory, chunk["turns"], chunk["session_id"], chunk.get("session_time", ""))
                extracted_ids.update(f["dia_id"] for f in facts)
                audit.extend(audit_sources(chunk["turns"], facts))
                trace.append(dict(session_id=chunk["session_id"], core_tokens=memory.tokens_used,
                                  core_ids=sorted(source_ids(memory.records.values())),
                                  quotes={name: [q.dia_id for q in pool] for name, pool in retention.pools.items()}))
            if diagnostics is None and capture_writes is None:
                completed.extend(self._answer_questions(
                    questions_by_chunk.get(chunk["chunk_sign"], []), memory, "at_evidence_complete",
                ))
            if progress:
                progress("Validation sessions", index, len(chunks))

        if capture_writes is not None:
            return []
        if snapshot_dir is not None:
            write_memory_json(snapshot_dir, f"{sample_id}-final-memory", memory.export_state())

        terminal_questions = [
            question
            for question in conversation["questions"]
            if question.get("has_complete_evidence") or question["category"] == 5
            or str(question.get("answer") or "").strip()
        ]
        if retention is not None:
            report = dict(seed=retention.seed, fraction=retention.fraction, budget=budget,
                          accounting="fact_text_with_speaker_for_quotes", sessions=trace, source_flags=audit,
                          extracted=coverage(terminal_questions, extracted_ids), modes={})
            core_ids = source_ids(memory.records.values())
            reader = "reranked" if self.qa_reranker is not None else self.qa_retrieval
            report["reader"] = reader
            for mode in retention.modes:
                if mode == "oracle":
                    gold = {s for q in terminal_questions if q["category"] != 5 and q.get("answer")
                            for s in q.get("evidence_ids", [])}
                    view = oracle_view(memory, chunks, gold, retention.capacity(memory))
                else:
                    view = retention.view(memory, mode)
                stored = source_ids(view.records.values())
                quote_tokens = view.tokens_used - (0 if mode == "raw" else memory.tokens_used)
                details = stored_details(chunks, terminal_questions, view)
                report["modes"][mode] = dict(**coverage(terminal_questions, stored), **details, tokens=view.tokens_used,
                                             quote_tokens=quote_tokens, uses_labels=mode == "oracle")
                state = view.export_state()
                state.update(retention_mode=mode, uses_labels=mode == "oracle", quote_tokens=quote_tokens)
                write_memory_json(snapshot_dir, f"{sample_id}-{mode}-memory", state)
                qa_start = monotonic()
                rows = self._answer_questions(terminal_questions, view, mode, progress=progress, variant=reader)
                qa_seconds = monotonic() - qa_start
                for row in rows:
                    evidence = set(row["expected_evidence"])
                    row.update(retention_mode=mode, uses_labels=mode == "oracle", quote_tokens=quote_tokens,
                               stored_detail_recall=details["detail_recall"],
                               extracted_ids=sorted(evidence & extracted_ids), core_ids=sorted(evidence & core_ids),
                               stored_ids=sorted(evidence & stored), final_memory_tokens=view.tokens_used,
                               memory_token_budget=budget, qa_top_k=self.qa_top_k, dialogue_seconds=qa_seconds,
                               fact_schema_rate=mean_present(schema_rates),
                               extractor_evidence_recall=mean_present(evidence_recalls),
                               extractor_detail_recall=detail_hits / detail_total if detail_total else None,
                               extractor_obvious_contradiction_rate=contradictions / max(accepted_facts, 1))
                diagnostics.setdefault(mode, []).extend(rows)
                if mode == "core":
                    results = rows
            write_memory_json(snapshot_dir, f"{sample_id}-retention", report)
            base = {row["qa_sign"]: row for row in results}
            for mode in retention.modes:
                for row in diagnostics[mode]:
                    if row["sample_id"] != sample_id:
                        continue
                    ref = base[row["qa_sign"]]
                    row["answer_f1_delta_vs_core"] = (
                        row["answer_f1"] - ref["answer_f1"]
                        if row["category"] != 5 and str(row.get("reference") or "").strip() else None
                    )
                    expected = set(row["expected_evidence"])
                    old = set(ref["context_evidence_ids"]) & expected
                    new = set(row["context_evidence_ids"]) & expected
                    row["gained_context_ids"] = sorted(new - old)
                    row["lost_context_ids"] = sorted(old - new)
            return results
        terminal = self._answer_questions(
            terminal_questions, memory, "terminal_memory", progress=progress,
        ) if diagnostics is None else []
        terminal_by_id = {item["qa_sign"]: item for item in terminal}
        for result in completed:
            result["terminal_memory"] = terminal_by_id.get(result["qa_sign"])
        completed_ids = {item["qa_sign"] for item in completed}
        results = completed + [item for item in terminal if item["qa_sign"] not in completed_ids]
        diagnostic_rows = []
        variant_seconds = {}
        if diagnostics is not None:
            turns = {
                normalize_dia_id(turn["dia_id"]): {
                    **turn, "session_id": chunk["session_id"], "session_time": chunk.get("session_time", ""),
                }
                for chunk in chunks for turn in chunk["turns"]
            }
            variants = diagnostic_variants if diagnostic_variants is not None else (
                ("hybrid", "reranked") if self.qa_reranker is not None else
                ("vector", "hybrid", "retrieved_sources", "oracle_facts", "oracle_sources")
            )
            preferred = "reranked" if self.qa_reranker is not None else self.qa_retrieval
            if compare_answer_formats and self.qa_reranker is None:
                variants = (preferred,)
            for variant in variants:
                variant_start = monotonic()
                legacy_rows = [] if compare_answer_formats and variant == preferred else None
                rows = self._answer_questions(
                    terminal_questions, memory, variant, progress=progress, variant=variant, turns=turns,
                    legacy_rows=legacy_rows, format_seconds=variant_seconds if compare_answer_formats else None,
                )
                diagnostics.setdefault(variant, []).extend(rows)
                diagnostic_rows.extend(rows)
                if legacy_rows is not None:
                    diagnostics.setdefault(f"{variant}_legacy", []).extend(legacy_rows)
                    diagnostic_rows.extend(legacy_rows)
                if self.qa_reranker is not None and not compare_answer_formats:
                    variant_seconds[variant] = monotonic() - variant_start
                if variant == preferred:
                    results = rows
        elapsed = monotonic() - start
        for item in (diagnostic_rows if diagnostics is not None else results):
            item["final_memory_tokens"] = memory.tokens_used
            item["residual_tokens"] = memory.residual_tokens
            item["residual_count"] = sum(len(r.get("residuals", [])) for r in memory.records.values())
            item["memory_token_budget"] = budget
            item["qa_top_k"] = self.qa_top_k
            item["dialogue_seconds"] = variant_seconds.get(item["stage"], elapsed)
            item["extractor_detail_recall"] = detail_hits / detail_total if detail_total else None
            item["extractor_obvious_contradiction_rate"] = contradictions / max(accepted_facts, 1)
            item["fact_schema_rate"] = mean_present(schema_rates)
            item["extractor_evidence_recall"] = mean_present(evidence_recalls)
            if snapshot is not None:
                item["extractor_obvious_contradiction_rate"] = None
        return results

    def _answer_questions(
        self, questions, memory, stage, progress=None, *, variant=None, turns=None, legacy_rows=None,
        format_seconds=None, residual_read=False, read_assist=None, read_cache=None,
    ):
        if progress:
            progress(variant or "Validation terminal QA", 0, len(questions))
        results = []
        answer_format = DEFAULT_QA_ANSWER_FORMAT if legacy_rows is not None else self.qa_answer_format
        stored_evidence = {
            source["dia_id"]
            for record in memory.records.values()
            for source in record["sources"]
        }
        for start in range(0, len(questions), self.qa_batch_size):
            batch = questions[start:start + self.qa_batch_size]
            replay = read_cache is not None and read_assist is not None
            if replay:
                candidates, reranking = [], []
                for question in batch:
                    order, meta = read_cache.ranking[question["question"]]
                    candidates.append([memory.records[k] for k in order])
                    reranking.append(dict(meta, reranker_seconds=0., ranking_reused=True))
            else:
                candidates = [self._qa_candidates(question, memory, variant, turns) for question in batch]
                reranking = [{} for _ in batch]
            if not replay and self.qa_reranker is not None and variant in (None, "reranked"):
                for index, (question, ranked) in enumerate(zip(batch, candidates, strict=True)):
                    candidates[index], reranking[index] = apply_reranker(
                        self.tokenizer, question["question"], ranked, self.max_prompt_tokens, self.qa_top_k,
                        lambda ids: self._generate_input_ids(
                            ids, "qa_reranker", min(RESPONSE_TOKENS, self.max_response_tokens),
                        )[2],
                        limit=CANDIDATE_LIMIT + (6 if self.config.get("retention_training", {}).get("competition") else 0),
                    )
                    visible = set(reranking[index]["reranker_candidate_ids"])
                    reranking[index]["reranker_candidate_evidence_ids"] = sorted(evidence_ids(
                        record for record in ranked if record["memory_id"] in visible
                    ))
                    reranking[index]["qa_reranker_candidate_method"] = self.qa_candidate_method
                    if residual_read:
                        from memoryr2_v1.v5_retrieve import follow_up
                        candidates[index] = follow_up(
                            question["question"], memory, candidates[index], reranking[index],
                            self.tokenizer, self.max_prompt_tokens, self.qa_top_k,
                            lambda ids: self._generate_input_ids(
                                ids, "qa_reranker", min(RESPONSE_TOKENS, self.max_response_tokens),
                            )[2],
                        )
            if read_cache is not None and not replay:
                for q, pool, meta in zip(batch,candidates,reranking,strict=True):
                    read_cache.ranking[q["question"]] = ([r["memory_id"] for r in pool],dict(meta))
            skipped = [[] for _ in batch]
            packed = [
                pack_answer_context(
                    self.tokenizer, question["question"], context, self.max_prompt_tokens,
                    top_k=self.qa_top_k, skipped_ids=skipped_ids,
                    answer_format="legacy" if legacy_rows is not None else answer_format,
                )
                for question, context, skipped_ids in zip(batch, candidates, skipped, strict=True)
            ]
            if read_assist is not None:
                if residual_read or legacy_rows is not None:
                    raise ValueError("Read assistance requires the ordinary packed context")
                for i, q in enumerate(batch):
                    packed[i], reranking[i]["read_assist"] = read_assist(
                        self, q["question"], packed[i], answer_format)
            output_batches = [(results, stage, answer_format, packed)]
            if legacy_rows is not None:
                compact = [
                    (encode_chat_prompt(self.tokenizer, build_answer_prompt(question["question"], context)), context)
                    for question, (_, context) in zip(batch, packed, strict=True)
                ]
                if any(len(ids) > self.max_prompt_tokens for ids, _ in compact):
                    raise ValueError("The fixed legacy contexts exceed the compact QA input budget.")
                output_batches = [
                    (results, stage, answer_format, compact),
                    (legacy_rows, f"{stage}_legacy", "legacy", packed),
                ]
            for rows, qa_stage, format_name, inputs in output_batches:
                started = monotonic()
                if read_cache is None:
                    answers = self._generate_qa([ids for ids, _ in inputs])
                else:
                    answers = read_cache.answer_batch(self,inputs,reranking,replay)
                for question, pool, (ids, context), response, skipped_ids, rerank in zip(
                    batch, candidates, inputs, answers, skipped, reranking, strict=True,
                ):
                    result = self._score_answer(
                        question, memory, qa_stage, context, response, stored_evidence, format_name,
                    )
                    result["candidate_memory_ids"] = [record["memory_id"] for record in pool]
                    result["budget_skipped_memory_ids"] = skipped_ids
                    result["qa_prompt_tokens"] = len(ids)
                    result.update(rerank)
                    rows.append(result)
                if format_seconds is not None:
                    format_seconds[qa_stage] = format_seconds.get(qa_stage, 0.0) + monotonic() - started
            if progress:
                progress(variant or "Validation terminal QA", len(results), len(questions))
        return results

    def _generate_qa(self, prompt_ids):
        if self.policy is not None:
            return self.policy.answer_ids_batch(prompt_ids)
        return generate_answers(
            self.model, self.tokenizer, prompt_ids,
            self.device, self.qa_batch_size, int(self.config["max_answer_tokens"]),
        )

    def _qa_candidates(self, question, memory, variant, turns):
        if self.qa_reranker is not None and variant in (None, "reranked"):
            return qa_reranker_candidates(memory, question["question"], self.qa_top_k, self.qa_candidate_method)
        if variant == "oracle_facts":
            return memory.evidence_candidates(set(question["evidence_ids"]))
        if variant == "oracle_sources":
            source_ids = question["evidence_ids"]
        else:
            method = variant if variant in {"vector", "hybrid"} else self.qa_retrieval
            ranked = memory.answer_context(question["question"], None, method=method)
            if variant != "retrieved_sources":
                return qa_reranker_candidates(memory, question["question"], self.qa_top_k,
                                              self.qa_candidate_method) if variant == "reranked" else ranked
            _, visible = pack_answer_context(
                self.tokenizer, question["question"], ranked, self.max_prompt_tokens,
                top_k=self.qa_top_k, answer_format=self.qa_answer_format,
            )
            source_ids = [source["dia_id"] for record in visible for source in record["sources"]]
        return [
            {
                "memory_id": f"{memory.sample_id}-source-{dia_id}",
                "fact_text": f"{turns[dia_id]['speaker']}: {turns[dia_id]['text']}",
                "sources": [{key: turns[dia_id][key] for key in ("dia_id", "session_id", "session_time")}],
            }
            for dia_id in dict.fromkeys(source_ids) if dia_id in turns
        ]

    def _score_answer(self, question, memory, stage, retrieved, response, stored_evidence, answer_format):
        retrieved_ids = [item["memory_id"] for item in retrieved]
        parsed = parse_qa_response(response, answer_format)
        citations = parsed.citations
        expected_evidence = set(question.get("evidence_ids", []))
        result = question_reward(
            parsed.answer,
            question.get("answer", ""),
            citations,
            retrieved_ids,
            expected_evidence,
            {record["memory_id"]: record for record in retrieved},
            float(self.config["reward_weights"]["citation"]),
        )
        if not question.get("answer"):
            result["total"] = float(self.config["reward_weights"]["citation"]) * result["citation_f1"]
        expected_sessions = {value.split(":", 1)[0].lstrip("d") for value in question["evidence_ids"]}
        cited_sources = [
            {"memory_id": record["memory_id"], **source}
            for record in retrieved if record["memory_id"] in citations for source in record["sources"]
        ]
        cited_sessions = {
            str(source.get("session_id", source["dia_id"].split(":", 1)[0].lstrip("d")))
            for source in cited_sources
        }
        return {
            "sample_id": memory.sample_id,
            "qa_sign": question["qa_sign"],
            "stage": stage,
            "question": question["question"],
            "reference": question.get("answer", ""),
            "prediction": parsed.answer,
            "reason": parsed.reason,
            "category": question["category"],
            "abstained": parsed.status == "abstained",
            **parsed.diagnostics(answer_format),
            "cited_sessions": sorted(cited_sessions),
            "cited_sources": cited_sources,
            "cross_session_recall": (
                len(expected_sessions & cited_sessions) / len(expected_sessions)
                if len(expected_sessions) > 1 else None
            ),
            "expected_evidence": question.get("evidence_ids", []),
            "has_complete_evidence": bool(question.get("has_complete_evidence")),
            "stored_evidence_recall": evidence_recall(expected_evidence, stored_evidence),
            "retrieved_memory_ids": retrieved_ids,
            "context_evidence_ids": sorted({
                source["dia_id"] for record in retrieved for source in record["sources"]
            }),
            "citations": citations,
            "invalid_citation_ids": sorted(set(citations) - set(retrieved_ids)),
            "raw_answer": response,
            **result,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the trained memory-agent adapters.")
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--extractor-sft", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--encoder-path")
    parser.add_argument("--extractor-log", type=Path, help="Write the extractor prompts and generated tokens to JSONL.")
    parser.add_argument("--extractor-only", action="store_true", help="Run fact extraction and skip memory QA.")
    parser.add_argument("--fidelity-probes", action="store_true",
                        help="Run the independent synthetic extractor holdout instead of LoCoMo.")
    parser.add_argument("--memory-token-budget", type=int, help="Maximum tokens of stored fact text.")
    parser.add_argument("--qa-top-k", type=int, help="Maximum number of memories per question.")
    parser.add_argument("--qa-retrieval", choices=("vector", "hybrid"))
    parser.add_argument("--qa-reranker", type=Path, metavar="ADAPTER",
                        help="Rerank hybrid QA candidates with a separate LoRA. With --qa-diagnostics, compare hybrid and reranked.")
    parser.add_argument("--qa-reranker-candidate-method", choices=QA_CANDIDATE_METHODS)
    parser.add_argument("--qa-diagnostics", type=Path, metavar="DIR",
                        help="Compare five QA contexts from one validation memory bank.")
    parser.add_argument("--retention-modes", nargs="+", choices=MODES,
                        help="Validation only. Adds core automatically. Oracle uses gold IDs for diagnosis only.")
    parser.add_argument("--quote-fraction", type=float, default=.25, help="Maximum fraction for supplemental quotes.")
    parser.add_argument("--quote-seed", type=int, default=0)
    parser.add_argument("--qa-memory-state", type=Path, metavar="JSON",
                        help="Use a saved final validation memory for the QA diagnostic.")
    parser.add_argument("--qa-answer-format", choices=QA_ANSWER_FORMATS,
                        help="Select the answer prompt and parser. The default is compact.")
    parser.add_argument("--qa-compare-answer-formats", action="store_true",
                        help="Compare compact and legacy answers on identical ordered validation memories.")
    parser.add_argument("--mode", choices=("append", "prompt", "joint"), default="joint")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation.jsonl"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.retention_modes:
        if (args.qa_diagnostics is None or args.qa_memory_state or config.get("recovery")
                or args.qa_compare_answer_formats or args.split != "val" or args.extractor_only):
            parser.error("--retention-modes requires fresh --qa-diagnostics on val with recovery disabled.")
        if not 0 <= args.quote_fraction <= 1:
            parser.error("--quote-fraction must be between 0 and 1.")
        args.retention_modes = list(dict.fromkeys(["core", *args.retention_modes]))
    if args.qa_answer_format:
        config["qa_answer_format"] = args.qa_answer_format
    if args.qa_retrieval:
        config["qa_retrieval_method"] = args.qa_retrieval
    if args.qa_reranker_candidate_method:
        config["qa_reranker_candidate_method"] = args.qa_reranker_candidate_method
    if args.qa_diagnostics is not None and (args.split != "val" or args.extractor_only):
        parser.error("--qa-diagnostics requires validation memory QA.")
    if args.qa_memory_state is not None and args.qa_diagnostics is None:
        parser.error("--qa-memory-state requires --qa-diagnostics.")
    if args.qa_compare_answer_formats and (
        args.qa_memory_state is None or args.qa_diagnostics is None or args.qa_answer_format is not None
    ):
        parser.error("--qa-compare-answer-formats needs a fixed snapshot and diagnostics, and selects both formats.")
    if args.extractor_only and args.extractor_log is None:
        parser.error("--extractor-only requires --extractor-log.")
    if args.fidelity_probes and not args.extractor_only:
        parser.error("--fidelity-probes requires --extractor-only.")
    if args.qa_reranker is not None and (args.mode != "joint" or args.extractor_only):
        parser.error("--qa-reranker requires joint memory QA.")
    if not args.extractor_only and args.encoder_path is None:
        parser.error("--encoder-path is required for memory QA.")
    if args.extractor_log and not args.extractor_only and args.extractor_log.resolve() == args.output.resolve():
        parser.error("--extractor-log and --output must be different files.")
    if args.mode == "joint" and args.adapter_dir is None:
        parser.error("--adapter-dir is required in joint mode.")
    if args.mode != "joint" and args.extractor_sft is None:
        parser.error("--extractor-sft is required for baseline evaluation.")
    if args.model_path:
        config["model_name_or_path"] = args.model_path
    for value, key in (
        (args.memory_token_budget, "memory_token_budget"),
        (args.qa_top_k, "qa_retrieval_top_k"),
    ):
        if value is not None:
            if value < 1:
                parser.error(f"{key} must be positive.")
            config[key] = value
    conversations = []
    if not args.fidelity_probes:
        data_dir = args.data_dir or Path(config["data_dir"])
        conversations = get_split_samples(load_locomo(data_dir), args.split)
        if not conversations:
            parser.error(f"No conversations for split {args.split!r} in {data_dir}.")
    snapshot = read_memory_json(args.qa_memory_state) if args.qa_memory_state else None
    if snapshot is not None and snapshot.get("uses_labels"):
        parser.error("Label-assisted diagnostic snapshots cannot be reused as ordinary QA memory.")
    if snapshot is not None and (
        len(conversations) != 1 or snapshot.get("sample_id") != conversations[0]["sample_id"]
    ):
        parser.error("The memory snapshot must belong to the single validation conversation.")
    evaluator = Evaluator(
        config, args.adapter_dir, None if args.extractor_only else TextEncoder(args.encoder_path),
        args.mode, args.extractor_sft, extractor_log=args.extractor_log,
        qa_reranker=args.qa_reranker,
    )
    if args.extractor_log is not None:
        args.extractor_log.parent.mkdir(parents=True, exist_ok=True)
        args.extractor_log.write_text("", encoding="utf-8")
    if args.fidelity_probes:
        rows = []
        for chunk, required, forbidden in extractor_probe_cases():
            facts, _, _, _ = evaluator.extract_session("extractor-holdout", chunk, [])
            rows.append({
                "session_id": chunk["session_id"],
                **score_probe(facts, chunk["session_evidences"][0], required, forbidden),
            })
        print(json.dumps({
            "fidelity_probes": rows,
            "passed": sum(row["passed"] for row in rows),
            "total": len(rows),
            "extractor_log": str(args.extractor_log.resolve()),
        }, ensure_ascii=False))
        return 0
    if args.extractor_only:
        recalls = []
        detail_hits = detail_total = contradictions = accepted_facts = 0
        for conversation in conversations:
            previous_turns = []
            for chunk in conversation["chunks"]:
                facts, _, recall, fidelity = evaluator.extract_session(conversation["sample_id"], chunk, previous_turns)
                detail_hits += fidelity["detail_hits"]
                detail_total += fidelity["detail_total"]
                contradictions += fidelity["contradictions"]
                accepted_facts += len(facts)
                previous_turns = chunk["turns"][-4:]
                if recall is not None:
                    recalls.append(recall)
        print(json.dumps({
            "extractor_evidence_recall": sum(recalls) / max(len(recalls), 1),
            "sessions_with_labeled_evidence": len(recalls),
            "extractor_detail_recall": detail_hits / detail_total if detail_total else None,
            "extractor_obvious_contradiction_rate": contradictions / max(accepted_facts, 1),
            "extractor_log": str(args.extractor_log.resolve()),
        }, ensure_ascii=False))
        return 0
    from memoryr2_v1.progress import Progress

    progress = Progress(True)
    diagnostics = {} if args.qa_diagnostics is not None else None
    results: list[dict[str, Any]] = []
    for conversation in conversations:
        progress.begin(conversation["sample_id"])
        results.extend(evaluator._run_conversation(
            conversation, progress=progress, diagnostics=diagnostics, snapshot=snapshot,
            snapshot_dir=args.qa_diagnostics,
            compare_answer_formats=args.qa_compare_answer_formats,
            retention=RetentionStudy(args.retention_modes, args.quote_fraction, args.quote_seed)
            if args.retention_modes else None,
        ))
        progress.finish()
    if diagnostics is not None:
        summaries = {
            name: save_evaluation(rows, args.split, name, args.qa_diagnostics / f"{name}.jsonl")
            for name, rows in diagnostics.items()
        }
        (args.qa_diagnostics / "summary.json").write_text(
            json.dumps(summaries, indent=2) + "\n", encoding="utf-8",
        )
    summary = save_evaluation(results, args.split, args.mode, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def mean_present(values):
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def save_evaluation(results, split, mode, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    final_by_question = {}
    for row in results:
        final_by_question[row["sample_id"], row["qa_sign"]] = row.get("terminal_memory") or row
    final_rows = list(final_by_question.values())
    answerable = [
        row for row in final_rows if str(row.get("reference") or "").strip() and row["category"] != 5
    ]
    answer_scores = [row["answer_f1"] for row in answerable]
    citation_scores = [row["citation_f1"] for row in final_rows]
    category_five = [row for row in final_rows if row["category"] == 5]
    labeled = [
        row for row in final_rows if row.get("expected_evidence") and row.get("has_complete_evidence", True)
    ]
    cross_session = [row["cross_session_recall"] for row in labeled if row["cross_session_recall"] is not None]
    dialogues = {row["sample_id"]: row for row in results}
    summary = {
        "split": split,
        "mode": mode,
        "questions": len(final_rows),
        "answer_scored_questions": len(answer_scores),
        "answerable_questions_without_complete_evidence": sum(
            bool(row.get("reference")) and row["category"] != 5 and not row.get("has_complete_evidence", True)
            for row in final_rows
        ),
        "answer_f1": sum(answer_scores) / max(len(answer_scores), 1),
        "citation_f1": sum(citation_scores) / max(len(citation_scores), 1),
        "citation_f1_with_complete_evidence": mean_present([row["citation_f1"] for row in labeled]),
        "questions_with_labeled_evidence": len(labeled),
        "questions_with_stored_evidence": sum(row["stored_evidence_recall"] > 0 for row in labeled),
        "questions_with_retrieved_evidence": sum(row["context_evidence_recall"] > 0 for row in labeled),
        "context_evidence_recall": sum(row["context_evidence_recall"] for row in labeled) / max(len(labeled), 1),
        "cross_session_recall": sum(cross_session) / max(len(cross_session), 1),
        "extractor_fact_schema_rate": mean_present(row.get("fact_schema_rate") for row in dialogues.values()),
        "extractor_evidence_recall": mean_present(row.get("extractor_evidence_recall") for row in dialogues.values()),
        "extractor_detail_recall": mean_present(row.get("extractor_detail_recall") for row in dialogues.values()),
        "extractor_obvious_contradiction_rate": mean_present(
            row.get("extractor_obvious_contradiction_rate") for row in dialogues.values()
        ),
        "questions_without_citations": sum(not row.get("citations") for row in final_rows),
        "questions_with_invalid_citations": sum(bool(row.get("invalid_citation_ids")) for row in final_rows),
        "questions_with_correct_citation_zero_answer_f1": sum(
            bool(row.get("reference")) and row["category"] != 5
            and row.get("has_complete_evidence", True)
            and row["citation_f1"] > 0 and row["answer_f1"] == 0 for row in final_rows
        ),
        "category_5_questions": len(category_five),
        "category_5_abstention_rate": sum(row["abstained"] for row in category_five) / max(len(category_five), 1),
        "final_memory_tokens_mean": sum(row["final_memory_tokens"] for row in dialogues.values()) / max(len(dialogues), 1),
        "seconds": sum(row["dialogue_seconds"] for row in dialogues.values()),
        "output": str(output.resolve()),
    }
    if final_rows:
        summary["memory_token_budget"] = results[0]["memory_token_budget"]
        summary["qa_top_k"] = results[0]["qa_top_k"]
    if final_rows and "qa_output_status" in final_rows[0]:
        status_counts = {
            status: sum(row["qa_output_status"] == status for row in final_rows)
            for status in ("answered", "abstained", "empty", "format_error")
        }
        summary["qa_answer_format"] = final_rows[0]["qa_answer_format"]
        if final_rows[0].get("qa_reranker_candidate_method") is not None:
            summary["qa_reranker_candidate_method"] = final_rows[0]["qa_reranker_candidate_method"]
        summary["qa_output_status_counts"] = status_counts
        summary["qa_invalid_format_questions"] = sum(not row["qa_output_format_valid"] for row in final_rows)
        summary["qa_answerable_abstentions"] = sum(
            row["abstained"] for row in answerable
        )
        summary["qa_questions_with_evidence_and_empty_prediction"] = sum(
            row["context_evidence_recall"] > 0 and not row["prediction"].strip()
            for row in answerable
        )
    if final_rows and "retention_mode" in final_rows[0]:
        deltas = [row["answer_f1_delta_vs_core"] for row in answerable]
        summary.update(retention_mode=final_rows[0]["retention_mode"], uses_labels=final_rows[0]["uses_labels"],
                       answer_f1_delta_vs_core=mean_present(deltas),
                       answer_f1_wins=sum(d > 0 for d in deltas), answer_f1_losses=sum(d < 0 for d in deltas),
                       questions_gaining_context=sum(bool(row["gained_context_ids"]) for row in answerable),
                       questions_losing_context=sum(bool(row["lost_context_ids"]) for row in answerable),
                       stored_detail_recall=mean_present(row["stored_detail_recall"] for row in dialogues.values()),
                       quote_tokens_mean=mean_present(row["quote_tokens"] for row in dialogues.values()))
    if mode.removesuffix("_legacy") in {"hybrid", "reranked"} or any(
        "retention_mode" in row or "reranker_candidate_ids" in row for row in final_rows
    ):
        answerable_evidence = [
            row for row in answerable if row.get("expected_evidence") and row.get("has_complete_evidence", True)
        ]
        summary["answerable_labeled_questions"] = len(answerable_evidence)
        summary["answerable_context_evidence_recall"] = sum(
            row["context_evidence_recall"] for row in answerable_evidence
        ) / max(len(answerable_evidence), 1)
        cross_evidence = [row for row in answerable_evidence if row["cross_session_recall"] is not None]
        summary["cross_session_questions"] = len(cross_evidence)
        summary["cross_session_questions_with_all_evidence"] = sum(
            row["context_evidence_recall"] == 1.0 for row in cross_evidence
        )
        if final_rows and "retention_mode" in final_rows[0]:
            for key in ("extracted_ids", "core_ids", "stored_ids", "reranker_candidate_evidence_ids"):
                if key in final_rows[0]:
                    summary[f"cross_session_all_{key}"] = sum(
                        set(row["expected_evidence"]) <= set(row[key]) for row in cross_evidence
                    )
            total = sum(len(set(row["expected_evidence"])) for row in answerable_evidence)
            summary["stored_m_fail"] = (
                1 - sum(len(row["stored_ids"]) for row in answerable_evidence) / total if total else None
            )
    reranked = [row for row in final_rows if row.get("reranker_valid_selection") is not None]
    if reranked:
        summary["reranker_questions"] = len(reranked)
        summary["reranker_invalid_selections"] = sum(not row["reranker_valid_selection"] for row in reranked)
        summary["reranker_questions_with_candidate_evidence"] = sum(
            bool(set(row["expected_evidence"]) & set(row["reranker_candidate_evidence_ids"]))
            for row in reranked
        )
        summary["reranker_seconds"] = sum(row["reranker_seconds"] for row in reranked)
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
