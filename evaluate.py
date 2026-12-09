from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import sys
from time import monotonic
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from memoryr2_v1.data import get_split_samples, load_locomo
from memoryr2_v1.encoder import TextEncoder
from memoryr2_v1.json_utils import (
    normalize_dia_id,
    parse_answer,
    parse_fact_list,
    parse_memory_operation,
    parse_selected_memory_ids,
    valid_fact_fields,
)
from memoryr2_v1.memory import MemoryBank
from memoryr2_v1.policy import generate_answers
from memoryr2_v1.prompts import (
    build_answer_prompt,
    build_extractor_prompt,
    build_manager_prompt,
    build_matcher_prompt,
    trim_prompt_ids,
)
from memoryr2_v1.rewards import evidence_recall, question_reward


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
    ):
        self.config = config
        self.encoder = encoder
        self.mode = mode
        self.policy = policy
        self.extractor_log = extractor_log
        self.memory_token_budget = int(config["memory_token_budget"])
        self.qa_top_k = int(config["qa_retrieval_top_k"])
        self.qa_batch_size = int(config.get("qa_batch_size", 2))
        if min(self.memory_token_budget, self.qa_top_k, self.qa_batch_size) < 1:
            raise ValueError("The memory token budget, QA top-k and QA batch size must be positive.")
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
        if mode == "joint":
            self.model = PeftModel.from_pretrained(
                base, adapter_dir / "extractor", adapter_name="extractor", is_trainable=False,
            )
            self.model.load_adapter(adapter_dir / "matcher", adapter_name="matcher", is_trainable=False)
            self.model.load_adapter(adapter_dir / "manager", adapter_name="manager", is_trainable=False)
        else:
            self.model = PeftModel.from_pretrained(
                base, extractor_sft, adapter_name="extractor", is_trainable=False,
            )
        self.model.to(self.device)
        self.model.eval()
        self.max_prompt_tokens = int(config["max_prompt_tokens"])
        self.max_response_tokens = int(config["max_response_tokens"])

    def _encode_prompt(self, prompt: str) -> list[int]:
        token_ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
        )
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
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        context = self.model.disable_adapter() if role is None else nullcontext()
        if role is not None:
            self.model.set_adapter(role)
        with context, torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_response_tokens,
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
        for fact_index, raw_fact in enumerate(raw_facts[:int(self.config["max_facts_per_chunk"])]):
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

        expected = set(chunk.get("session_evidences", []))
        found = {fact["dia_id"] for fact in facts}
        recall = evidence_recall(expected, found) if expected else None
        schema_rate = len(facts) / len(raw_facts) if raw_facts else float(valid_json)
        if self.extractor_log is not None:
            write_extractor_log(
                self.extractor_log, self.tokenizer, sample_id, chunk, prompt_ids, output_ids, extractor_text,
                phase="evaluation", parsed_facts=raw_facts, accepted_facts=facts,
                valid_json=valid_json, missed_evidence_ids=sorted(expected - found), evidence_recall=recall,
            )
        return facts, schema_rate, recall

    def _run_conversation(self, conversation: dict[str, Any], progress=None) -> list[dict[str, Any]]:
        sample_id = conversation["sample_id"]
        start = monotonic()
        count_tokens = lambda text: len(self.tokenizer.encode(text, add_special_tokens=False))
        budget = self.memory_token_budget
        memory = MemoryBank(sample_id, int(self.config["retrieval_top_k"]), self.encoder, count_tokens, budget)
        questions_by_chunk = conversation["questions_by_last_chunk"]
        completed: list[dict[str, Any]] = []
        schema_rates = []
        evidence_recalls = []

        chunks = conversation["chunks"]
        previous_turns: list[dict[str, Any]] = []
        if progress:
            progress("Validation sessions", 0, len(chunks))
        for index, chunk in enumerate(chunks, 1):
            facts, schema_rate, recall = self.extract_session(sample_id, chunk, previous_turns)
            previous_turns = chunk["turns"][-4:]
            schema_rates.append(schema_rate)
            if recall is not None:
                evidence_recalls.append(recall)

            for fact in facts:
                if self.mode == "append":
                    memory.apply({"operation": "ADD"}, fact, set(), chunk["chunk_sign"], "eval:append")
                    continue
                pool = [record for record, _ in memory.search(fact["fact_text"], int(self.config["retrieval_top_k"]))]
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

            completed.extend(self._answer_questions(
                questions_by_chunk.get(chunk["chunk_sign"], []), memory, "at_evidence_complete",
            ))
            if progress:
                progress("Validation sessions", index, len(chunks))

        terminal_questions = [
            question
            for question in conversation["questions"]
            if question.get("has_complete_evidence") or question["category"] == 5
        ]
        terminal = self._answer_questions(
            terminal_questions, memory, "terminal_memory", progress=progress,
        )
        terminal_by_id = {item["qa_sign"]: item for item in terminal}
        for result in completed:
            result["terminal_memory"] = terminal_by_id.get(result["qa_sign"])
        completed_ids = {item["qa_sign"] for item in completed}
        results = completed + [item for item in terminal if item["qa_sign"] not in completed_ids]
        for item in results:
            item["final_memory_tokens"] = memory.tokens_used
            item["memory_token_budget"] = budget
            item["qa_top_k"] = self.qa_top_k
            item["dialogue_seconds"] = monotonic() - start
            item["fact_schema_rate"] = sum(schema_rates) / max(len(schema_rates), 1)
            item["extractor_evidence_recall"] = sum(evidence_recalls) / max(len(evidence_recalls), 1)
        return results

    def _answer_questions(self, questions, memory, stage, progress=None):
        if progress:
            progress("Validation terminal QA", 0, len(questions))
        results = []
        stored_evidence = {
            source["dia_id"]
            for record in memory.records.values()
            for source in record["sources"]
        }
        for start in range(0, len(questions), self.qa_batch_size):
            batch = questions[start:start + self.qa_batch_size]
            contexts = [
                memory.answer_context(question["question"], self.qa_top_k)
                for question in batch
            ]
            prompts = [
                build_answer_prompt(question["question"], context, require_answer=question["category"] != 5)
                for question, context in zip(batch, contexts, strict=True)
            ]
            if self.policy is not None:
                answers = self.policy.answer_batch(prompts)
            else:
                answers = generate_answers(
                    self.model, self.tokenizer, [self._encode_prompt(prompt) for prompt in prompts],
                    self.device, self.qa_batch_size, int(self.config["max_answer_tokens"]),
                )
            for question, context, response in zip(batch, contexts, answers, strict=True):
                results.append(self._score_answer(question, memory, stage, context, response, stored_evidence))
            if progress:
                progress("Validation terminal QA", len(results), len(questions))
        return results

    def _score_answer(self, question, memory, stage, retrieved, response, stored_evidence):
        retrieved_ids = [item["memory_id"] for item in retrieved]
        answer, citations, reason = parse_answer(response)
        expected_evidence = set(question.get("evidence_ids", []))
        result = question_reward(
            answer,
            question.get("answer", ""),
            citations,
            retrieved_ids,
            expected_evidence,
            memory.records,
            float(self.config["reward_weights"]["citation"]),
        )
        if not question.get("answer"):
            result["total"] = float(self.config["reward_weights"]["citation"]) * result["citation_f1"]
        expected_sessions = {value.split(":", 1)[0].lstrip("d") for value in question["evidence_ids"]}
        cited_sessions = {
            str(source.get("session_id", source["dia_id"].split(":", 1)[0].lstrip("d")))
            for record in retrieved
            if record["memory_id"] in citations for source in record["sources"]
        }
        first_line, _, explanation = answer.strip().partition("\n")
        abstained = (
            first_line.strip().lower().rstrip(".") in {"i don't know", "i do not know"}
            and (not explanation.strip() or explanation.lstrip().lower().startswith("reason:"))
        )
        return {
            "sample_id": memory.sample_id,
            "qa_sign": question["qa_sign"],
            "stage": stage,
            "question": question["question"],
            "reference": question.get("answer", ""),
            "prediction": answer,
            "reason": reason,
            "category": question["category"],
            "abstained": abstained,
            "cited_sessions": sorted(cited_sessions),
            "cross_session_recall": (
                len(expected_sessions & cited_sessions) / len(expected_sessions)
                if len(expected_sessions) > 1 else None
            ),
            "expected_evidence": question.get("evidence_ids", []),
            "stored_evidence_recall": evidence_recall(expected_evidence, stored_evidence),
            "retrieved_memory_ids": retrieved_ids,
            "citations": citations,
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
    parser.add_argument("--memory-token-budget", type=int, help="Maximum tokens of stored fact text.")
    parser.add_argument("--qa-top-k", type=int, help="Maximum number of memories per question.")
    parser.add_argument("--mode", choices=("append", "prompt", "joint"), default="joint")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation.jsonl"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.extractor_only and args.extractor_log is None:
        parser.error("--extractor-only requires --extractor-log.")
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
    data_dir = args.data_dir or Path(config["data_dir"])
    conversations = get_split_samples(load_locomo(data_dir), args.split)
    if not conversations:
        parser.error(f"No conversations for split {args.split!r} in {data_dir}.")
    evaluator = Evaluator(
        config, args.adapter_dir, None if args.extractor_only else TextEncoder(args.encoder_path),
        args.mode, args.extractor_sft, extractor_log=args.extractor_log,
    )
    if args.extractor_log is not None:
        args.extractor_log.parent.mkdir(parents=True, exist_ok=True)
        args.extractor_log.write_text("", encoding="utf-8")
    if args.extractor_only:
        recalls = []
        for conversation in conversations:
            previous_turns = []
            for chunk in conversation["chunks"]:
                _, _, recall = evaluator.extract_session(conversation["sample_id"], chunk, previous_turns)
                previous_turns = chunk["turns"][-4:]
                if recall is not None:
                    recalls.append(recall)
        print(json.dumps({
            "extractor_evidence_recall": sum(recalls) / max(len(recalls), 1),
            "sessions_with_labeled_evidence": len(recalls),
            "extractor_log": str(args.extractor_log.resolve()),
        }, ensure_ascii=False))
        return 0
    results: list[dict[str, Any]] = []
    for conversation in conversations:
        results.extend(evaluator._run_conversation(conversation))
    summary = save_evaluation(results, args.split, args.mode, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def save_evaluation(results, split, mode, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    final_by_question = {}
    for row in results:
        final_by_question[row["sample_id"], row["qa_sign"]] = row.get("terminal_memory") or row
    final_rows = list(final_by_question.values())
    answer_scores = [row["answer_f1"] for row in final_rows if row.get("reference") and row["category"] != 5]
    citation_scores = [row["citation_f1"] for row in final_rows]
    cross_session = [
        row["cross_session_recall"] for row in final_rows
        if row["cross_session_recall"] is not None
    ]
    category_five = [row for row in final_rows if row["category"] == 5]
    labeled = [row for row in final_rows if row.get("expected_evidence")]
    dialogues = {row["sample_id"]: row for row in results}
    summary = {
        "split": split,
        "mode": mode,
        "questions": len(final_rows),
        "answer_f1": sum(answer_scores) / max(len(answer_scores), 1),
        "citation_f1": sum(citation_scores) / max(len(citation_scores), 1),
        "questions_with_labeled_evidence": len(labeled),
        "questions_with_stored_evidence": sum(row["stored_evidence_recall"] > 0 for row in labeled),
        "questions_with_retrieved_evidence": sum(row["context_evidence_recall"] > 0 for row in labeled),
        "context_evidence_recall": sum(row["context_evidence_recall"] for row in labeled) / max(len(labeled), 1),
        "cross_session_recall": sum(cross_session) / max(len(cross_session), 1),
        "extractor_fact_schema_rate": sum(row["fact_schema_rate"] for row in dialogues.values()) / max(len(dialogues), 1),
        "extractor_evidence_recall": sum(row["extractor_evidence_recall"] for row in dialogues.values()) / max(len(dialogues), 1),
        "category_5_questions": len(category_five),
        "category_5_abstention_rate": sum(row["abstained"] for row in category_five) / max(len(category_five), 1),
        "final_memory_tokens_mean": sum(row["final_memory_tokens"] for row in dialogues.values()) / max(len(dialogues), 1),
        "seconds": sum(row["dialogue_seconds"] for row in dialogues.values()),
        "output": str(output.resolve()),
    }
    if final_rows:
        summary["memory_token_budget"] = results[0]["memory_token_budget"]
        summary["qa_top_k"] = results[0]["qa_top_k"]
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
