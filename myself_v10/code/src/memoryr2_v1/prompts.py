from __future__ import annotations

import json
import re
from typing import Any

from .json_utils import DEFAULT_QA_ANSWER_FORMAT


def trim_prompt_ids(ids, limit):
    if len(ids) <= limit:
        return ids
    head = min(256, limit // 4)
    return ids[:head] + ids[-(limit - head):]


def encode_chat_prompt(tokenizer, prompt: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
    )


def pack_answer_context(
    tokenizer, question, candidates, max_tokens, *, top_k=None, skipped_ids=None,
    answer_format=DEFAULT_QA_ANSWER_FORMAT,
):
    """Return the exact input IDs and the complete records visible to the model."""
    packed = []
    prompt_ids = encode_chat_prompt(tokenizer, build_answer_prompt(question, [], answer_format))
    if len(prompt_ids) > max_tokens:
        raise ValueError("Question and answer instructions exceed the QA input budget.")
    for record in candidates:
        if top_k is not None and len(packed) >= top_k:
            break
        trial = encode_chat_prompt(tokenizer, build_answer_prompt(question, [*packed, record], answer_format))
        if len(trial) <= max_tokens:
            packed.append(record)
            prompt_ids = trial
        elif skipped_ids is not None:
            skipped_ids.append(record["memory_id"])
    return prompt_ids, packed


def build_extractor_prompt(
    sample_id: str, chunk: dict[str, Any], previous_turns: list[dict[str, Any]] | None = None,
) -> str:
    turns = chunk["turns"]
    conversation = "\n".join(
        f"[{turn.get('dia_id', '')}] {turn.get('speaker', '')}: {turn.get('text', '')}"
        for turn in turns
    )
    context = ""
    if previous_turns:
        prior_dialogue = "\n".join(
            f"{turn.get('speaker', '')}: {str(turn.get('text', ''))[:240]}"
            for turn in previous_turns
        )
        context = (
            "Previous session (context only). Extract facts and source IDs from the current Dialogue.\n"
            f"{prior_dialogue}\n\n"
        )
    return f"""You extract durable, useful facts from a conversation session.
Return only a JSON object with a `facts` array. Each fact must be atomic, self-contained,
faithful to the dialogue, and include `fact_text`, a structured `fact` object, and the
exact source `dia_id`. Do not invent facts. A single utterance may support multiple facts.
Keep the exact names, numbers, dates, list items and negation needed to understand each claim.
Split independent claims from the same utterance into short facts with the same source ID.
Use empty `facts` when nothing should be remembered.

Conversation ID: {sample_id}
Session ID: {chunk['session_id']}
Session time: {chunk.get('session_time', '')}

{context}Dialogue:
{conversation}

Output schema:
{{"facts":[{{"fact_text":"...","fact":{{"subject":"...","predicate":"...","object":"...","attributive":0,"adverbial":0,"complement":0}},"dia_id":"d1:1"}}]}}"""


def build_matcher_prompt(fact: dict[str, Any], candidates: list[dict[str, Any]], top_k: int) -> str:
    from .v10 import enabled, LocalPrompt
    if enabled.get():
        return LocalPrompt("matcher",fact,candidates,top_k)
    return f"""Choose up to {top_k} existing memories that refer to the same event or claim
as the new fact, including memories it explicitly corrects or retracts. Sharing a person,
object, place, or topic alone is not enough. Return an empty selection when no candidate applies.
Return only JSON in the form {{"selected_memory_ids":["memory-id"]}}.
Use only IDs from the candidate list. Do not select memories based on general topic similarity.

New fact:
{json.dumps(fact, ensure_ascii=False)}

Candidate memories:
{json.dumps(candidates, ensure_ascii=False)}"""


def build_manager_prompt(
    fact: dict[str, Any], selected_candidates: list[dict[str, Any]],
    memory_token_budget: int, tokens_used: int = 0,
) -> str:
    from .v10 import enabled, LocalPrompt
    if enabled.get():
        return LocalPrompt("manager",fact,selected_candidates,memory_token_budget,tokens_used)
    return f"""Manage one new fact in a persistent memory bank.
Choose one operation: ADD, UPDATE, DELETE, or NOOP. UPDATE and DELETE must target one of the
selected candidates. UPDATE only when the new fact supplements or corrects the same event or
claim. Do not replace an unrelated fact merely because it shares a person, object, place, or topic.
ADD is appropriate for a distinct fact, even when the same person already has other memories.
Use NOOP for uncertain or short-lived details that do not deserve a memory. If a repeated fact
adds a new supporting source, UPDATE it and preserve the old sources that still support it.
Use DELETE for an explicitly retracted or obsolete selected memory that should be removed.
At capacity, ADD may set evict_memory_id to replace a selected obsolete memory atomically.
Leave it null otherwise.
Keep sources that still support the resulting fact and drop sources disproved by a
correction. Every source ID must come from the new fact or selected candidates.
For UPDATE, copy the new fact_text exactly. When keeping older claims as well, copy
the full supported claims as separate lines and list their sources in keep_source_dia_ids.
The program only keeps a source alongside the complete claim that it supports.
Return only JSON with keys `operation`, `memory_id`, `fact_text`, `fact`, and
`keep_source_dia_ids`. Use null for `memory_id` when no target is needed.
The memory bank uses {tokens_used} of {memory_token_budget} tokens.
The program enforces the memory budget and rejects writes that exceed it.

New fact:
{json.dumps(fact, ensure_ascii=False)}

Selected old memories:
{json.dumps(selected_candidates, ensure_ascii=False)}"""


def align_manager_supervision(prompt, target):
    """Translate existing builder-generated UPDATE examples to supported claims."""
    header, separator, examples = prompt.partition("\n\nNew fact:\n")
    fact_json, candidate_separator, candidates_json = examples.partition("\n\nSelected old memories:\n")
    usage = re.search(r"The memory bank uses (\d+) of (\d+) tokens\.", header)
    if not (separator and candidate_separator and usage):
        return prompt, target
    fact = json.loads(fact_json)
    candidates = json.loads(candidates_json)
    prompt = build_manager_prompt(fact, candidates, int(usage[2]), int(usage[1]))
    if target.get("operation") != "UPDATE":
        return prompt, target
    candidate = next(item for item in candidates if item["memory_id"] == target["memory_id"])
    requested = set(target.get("keep_source_dia_ids") or [])
    existing = {source["dia_id"] for source in candidate["sources"]}
    source_claims = candidate.get("source_claims")
    if source_claims is None:
        source_claims = {source: [candidate["fact_text"]] for source in existing} if len(existing) == 1 else {}
    keep_ids = sorted(requested & existing & source_claims.keys())
    lines = [claim for dia_id in keep_ids for claim in source_claims[dia_id]]
    lines.append(fact["fact_text"])
    return prompt, {
        **target, "fact_text": "\n".join(dict.fromkeys(lines)), "fact": fact["fact"],
        "keep_source_dia_ids": keep_ids,
    }


def build_answer_prompt(
    question: str, memories: list[dict[str, Any]], answer_format: str = DEFAULT_QA_ANSWER_FORMAT,
) -> str:
    visible = [
        {"memory_id": record["memory_id"], "fact_text": record["fact_text"], "sources": [
            {key: source[key] for key in ("dia_id", "session_id", "session_time") if key in source}
            for source in record.get("sources", [])
        ]}
        for record in memories
    ]
    if answer_format == "legacy":
        instructions = """Answer the question using only the supplied memories. If the memories are insufficient, say I don't know.
Return JSON with answer, reason, and citations. Briefly explain the answer in reason.
List supporting memory IDs in citations. Identify each cited fact's session and dia_id in reason."""
    elif answer_format == DEFAULT_QA_ANSWER_FORMAT:
        instructions = """Answer using only the supplied memories. Return one JSON object with exactly these keys:
{"answer":"short answer","citations":["supporting memory_id"]}
Use a plain string for answer. Cite only supporting memory IDs from the list. Omit explanations.
If the memories are insufficient, return {"answer":"I don't know","citations":[]}."""
    else:
        raise ValueError(f"Unknown QA answer format: {answer_format!r}")
    return f"""{instructions}

Question:
{question}

Memories:
{json.dumps(visible, ensure_ascii=False, separators=(",", ":"))}"""
