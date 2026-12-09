from __future__ import annotations

import json
from typing import Any


def trim_prompt_ids(ids, limit):
    if len(ids) <= limit:
        return ids
    head = min(256, limit // 4)
    return ids[:head] + ids[-(limit - head):]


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
Use empty `facts` when nothing should be remembered.

Conversation ID: {sample_id}
Session ID: {chunk['session_id']}
Session time: {chunk.get('session_time', '')}

{context}Dialogue:
{conversation}

Output schema:
{{"facts":[{{"fact_text":"...","fact":{{"subject":"...","predicate":"...","object":"...","attributive":0,"adverbial":0,"complement":0}},"dia_id":"d1:1"}}]}}"""


def build_matcher_prompt(fact: dict[str, Any], candidates: list[dict[str, Any]], top_k: int) -> str:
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
Return only JSON with keys `operation`, `memory_id`, `fact_text`, `fact`, and
`keep_source_dia_ids`. Use null for `memory_id` when no target is needed.
The memory bank uses {tokens_used} of {memory_token_budget} tokens.
The program enforces the memory budget and rejects writes that exceed it.

New fact:
{json.dumps(fact, ensure_ascii=False)}

Selected old memories:
{json.dumps(selected_candidates, ensure_ascii=False)}"""


def build_answer_prompt(
    question: str, memories: list[dict[str, Any]], require_answer: bool = True
) -> str:
    instruction = (
        "Answer the question using only the supplied memories."
        if require_answer
        else "The benchmark marks this question unanswerable. Abstain by saying I don't know."
    )
    return f"""{instruction} If the memories are insufficient, say I don't know.
Return JSON with answer, reason, and citations. Briefly explain the answer in reason.
List supporting memory IDs in citations. Identify each cited fact's session and dia_id in reason.

Question:
{question}

Memories:
{json.dumps(memories, ensure_ascii=False)}"""
