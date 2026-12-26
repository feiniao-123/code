from __future__ import annotations

import json
import re
from time import monotonic

from .memory import QUERY_STOP_WORDS
from .prompts import encode_chat_prompt


CANDIDATE_LIMIT = 30
RESPONSE_TOKENS = 128
QA_CANDIDATE_METHODS = ("hybrid", "hybrid_with_entity_time", "linked", "supplement")


def evidence_ids(records):
    return {source["dia_id"] for record in records for source in record["sources"]}


def qa_reranker_candidates(memory, question, top_k, method):
    if method not in QA_CANDIDATE_METHODS:
        raise ValueError(f"Unknown reranker candidate method: {method!r}")
    ranked = memory.answer_context(question, None, method="hybrid")
    if method == "supplement":
        from .residual_v2 import supplement
        return supplement(question, ranked)
    if method == "linked":
        from .competition import link_candidates
        return link_candidates(question, ranked, memory.records.values(), CANDIDATE_LIMIT+6)
    if method == "hybrid" or len(ranked) <= CANDIDATE_LIMIT or top_k >= CANDIDATE_LIMIT:
        return ranked

    entities = {
        word.casefold() for word in re.findall(r"\b[A-Z][a-z]{2,}\b", question)
        if word.casefold() not in QUERY_STOP_WORDS | {"how", "which", "who", "why", "where", "when"}
    }
    times = set(re.findall(r"\b\d+\b", question))
    if not entities and not times:
        return ranked

    def lexical_priority(record):
        words = set(re.findall(r"[^\W_]+", record["fact_text"].casefold()))
        date_words = {word for source in record.get("sources", [])
                      for word in re.findall(r"\b\d+\b", str(source.get("session_time") or ""))}
        return len(times & (words | date_words)), len(entities & words)

    # Reserve a few candidate slots while preserving the original QA top-k.
    reserved = min(5, CANDIDATE_LIMIT - top_k)
    head = ranked[:CANDIDATE_LIMIT - reserved]
    tail = ranked[CANDIDATE_LIMIT - reserved:]
    supplemental = sorted((record for record in tail if any(lexical_priority(record))),
                          key=lexical_priority, reverse=True)[:reserved]
    selected = {record["memory_id"] for record in supplemental}
    return [*head, *supplemental, *(record for record in tail if record["memory_id"] not in selected)]


def supporting_details(question, answer, expected, record):
    """Conservative lexical check within claims from labelled sources."""
    def terms(text):
        return set(re.findall(r"[^\W_]+", text.casefold())) - QUERY_STOP_WORDS

    keywords = terms(answer)
    if not keywords or keywords <= {"yes", "no", "true", "false"}:
        return set()
    keywords = keywords - terms(question) or keywords
    minimum = 1 if "," in answer else min(2, len(keywords))
    sources = evidence_ids([record])
    claims = record.get("source_claims")
    if claims is None:
        claims = {source: [record["fact_text"]] for source in sources} if len(sources) == 1 else {}
    covered = set()
    for source in sources & set(expected):
        for claim in claims.get(source, []):
            matches = terms(claim) & keywords
            if len(matches) >= minimum:
                covered.update((source, term) for term in matches)
    return covered


def reranker_prompt(question, candidates, top_k):
    rows = [
        {
            "id": index,
            "fact": record["fact_text"],
            "times": list(dict.fromkeys(
                source["session_time"] for source in record["sources"] if source.get("session_time")
            )),
        }
        for index, record in enumerate(candidates, start=1)
    ]
    return (
        "Select memories that directly support answering the question. "
        "Check the person, event and time. Include complementary evidence from different "
        "sessions when needed. Skip duplicates and facts that only share a topic. "
        f"Return only JSON such as {{\"selected_memory_ids\":[2,5]}} using at most {top_k} "
        "candidate IDs in order of usefulness. Return an empty list if none support the answer.\n"
        f"Question: {question}\nCandidates:\n"
        + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    )


def pack_reranker_prompt(tokenizer, question, ranked, max_tokens, top_k, limit=CANDIDATE_LIMIT):
    pool = ranked[:limit]
    full_ids = encode_chat_prompt(tokenizer, reranker_prompt(question, pool, top_k))
    if len(full_ids) <= max_tokens:
        return full_ids, pool
    candidates = []
    prompt = reranker_prompt(question, candidates, top_k)
    ids = encode_chat_prompt(tokenizer, prompt)
    if len(ids) > max_tokens:
        raise ValueError("Reranker question and instructions exceed the prompt budget.")
    for record in pool:
        trial = reranker_prompt(question, [*candidates, record], top_k)
        trial_ids = encode_chat_prompt(tokenizer, trial)
        if len(trial_ids) <= max_tokens:
            candidates.append(record)
            ids = trial_ids
    return ids, candidates


def supervised_selection(coverages, top_k):
    remaining = set().union(*coverages)
    selected = []
    while remaining and coverages and len(selected) < top_k:
        best = max(range(len(coverages)), key=lambda i: len(coverages[i] & remaining))
        gained = coverages[best] & remaining
        if not gained:
            break
        selected.append(best + 1)
        remaining -= gained
    return {"selected_memory_ids": selected}


def rank_selection(ranked, candidates, response, top_k):
    response = response.strip()
    if response.startswith("```") and response.endswith("```"):
        response = response.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    try:
        parsed = json.loads(response)
    except ValueError:
        parsed = None
    positions = parsed.get("selected_memory_ids") if isinstance(parsed, dict) and len(parsed) == 1 else None
    valid = (
        isinstance(positions, list) and len(positions) <= top_k
        and all(type(item) is int and 1 <= item <= len(candidates) for item in positions)
        and len(set(positions)) == len(positions)
    )
    promoted = [candidates[index - 1] for index in positions] if valid else []
    selected_ids = [record["memory_id"] for record in promoted]
    selected = set(selected_ids)
    return promoted + [record for record in ranked if record["memory_id"] not in selected], selected_ids, valid


def apply_reranker(tokenizer, question, ranked, max_tokens, top_k, generate, limit=CANDIDATE_LIMIT):
    start = monotonic()
    ids, candidates = pack_reranker_prompt(tokenizer, question, ranked, max_tokens, top_k, limit)
    response = generate(ids) if candidates else ""
    ordered, selected_ids, valid = rank_selection(ranked, candidates, response, top_k)
    return ordered, {
        "reranker_candidate_ids": [record["memory_id"] for record in candidates],
        "reranker_selected_ids": selected_ids,
        "reranker_valid_selection": valid if candidates else None,
        "reranker_seconds": monotonic() - start,
    }
