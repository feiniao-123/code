from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import json
from math import sqrt
from statistics import mean

from .json_utils import DEFAULT_QA_ANSWER_FORMAT, parse_qa_response
from .prompts import build_answer_prompt, encode_chat_prompt, pack_answer_context
from .qa_reranker import evidence_ids, rank_selection
from .rewards import normalize_answer, token_f1


def visible_records(tokenizer, question, ranked, limit, top_k, answer_format=DEFAULT_QA_ANSWER_FORMAT):
    return pack_answer_context(tokenizer, question, ranked, limit, top_k=top_k, answer_format=answer_format)[1]


def covered_details(records):
    return {term for record in records for _, term in record.get("supporting_details", [])}


def ranking_outcome(tokenizer, item, response, limit, top_k):
    ranked, selected, valid = rank_selection(item["ranked"], item["candidates"], response, top_k)
    answer_format = item.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT)
    visible = (visible_records(tokenizer, item["question"], ranked, limit, top_k, answer_format)
               if selected else item["hybrid_visible"])
    expected = item["expected"]
    found = evidence_ids(visible) & expected
    return {"sources": found, "details": covered_details(visible),
            "recall": len(found) / len(expected), "full": item["cross_session"] and found == expected,
            "visible_ids": [record["memory_id"] for record in visible],
            "valid": valid, "selected": len(selected)}


def score_ranking(tokenizer, item, response, limit, top_k):
    outcome = ranking_outcome(tokenizer, item, response, limit, top_k)
    reference = item["sft_reference"]
    gained = len(outcome["sources"] - reference["sources"])
    lost = len(reference["sources"] - outcome["sources"])
    details_gained = len(outcome["details"] - reference["details"])
    details_lost = len(reference["details"] - outcome["details"])
    detail_scale = max(1, len(item["candidate_details"]))
    retrieval_reward = (
        0.4 * (gained - 1.25 * lost) / len(item["expected"])
        + 0.6 * (details_gained - 1.5 * details_lost) / detail_scale
        + 0.3 * (int(outcome["full"]) - int(reference["full"]))
    )
    reward = retrieval_reward - 0.25 * int(not outcome["valid"])
    return {**outcome, "reward": reward, "retrieval_reward": retrieval_reward,
            "gained": gained, "lost": lost,
            "details_gained": details_gained, "details_lost": details_lost,
            "detail_delta": (details_gained - details_lost) / detail_scale}


def has_retrieval_signal(scores):
    return len({score["retrieval_reward"] for score in scores if score["valid"]}) > 1


def answer_score(response, reference, answer_format):
    parsed = parse_qa_response(response, answer_format)
    if parsed.status == "abstained":
        return 0.0, parsed.status
    if parsed.status == "answered" and (answer_format != "legacy" or parsed.format_valid):
        return token_f1(parsed.answer, reference), parsed.status
    return None, parsed.status


def compare_answer_contexts(tokenizer, item, first, second, answer_batch):
    """Return paired F1s and parsed statuses using the same frozen answerer."""
    records = {record["memory_id"]: record for record in item["ranked"]}
    answer_format = item.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT)
    prompts = [
        encode_chat_prompt(tokenizer, build_answer_prompt(
            item["question"], [records[memory_id] for memory_id in ordering], answer_format,
        ))
        for ordering in (first, second)
    ]
    if prompts[0] == prompts[1] or not normalize_answer(item.get("reference_answer", "")):
        return None
    scores = [answer_score(answer, item["reference_answer"], answer_format) for answer in answer_batch(prompts)]
    if len(scores) != 2:
        raise ValueError("A paired QA comparison requires two answers.")
    f1s, statuses = zip(*scores, strict=True)
    return f1s, statuses


def replacement_actions(tokenizer, item, limit, top_k):
    """Return feasible, evidence-changing swaps, best-supported ones first."""
    order = item["sft_reference"]["visible_ids"]
    positions = {record["memory_id"]: index for index, record in enumerate(item["candidates"], 1)}
    if not order or any(memory_id not in positions for memory_id in order):
        return
    records = {record["memory_id"]: record for record in item["ranked"]}
    baseline = json.dumps({"selected_memory_ids": [positions[memory_id] for memory_id in order]}, separators=(",", ":"))
    root = score_ranking(tokenizer, item, baseline, limit, top_k)
    if root["visible_ids"] != order:
        return
    proposals = []
    for candidate in item["candidates"]:
        incoming = candidate["memory_id"]
        if incoming in order:
            continue
        for slot, outgoing in enumerate(order):
            replacement_order = list(order)
            replacement_order[slot] = incoming
            visible = [records[memory_id] for memory_id in replacement_order]
            sources = evidence_ids(visible) & item["expected"]
            outcome = {"sources": sources, "details": covered_details(visible),
                       "full": item["cross_session"] and sources == item["expected"]}
            priority = replacement_priority(root, outcome)
            if any(priority):
                proposals.append((priority, replacement_order, outgoing, incoming))
    for priority, replacement_order, outgoing, incoming in sorted(proposals, key=lambda entry: entry[0], reverse=True):
        action = json.dumps({"selected_memory_ids": [positions[memory_id] for memory_id in replacement_order]},
                            separators=(",", ":"))
        score = score_ranking(tokenizer, item, action, limit, top_k)
        if score["visible_ids"] == replacement_order:
            yield baseline, action, root, score, outgoing, incoming, priority


def replacement_priority(first, second):
    return (
        int(first["full"] != second["full"]),
        len(first["sources"] ^ second["sources"]),
        len(first["details"] ^ second["details"]),
    )


def answer_replacement_deltas(tokenizer, item, scores, answer_batch, budget, *, rng=None):
    deltas = [0.0] * len(scores)
    if budget < 2 or not normalize_answer(item.get("reference_answer", "")):
        return deltas, 0, False
    orders = defaultdict(list)
    for index, score in enumerate(scores):
        if score["valid"] and score["visible_ids"]:
            orders[tuple(score["visible_ids"])].append(index)
    counts = defaultdict(int)
    for order, indices in orders.items():
        counts[frozenset(order)] += len(indices)
    pairs = []
    for first, second in combinations(orders, 2):
        if len(first) != len(second) or sum(a != b for a, b in zip(first, second)) != 1:
            continue
        left = scores[orders[first][0]]
        right = scores[orders[second][0]]
        priority = (*replacement_priority(left, right), -min(counts[frozenset(first)], counts[frozenset(second)]))
        pairs.append((priority, first, second))
    if not pairs:
        return deltas, 0, False
    _, first, second = rng.choice(pairs) if rng is not None else max(pairs, key=lambda pair: pair[0])
    result = compare_answer_contexts(tokenizer, item, first, second, answer_batch)
    if result is None:
        return deltas, 0, False
    values, _ = result
    if None in values:
        return deltas, 2, False
    difference = (values[0] - values[1]) / 2
    for index in orders[first]:
        deltas[index] = difference
    for index in orders[second]:
        deltas[index] = -difference
    return deltas, 2, True


def answer_order_deltas(tokenizer, item, scores, answer_batch, budget):
    """Compare sampled permutations of the same visible records within a prompt budget."""
    deltas = [0.0] * len(scores)
    reference = item.get("reference_answer", "")
    answer_format = item.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT)
    if budget < 2 or not normalize_answer(reference):
        return deltas, 0

    by_set = defaultdict(lambda: defaultdict(list))
    for index, score in enumerate(scores):
        if score["valid"] and len(score["visible_ids"]) > 1:
            order = tuple(score["visible_ids"])
            by_set[frozenset(order)][order].append(index)
    records = {record["memory_id"]: record for record in item["ranked"]}
    f1_by_prompt = {}
    for orders in by_set.values():
        if len(orders) < 2:
            continue
        prompts = defaultdict(list)
        for order, indices in orders.items():
            prompt = tuple(encode_chat_prompt(tokenizer, build_answer_prompt(
                item["question"], [records[memory_id] for memory_id in order], answer_format,
            )))
            prompts[prompt].extend(indices)
        pending = [prompt for prompt in prompts if prompt not in f1_by_prompt]
        for prompt in pending[budget:]:
            del prompts[prompt]
        if len(prompts) < 2:
            continue
        pending = pending[:budget]
        if pending:
            answers = answer_batch([list(prompt) for prompt in pending])
            for prompt, answer in zip(pending, answers, strict=True):
                f1_by_prompt[prompt] = answer_score(answer, reference, answer_format)[0]
            budget -= len(pending)
        if any(f1_by_prompt[prompt] is None for prompt in prompts):
            continue
        center = mean(f1_by_prompt[prompt] for prompt in prompts)
        for prompt, indices in prompts.items():
            for index in indices:
                deltas[index] = f1_by_prompt[prompt] - center
    return deltas, len(f1_by_prompt)


def is_hard_state(item, top_k):
    reference = item["sft_reference"]
    tail = item["candidates"][top_k:]
    if (evidence_ids(tail) & (item["expected"] - reference["sources"])
            or covered_details(tail) - reference["details"]):
        return True
    available_sources = evidence_ids(item["candidates"]) & item["expected"]
    return item["cross_session"] and bool(reference["sources"]) and bool(available_sources - reference["sources"])


def rare_branch_rewards(scores, weight=0.1):
    # Count evidence outcomes, not different spellings or permutations of the same choice.
    outcomes = [(frozenset(score["sources"]), frozenset(score["details"]), score["valid"]) for score in scores]
    counts = {outcome: outcomes.count(outcome) for outcome in set(outcomes)}
    dominant_count = max(counts.values())
    dominant_reward = max(score["reward"] for score, outcome in zip(scores, outcomes, strict=True)
                          if counts[outcome] == dominant_count)
    return [
        score["reward"] + weight * max(0.0, score["reward"] - dominant_reward)
        if (counts[outcome] < dominant_count and score["valid"]
            and score["lost"] == 0 and score["details_lost"] == 0
            and (score["gained"] or score["details_gained"]))
        else score["reward"]
        for score, outcome in zip(scores, outcomes, strict=True)
    ]


def relative_advantages(rewards, std_floor=0.1):
    center = mean(rewards)
    scale = max(std_floor, sqrt(mean((reward - center) ** 2 for reward in rewards)))
    return [(reward - center) / scale for reward in rewards]
