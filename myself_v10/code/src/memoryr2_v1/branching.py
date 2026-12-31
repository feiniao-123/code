from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def stable_signature(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def rare_branch_adjustments(
    entries: Sequence[Mapping[str, Any]],
    *,
    minimum_ranks: int,
    weight: float,
    value_scale: float,
) -> list[dict[str, float | int]]:
    """Return a bounded, outcome-aware adjustment for comparable rare branches."""
    result = [
        {
            "adjustment": 0.0,
            "comparison_ranks": 0,
            "outcome_ranks": 0,
            "outcome_count": 0,
            "rarity": 0.0,
            "outcome_mean_reward": 0.0,
            "dominant_mean_reward": 0.0,
            "quality_delta": 0.0,
        }
        for _ in entries
    ]
    ranks = {int(entry["rank"]) for entry in entries}
    if len(ranks) < minimum_ranks or value_scale <= 0 or weight <= 0:
        return result

    rewards_by_outcome_and_rank: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        outcome = str(entry["outcome"])
        rank = int(entry["rank"])
        rewards_by_outcome_and_rank[outcome][rank].append(float(entry["reward"]))

    if len(rewards_by_outcome_and_rank) < 2:
        return result

    rank_means = {
        outcome: {
            rank: sum(values) / len(values)
            for rank, values in rank_rewards.items()
        }
        for outcome, rank_rewards in rewards_by_outcome_and_rank.items()
    }
    rank_counts = [len(values) for values in rank_means.values()]
    largest_branch = max(rank_counts)
    if largest_branch == min(rank_counts):
        return result
    total_ranks = len(ranks)
    outcome_means = {
        outcome: sum(values.values()) / len(values)
        for outcome, values in rank_means.items()
    }
    dominant_outcomes = {
        outcome
        for outcome, values in rank_means.items()
        if len(values) == largest_branch
    }
    dominant_mean = sum(outcome_means[outcome] for outcome in dominant_outcomes) / len(dominant_outcomes)

    for index, entry in enumerate(entries):
        outcome = str(entry["outcome"])
        branch_ranks = rank_means[outcome]
        frequency = len(branch_ranks) / total_ranks
        rarity = math.sqrt(max(0.0, 1.0 - frequency)) if len(branch_ranks) < largest_branch else 0.0
        comparison_mean = dominant_mean
        difference = outcome_means[outcome] - comparison_mean
        adjustment = float(weight) * rarity * math.tanh(difference / value_scale)
        result[index] = {
            "adjustment": adjustment,
            "comparison_ranks": total_ranks,
            "outcome_ranks": len(branch_ranks),
            "outcome_count": len(rank_means),
            "rarity": rarity,
            "outcome_mean_reward": outcome_means[outcome],
            "dominant_mean_reward": comparison_mean,
            "quality_delta": difference,
        }
    return result


def local_branch_advantages(rewards, outcomes, *, weight, value_scale, std_floor, clip):
    """Compare samples drawn from one saved state on one GPU."""
    if len(rewards) != len(outcomes) or not rewards:
        raise ValueError("Local branch scores require one outcome per sample.")
    entries = [
        {"rank": index, "outcome": outcome, "reward": reward}
        for index, (reward, outcome) in enumerate(zip(rewards, outcomes, strict=True))
    ]
    comparisons = rare_branch_adjustments(
        entries, minimum_ranks=2, weight=weight, value_scale=value_scale,
    )
    mean = sum(rewards) / len(rewards)
    scale = max(math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards)), std_floor, 1e-6)
    adjusted = [reward + float(score["adjustment"]) for reward, score in zip(rewards, comparisons, strict=True)]
    adjusted_mean = sum(adjusted) / len(adjusted)
    for score, reward in zip(comparisons, adjusted, strict=True):
        score["advantage"] = max(-clip, min(clip, (reward - adjusted_mean) / scale))
    return comparisons


def group_relative_advantages(
    entries: Sequence[Mapping[str, Any]],
    *,
    minimum_branch_ranks: int,
    branch_weight: float,
    branch_value_scale: float,
    advantage_clip: float,
    reward_std_floor: float = 0.1,
) -> dict[tuple[str, int], dict[str, float | int]]:
    """Compare eligible actions by slot and rare outcomes only within matching states."""
    results = {
        (str(entry["action_id"]), int(entry["rank"])): {
            "advantage": 0.0,
            "adjustment": 0.0,
            "comparison_ranks": 0,
            "outcome_ranks": 0,
            "outcome_count": 0,
            "rarity": 0.0,
            "outcome_mean_reward": 0.0,
            "dominant_mean_reward": 0.0,
            "quality_delta": 0.0,
        }
        for entry in entries
    }
    slot_groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    context_groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for entry in entries:
        slot_key = (str(entry["group"]), str(entry["role"]), str(entry["action_id"]))
        context_key = (*slot_key, str(entry["context"]))
        if entry.get("cross_rank_advantage", True):
            slot_groups[slot_key].append(entry)
        if entry.get("cross_rank_branch", True):
            context_groups[context_key].append(entry)

    for actions in context_groups.values():
        adjustments = rare_branch_adjustments(
            actions,
            minimum_ranks=minimum_branch_ranks,
            weight=branch_weight,
            value_scale=branch_value_scale,
        )
        for action, branch in zip(actions, adjustments, strict=True):
            key = str(action["action_id"]), int(action["rank"])
            results[key].update(branch)

    for actions in slot_groups.values():
        if len({int(action["rank"]) for action in actions}) < 2:
            continue
        base_rewards = [float(action["reward"]) for action in actions]
        base_mean = sum(base_rewards) / len(base_rewards)
        base_std = math.sqrt(sum((reward - base_mean) ** 2 for reward in base_rewards) / len(base_rewards))
        rewards = [
            float(action["reward"])
            + float(results[(str(action["action_id"]), int(action["rank"]))]["adjustment"])
            for action in actions
        ]
        mean = sum(rewards) / len(rewards)
        scale = max(base_std, reward_std_floor, 1e-6)
        for action, reward in zip(actions, rewards, strict=True):
            advantage = (reward - mean) / scale
            results[(str(action["action_id"]), int(action["rank"]))]["advantage"] = max(
                -advantage_clip, min(advantage_clip, advantage)
            )
    return results
