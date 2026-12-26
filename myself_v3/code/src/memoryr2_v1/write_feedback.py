"""Conservative write feedback. History is local to one conversation on one rank."""
from collections import Counter
from math import ceil, tanh
from statistics import fmean, median_low
import re


def terms(text):
    return set(re.findall(r"\w+", text.casefold())) - set("a an the is was in on of to and at for".split())


def candidate_quality(fact, pool, selected):
    """Only grade strong duplicates and selected, lexically and semantically distant facts."""
    tokens = terms(fact["fact_text"])
    if len(tokens) < 3:
        return 0.0
    close = set()
    distant = set()
    for row in pool:
        other = terms(row["fact_text"])
        mid = row["memory_id"]
        if len(other) < 3:
            continue
        subject = str((fact.get("fact") or {}).get("subject") or "").casefold()
        same_subject = subject and subject == str((row.get("fact") or {}).get("subject") or "").casefold()
        exact = fact["fact_text"].strip().casefold() == row["fact_text"].strip().casefold()
        if exact or (same_subject and len(tokens & other) >= 0.85 * len(tokens | other)):
            close.add(mid)
        elif not tokens & other and row.get("similarity", 1.0) < 0.20:
            distant.add(mid)
    chosen = set(selected)
    if chosen & distant:
        return -1.0
    if close:
        return 1.0 if chosen & close else -1.0
    return 0.0


def manager_options(fact, selected, current):
    options = ["ADD", "NOOP"]
    if selected:
        options.insert(0, "UPDATE")
        text = fact["fact_text"].casefold()
        if (re.search(r"\b(retracted|withdrew|withdrawn|expired|revoked|no longer valid)\b", text)
                and not re.search(r"\b(not|never|might|maybe|possibly|if|whether)\b", text)):
            options.insert(0, "DELETE")
    return [op for op in options if op != current]


def historical_feedback(history, actions, values, weight, scale):
    """Compare only against a valid, historically common action replayed here."""
    seen = [a for a in dict.fromkeys(actions) if a and history[a]]
    dominant = max(seen, key=history.get, default=None)
    baseline = fmean(v for a, v in zip(actions, values) if a == dominant) if dominant else 0.0
    result = []
    for action, value in zip(actions, values, strict=True):
        rarity = delta = 0.0
        if action and dominant and history[dominant] >= 3:
            rarity = 1 - history[action] / history[dominant]
            delta = value - baseline
        result.append(dict(rarity=rarity, quality_delta=delta, dominant_mean_reward=baseline,
                           adjustment=weight * rarity * tanh(delta / max(scale, 1e-6))))
    return result


def shared_schedule(roles, floor):
    """Evenly spread each role's shared quota across the global DDP schedule."""
    if not 0 < floor <= 1:
        raise ValueError("shared_update_floor must be in (0, 1]")
    counts = Counter(roles)
    if not counts:
        return []
    cap = median_low(counts.values()) if len(counts) > 1 else max(counts.values())
    seen = Counter()
    flags = []
    for role in roles:
        n = counts[role]
        quota = min(n, max(cap, ceil(n * floor)))
        i = seen[role]
        flags.append((i + 1) * quota // n > i * quota // n)
        seen[role] += 1
    return flags
