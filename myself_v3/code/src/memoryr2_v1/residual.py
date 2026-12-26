"""Online, source-bound sentence retention. No access to future QA labels."""
import json
import re


def read_view(row):
    extras = row.get("residuals", [])
    if not extras:
        return row
    notes = " ".join(f"[{s['dia_id']}] {s['text']}" for s in extras)
    return dict(row, fact_text=row["fact_text"] + " Source: " + notes)


def terms(text):
    return set(re.findall(r"\w+", text.casefold()))


def rebalance(bank, target, fact, action):
    # Core writes can always reclaim storage previously used by evidence.
    cap = min(bank.budget - bank.tokens_used, int(bank.budget * bank.recovery["fraction"]))
    pool = []
    for mid, row in bank.records.items():
        allowed = {s["dia_id"] for s in row["sources"]}
        candidates = row.pop("residuals", [])
        if mid == target and action in ("ADD", "UPDATE"):
            text = fact.get("source_text", "")
            for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
                if sentence:
                    candidates.append(dict(dia_id=fact["dia_id"], text=sentence))
        for item in candidates:
            if item["dia_id"] not in allowed:
                continue
            missing = terms(item["text"]) - terms(row["fact_text"])
            if not missing:
                continue
            special = {w.casefold() for w in re.findall(r"\b(?:[A-Z][a-z]+|\d+|never|not|no)\b", item["text"])}
            cost = bank.token_count(json.dumps([mid, item], ensure_ascii=False, separators=(",", ":")))
            gain = (len(missing) + 4 * len(missing & special)) / max(1, cost)
            pool.append((gain, row["updated_chunk"], mid, cost, item))
    used = 0
    seen = set()
    for _, _, mid, cost, item in sorted(pool, key=lambda x: x[:3], reverse=True):
        key = item["dia_id"], item["text"]
        if key in seen or used + cost > cap:
            continue
        bank.records[mid].setdefault("residuals", []).append(item)
        seen.add(key)
        used += cost
    bank.residual_tokens = used
    bank.tokens_used += used
