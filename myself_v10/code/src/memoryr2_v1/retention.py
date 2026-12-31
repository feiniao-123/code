"""Bounded, read-only quote alternatives for validation. Writers never see the alternatives."""
from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, replace

from .fidelity import NAME, NON_NAMES, NUMBER_PATTERN, NEGATION, fact_fidelity
from .json_utils import normalize_dia_id
from .memory import QUERY_STOP_WORDS

MODES = ("core", "raw", "random", "similarity", "residual", "oracle")
STOP = QUERY_STOP_WORDS | frozenset(
    "am we you my your our me she he her his s ve ll m re t d just really like also "
    "hey hi yeah hello oh nice great good thanks much some such get got can could would".split()
)


def words(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - STOP


def source_ids(records):
    return {s["dia_id"] for row in records for s in row["sources"]}


def audit_sources(turns, facts):
    """Flag possible attribution errors for inspection. Never change training labels or sources."""
    by_id = {normalize_dia_id(t["dia_id"]): t for t in turns}
    speakers = {t["speaker"].casefold() for t in turns}
    for fact in facts:
        original = fact["dia_id"]
        if original not in by_id:
            continue
        terms = words(fact["fact_text"]) - speakers
        if len(terms) < 2:
            continue
        candidates = {
            key: len(terms & words(t["text"])) for key, t in by_id.items()
            if key and t["speaker"] == by_id[original]["speaker"]
        }
        best = max(candidates, key=candidates.get)
        if candidates[best] - candidates[original] >= 2 and candidates[best] / len(terms) >= .5:
            yield dict(original=original, suggested=best, claim=fact["fact_text"],
                       original_text=by_id[original]["text"], suggested_text=by_id[best]["text"],
                       matched_terms=candidates[best], total_terms=len(terms))


@dataclass(frozen=True)
class Quote:
    dia_id: str
    text: str
    session_id: int
    session_time: str
    cost: int
    priority: float

    def record(self, sample_id):
        # IDs are distinct from mNNNNNN and map back to exactly one real utterance.
        return dict(memory_id=f"{sample_id}-q{self.dia_id.replace(':', '-')}", fact_text=self.text,
                    sources=[dict(dia_id=self.dia_id, session_id=self.session_id, session_time=self.session_time)])


def residual_score(text, known, cost):
    missing = words(text) - known
    special = {s.casefold() for s in NAME.findall(text)} - NON_NAMES
    special.update(m[0].casefold() for m in NUMBER_PATTERN.finditer(text))
    special.update(("no", "not", "never", "without", "cannot"))
    lost_negation = NEGATION.search(text) and "__negation__" not in known
    return (len(missing) + 3 * len(missing & special) + 2 * bool(lost_negation)) / max(1, cost)


def fit(pool, cap):
    """Take complete utterances, skipping oversized entries. Stable ties by source."""
    kept = []
    for q in sorted(pool, key=lambda x: (-x.priority, x.dia_id)):
        if q.cost <= cap:
            kept.append(q)
            cap -= q.cost
    return kept


def _quote(turn, session_id, stamp, count, priority):
    dia_id = normalize_dia_id(turn["dia_id"])
    text = turn["text"].strip()
    if not dia_id or not text:
        return None
    body = f"{turn['speaker']}: {text}"
    return Quote(dia_id, body, session_id, stamp, count(body), priority)


def dropped_sources(events):
    removed = set()
    for event in events:
        if event["operation"] in ("DELETE", "UPDATE"):
            removed.update(source_ids([event["before"]]) - source_ids([event["after"]] if event["after"] else []))
        if event.get("evicted"):
            removed.update(source_ids([event["evicted"]]))
    return removed


class RetentionStudy:
    """One pool per alternative. Persist only surviving quotes, never the complete transcript."""

    def __init__(self, modes, fraction=.25, seed=0):
        if not modes or set(modes) - set(MODES) or len(set(modes)) != len(modes):
            raise ValueError("Specify distinct retention modes")
        if not 0 <= fraction <= 1:
            raise ValueError("Quote fraction must be in [0, 1]")
        self.modes = tuple(modes)
        self.fraction = fraction
        self.seed = seed
        self.pools = {mode: [] for mode in modes if mode not in {"core", "oracle"}}
        self.cursor = 0
        self.sequence = 0

    def capacity(self, bank):
        if bank.recovery:
            raise ValueError("Retention comparison requires baseline text accounting")
        if bank.tokens_used > bank.budget:
            raise ValueError("Core exceeds budget")
        return min(bank.budget - bank.tokens_used, int(bank.budget * self.fraction))

    def observe(self, bank, turns, session_id, stamp):
        """Call after each session's writes. No questions, answers or evidence labels."""
        cap = self.capacity(bank)
        # Do not resurrect an explicitly removed source as a supplemental quote.
        removed = dropped_sources(bank.operation_history[self.cursor:])
        self.cursor = len(bank.operation_history)
        current = [row for row in bank.records.values()
                   if any(s["session_id"] == session_id for s in row["sources"])]
        known = {}
        for turn in turns:
            speaker = turn["speaker"].casefold()
            if speaker not in known:
                claims = [r["fact_text"] for r in current if speaker in words(r["fact_text"])]
                known[speaker] = words(" ".join(claims))
                if any(NEGATION.search(claim) for claim in claims):
                    known[speaker].add("__negation__")
        for mode, old in self.pools.items():
            pool = [q for q in old if mode == "raw" or q.dia_id not in removed]
            for offset, turn in enumerate(turns, self.sequence):
                q = _quote(turn, session_id, stamp, bank.token_count, offset)
                if not q or (mode != "raw" and q.dia_id in removed):
                    continue
                if mode == "raw":
                    if q.cost <= bank.budget:
                        pool.append(q)
                    continue
                if q.cost > cap:
                    continue
                if mode == "random":
                    key = f"{self.seed}|{bank.sample_id}|{q.dia_id}"
                    score = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
                elif mode == "similarity":
                    score = max((bank.encoder.cosine(q.text, row["fact_text"]) for row in current), default=0.)
                else:
                    score = residual_score(turn["text"], known[turn["speaker"].casefold()], q.cost)
                    if not score:
                        continue
                pool.append(replace(q, priority=score))
            if mode == "raw":
                total = sum(q.cost for q in pool)
                while total > bank.budget:
                    total -= pool.pop(0).cost
                self.pools[mode] = pool
            else:
                self.pools[mode] = fit(pool, cap)
        self.sequence += len(turns)

    def view(self, bank, mode):
        if mode not in self.modes or mode == "oracle":
            raise ValueError("Unknown online retention mode")
        return _read_bank(bank, self.pools.get(mode, []), raw=mode == "raw")


def oracle_view(bank, chunks, gold, cap):
    """Label-assisted diagnostic only. Construct separately after the online pass."""
    missing = gold - source_ids(bank.records.values())
    pool = []
    for chunk in chunks:
        for turn in chunk["turns"]:
            if normalize_dia_id(turn["dia_id"]) in missing:
                q = _quote(turn, chunk["session_id"], chunk.get("session_time", ""), bank.token_count, 0)
                if q:
                    pool.append(q)
    return _read_bank(bank, fit(pool, cap))


def _read_bank(bank, quotes, raw=False):
    view = copy.copy(bank)
    view.records = {} if raw else dict(bank.records)
    view.operation_history = []
    view.tokens_used = 0 if raw else bank.tokens_used
    for quote in quotes:
        row = quote.record(bank.sample_id)
        if row["memory_id"] in view.records:
            raise ValueError("Duplicate quote ID")
        view.records[row["memory_id"]] = row
        view.tokens_used += quote.cost
    if view.tokens_used > bank.budget:
        raise ValueError("Quote budget exceeded")
    return view


def coverage(questions, sources):
    """Diagnostic counts by source ID, never a claim of semantic equivalence."""
    expected = [set(q["evidence_ids"]) for q in questions
                if q.get("evidence_ids") and q.get("has_complete_evidence", True)
                and q.get("category") != 5 and str(q.get("answer") or "").strip()]
    cross = [e for e in expected if len({x.split(":")[0] for x in e}) > 1]
    total = sum(map(len, expected))
    hits = sum(len(e & sources) for e in expected)
    return dict(answerable=len(expected), pairs=total, pair_hits=hits,
                m_fail=1 - hits / total if total else None,
                any_source=sum(bool(e & sources) for e in expected),
                all_sources=sum(e <= sources for e in expected),
                cross=len(cross), cross_all=sum(e <= sources for e in cross))


def stored_details(chunks, questions, view):
    """Post-hoc source-aligned detail probes. Never pass their results to the selector."""
    gold = {s for q in questions if q.get("category") != 5 and str(q.get("answer") or "").strip()
            and q.get("has_complete_evidence", True) for s in q.get("evidence_ids", [])}
    claims = {}
    for row in view.records.values():
        for source in row["sources"]:
            key = source["dia_id"]
            texts = row.get("source_claims", {}).get(key, [row["fact_text"]])
            claims.setdefault(key, []).extend(texts)
    hits = total = 0
    for chunk in chunks:
        turns = chunk["turns"]
        facts = [dict(dia_id=key, fact_text=text) for t in turns
                 if (key := normalize_dia_id(t["dia_id"])) in gold for text in claims.get(key, [])]
        result = fact_fidelity(facts, turns, gold)
        hits += result["detail_hits"]
        total += result["detail_total"]
    return dict(detail_hits=hits, detail_total=total, detail_recall=hits / total if total else None)
