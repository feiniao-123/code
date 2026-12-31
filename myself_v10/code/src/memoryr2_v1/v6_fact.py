"""Test a memory exchange by reconstructing other, related events without their source."""
import hashlib
import math
import re
from collections import Counter
from functools import lru_cache
from statistics import fmean

from .fidelity import NEGATION
from .prompts import encode_chat_prompt
from .retention import Quote
from .v5_bd import LIMIT, _split, _terms, _TIME, distributed

_GENERIC = set(("did doing done made make time day way new good fun going went want lot say "
                "came never always take took getting back let tell definitely last next today "
                "recently actually enjoy love every well one too still week weekend year month "
                "thing gonna happy hope wanted first little keep also started around trying "
                "out but wait soon see being all not don didn isn won let any yep aww haha "
                "here now even lots having those must bet other then should these about "
                "because into since than them away might had does always still another make "
                "very wonderful such taking making everything give try feel feels looks "
                "cute amazing adorable awesome imagine appreciate bring find need getting "
                "blast joy furry sure only along incredible beautiful something remember").split())
_PERSON = re.compile(r"\b(?:I|my|we|our|he|she|his|her|they|their|family|"
                     r"sister|brother|parents?|wife|husband|daughter|son|girlfriend|boyfriend)\b",re.I)
_ACTION = re.compile(r"\b(?:\w{3,}(?:ed|ing)|had|have|got|went|met|bought|found|made|took|"
                     r"gave|saw|did|won|lost|ate|ran|flew|spent|own|live|work|plan|will|"
                     r"visit|go|play|take|usually|often|always|never|every|keep|use)\b|'ll\b",re.I)
_RELATION = re.compile(r"\b(?:family|friend|sister|brother|parents?|wife|husband|daughter|son|"
                       r"girlfriend|boyfriend|partner|cousin|mother|father|mom|dad)\b",re.I)
_DETAIL = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",re.I)


def held_out(key):
    # Hold back target IDs, not memories. All candidates retain their usual write rights.
    return hashlib.sha256(("fact-v6/"+key).encode()).digest()[0] < 64


@lru_cache(maxsize=16384)
def topics(text):
    return frozenset(w for w in _terms(text)-_GENERIC if len(w)>=3 and not _TIME.fullmatch(w))


@lru_cache(maxsize=16384)
def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def copies(target, text):
    return " "+normalized(target)+" " in " "+normalized(text)+" "


def fact_probe(q):
    """Select one entire event statement, preserving time, polarity and relationships."""
    who, body = _split(q.text)
    if not who:
        return None
    choices = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
        text = sentence.strip()
        if ("?" in text or not 5<=len(text.split())<=50 or not _PERSON.search(text)
                or not (_ACTION.search(text) or _TIME.search(text) or _DETAIL.search(text))
                or re.search(r"\b(?:can't wait|cannot wait|fingers crossed|I bet|I hope|I imagine)\b",text,re.I)
                or re.match(r"^(?:hey|hi|thanks|wow|sounds|looks|how|what|do you)\b",text,re.I)):
            continue
        keys = sorted(topics(text)-{who.casefold()}, key=lambda w:(-len(w),w))
        if len(keys)<2:
            continue
        features = [kind for kind,pat in (("time",_TIME),("quantity",_DETAIL),
                    ("relationship",_RELATION),("negation",NEGATION)) if pat.search(text)]
        weight = 3*len(features)+min(6,len(keys))
        choices.append((weight,dict(dia_id=q.dia_id, speaker=who, session_time=q.session_time,
                                    target=text, cue=keys[0], features=features, topics=keys)))
    return max(choices,key=lambda item:item[0])[1] if choices else None


def probe_pool(frames):
    """No QA questions. Track withdrawal and exclude sources of core summaries."""
    active, extracted = {}, set()
    for frame in frames:
        extracted.update(frame["extracted"])
        for key in frame["removed"]:
            active.pop(key,None)
        for row in frame["candidates"]:
            if row["dia_id"] not in frame["removed"]:
                active[row["dia_id"]] = row
    pool = {k:p for k,row in active.items() if k not in extracted
            and (p:=fact_probe(Quote(**row))) is not None}
    # Prefer an event cue shared by other statements over an isolated long word.
    freq = Counter(w for row in active.values() for w in topics(_split(row["text"])[1]))
    for p in pool.values():
        p["cue"] = max(p["topics"],key=lambda w:(min(5,freq[w]),len(w)))
    return pool


def support(probe, records, limit):
    # Rank by the public cue and speaker. Never use hidden target terms for ranking.
    who, cue = probe["speaker"].casefold(), probe["cue"]
    ranked = []
    for key, text in records:
        if key==probe["dia_id"] or copies(probe["target"],text):
            continue
        same_session = bool(probe["session_time"] and text.startswith("["+probe["session_time"]+"]"))
        speaker = who in text.casefold()
        match = cue in topics(text)
        if match or (same_session and speaker):
            ranked.append((4*match+2*speaker+same_session,key,text))
    return [(k,t) for _,k,t in sorted(ranked,key=lambda x:(-x[0],x[1]))[:limit]]


def dated(q):
    return f"[{q.session_time}] {q.text}"


def logp(policy, probe, records):
    """Mean teacher-forced log P of a whole statement under frozen bare Qwen."""
    prompt = ("Reconstruct one complete statement from the indicated conversation. "
              "Use records as evidence only. Preserve people, action, details, time and negation. "
              "Output the statement without a speaker label.\nRecords:\n" +
              "\n".join(text for _,text in records) +
              f"\nSpeaker: {probe['speaker']}\nSession: {probe['session_time']}\nTopic: {probe['cue']}\nStatement:")
    if any(k==probe["dia_id"] or copies(probe["target"],t) for k,t in records):
        raise ValueError("Target source or statement visible")
    ids = encode_chat_prompt(policy.tokenizer,prompt)
    target = policy.tokenizer.encode(probe["target"],add_special_tokens=False)
    if not target or len(target)>policy.max_response_tokens or len(ids)+len(target)>policy.max_total_tokens:
        raise ValueError("Fact exceeds model budget")
    with policy._unwrapped().disable_adapter():
        score = float(policy._response_log_probs(ids,target,with_grad=False).float().mean())
    if not math.isfinite(score):
        raise ValueError("Non-finite fact score")
    return score


def related(quote, pool, excluded, alternatives):
    who, body = _split(quote.text)
    keys = topics(body)-{who.casefold()}
    ranked = []
    for key,p in pool.items():
        if key in excluded or held_out(key):
            continue
        common = keys.intersection(p["topics"])
        if not common or any(copies(p["target"],text) for _,text in alternatives):
            continue
        # Favor overlap on distinctive content and same speaker. Stable ID tie break.
        score = len(common)/(len(keys)+len(p["topics"])) + .1*(p["speaker"]==who)
        ranked.append((-score,key))
    return min(ranked)[1] if ranked else None


class FactTransfer:
    """Measure take vs keep on the same third-party statements for both sides."""
    def __init__(self, measure):
        self.measure = measure
        self.pool = {}

    def offer(self, claims, quotes, live, key, old):
        new = [(key,dated(quotes[key]))]
        previous = [(u,dated(quotes[u])) for u in sorted(old)]
        sides = new + previous
        excluded = {k for k,_ in sides}
        witnesses = {u:related(quotes[u], self.pool, excluded, sides) for u,_ in sides}
        matched = bool(witnesses[key] and any(witnesses[u] for u in old))
        results = {}
        if matched:
            common = [(f"core:{i}",t) for i,t in enumerate(claims)]
            common.extend((u,dated(quotes[u])) for u in sorted(live.difference(old)))
            for source in sorted(set(witnesses.values())-{None}):
                p = self.pool[source]
                background = support(p,common,5)
                keep = self.measure(p,background+previous)
                take = self.measure(p,background+new)
                results[source] = dict(**p, keep_logp=keep, take_logp=take,
                                       support=[k for k,_ in background], delta=take-keep)
        # Give the two sides equal weight even when the incumbent is a bundle.
        change = 0.
        if matched:
            challenger = results[witnesses[key]]["delta"]
            incumbent = fmean(results[witnesses[u]]["delta"] for u in old if witnesses[u])
            change = LIMIT * math.tanh((challenger+incumbent)/2)
        return dict(method="fact_transfer", matched=matched, witnesses=witnesses,
                    probes=results, adjustment=change)


def callback(frames, measure, acc, gather):
    strategy = FactTransfer(measure)
    compute = distributed(strategy,acc,gather)
    index = {r["dia_id"]:i for i,f in enumerate(frames) for r in f["candidates"]}
    current = -1

    def compare(claims, quotes, live, proposals):
        nonlocal current
        i, = {index[k] for k in proposals}
        if i<current or claims!=frames[i]["active_claims"]:
            raise ValueError("Non-causal fact comparison")
        if i!=current:
            strategy.pool = probe_pool(frames[:i+1])
            current = i
        return compute(claims, quotes, live, proposals)
    return compare
