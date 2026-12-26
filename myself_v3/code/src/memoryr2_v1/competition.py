"""Causal budget competition. Only training feedback sees evidence labels."""
import math
import re
from collections import Counter
from functools import lru_cache
from random import Random

from .retention import Quote, words, _read_bank
from .branching import local_branch_advantages


@lru_cache(maxsize=16000)
def terms(text):
    return frozenset(words(text))


def detail(text, facts):
    speaker, _, body = text.partition(": ")
    tokens = terms(body)
    # Require one coherent matching claim; do not union unrelated events.
    covered = max((len(tokens & f) for f in facts if speaker.casefold() in f), default=0)
    return (len(tokens)-covered)/max(1, len(tokens))


class Competition:
    """Replay from the affected session only. No future state enters an online choice."""
    def __init__(self, frames, scores):
        self.frames = frames
        self.quotes, self.index = {}, {}
        self.utility, self.before, self.trace, self.events = [], [], [], {}
        self.new = []
        self.signals = {}
        pool = ()
        claims = []
        for i, frame in enumerate(frames):
            self.before.append(pool)
            self.new.append([])
            for row in frame["candidates"]:
                q = Quote(**row)
                self.quotes[q.dia_id] = q
                self.index[q.dia_id] = i
                self.new[i].append(q.dia_id)
            claims = [terms(t) for t in frame.get("active_claims", frame["claims"])]
            weights = {}
            for k,q in self.quotes.items():
                # Bounded value prevents globally inflated logits dominating the budget.
                d = detail(q.text, claims)
                score = scores[k]
                if frame.get("residual_v2") and d >= .4 and -.6 < score <= 0:
                    # Permit borderline quotes with uncovered dates/quantities/negations.
                    from .residual_v2 import missing_marker
                    if missing_marker(q.text, claims):
                        score += .6
                if frame.get("residual_v2") and self.index[k] == i:
                    self.signals[k] = dict(novelty=d, marker_bonus=score-scores[k], adjusted_score=score)
                weights[k] = max(0., math.tanh(score/2)) * (.25+.75*d) * math.sqrt(q.cost/30)
            self.utility.append(weights)
            pool = self.advance(pool, i, log=True)
            self.trace.append(pool)
        self.final = pool
        self.cache = {}

    def size(self, pool):
        return sum(self.quotes[k].cost for k in pool)

    def advance(self, pool, i, force=None, log=False):
        frame, u = self.frames[i], self.utility[i]
        cap = frame["cap"]
        live = set(pool).difference(frame["removed"])
        def order(k):
            return (u[k]/self.quotes[k].cost, u[k], k)
        used = self.size(live)
        for k in sorted(live, key=order):
            if used <= cap:
                break
            live.remove(k)
            used -= self.quotes[k].cost
        # Forced quote is protected only for the current frame, as in legacy replay.
        frozen = force[0] if force and force[1] else None
        for k in self.new[i]:
            if k in frame["removed"]:
                continue
            forced = force and k == force[0]
            if forced and not force[1]:
                continue
            cost = self.quotes[k].cost
            if cost > cap:
                continue
            victims = []
            need = used + cost - cap
            if need > 0 and (forced or u[k] > 0):
                for v in sorted(live, key=order):
                    if v == frozen:
                        continue
                    victims.append(v)
                    need -= self.quotes[v].cost
                    if need <= 0:
                        break
            loss = sum(u[v] for v in victims)
            accept = need <= 0 and (bool(forced) or u[k] > loss)
            if log:
                self.events[k] = dict(utility=u[k], displaced_value=loss, competitors=victims,
                                      accepted=accept, margin=u[k]-loss, **self.signals.get(k, {}))
            if accept:
                live.difference_update(victims)
                live.add(k)
                used += cost - self.size(victims)
        if used > cap:
            raise RuntimeError("Quote budget exceeded")
        return tuple(sorted(live))

    def alternatives(self, k):
        if k not in self.cache:
            i = self.index[k]
            result = []
            for keep in (False, True):
                local = pool = self.advance(self.before[i], i, (k, keep))
                for t in range(i+1, len(self.frames)):
                    if pool == self.trace[t-1]:
                        pool = self.final
                        break
                    pool = self.advance(pool, t)
                result.append((set(local), set(pool)))
            self.cache[k] = result
        return self.cache[k]

    def records(self, pool):
        return [self.quotes[k] for k in sorted(pool)]

    def plan(self, questions, cfg, seed):
        labels = {k for a in questions for k in a["evidence_ids"]}
        rng = Random(seed)
        keys = list(self.quotes)
        rng.shuffle(keys)
        groups = [[], []]
        target = cfg["pairs_per_conversation"]
        # Try actual survivors and near-boundary challengers first, both classes.
        keys.sort(key=lambda k: not self.events[k]["competitors"])
        for k in keys:
            (a,x),(b,y) = self.alternatives(k)
            if x == y:
                continue
            group = int(not bool((x ^ y) & labels))
            groups[group].append(k)
            if min(map(len,groups)) >= math.ceil(target/2):
                break
        n = math.ceil(target/2)
        selected = (groups[0][:n]+groups[1]+groups[0][n:])[:target]
        budget = cfg["qa_pairs_per_conversation"]
        priority = groups[0][:min(len(selected), n, math.ceil(.75*budget))]
        rest = [k for k in selected if k not in priority]
        rng.shuffle(rest)
        probe = set((priority+rest)[:budget])
        rng.shuffle(selected)
        return [(self.index[k],self.quotes[k], k in probe) for k in selected]

    def reward(self, bank, decision, questions, cfg, read, seed):
        i,q,ask = decision
        k = q.dia_id
        (a,x),(b,y) = self.alternatives(k)
        changed = x ^ y
        labels = {s for z in questions for s in z["evidence_ids"]}
        core = [terms(row["fact_text"]) for row in bank.records.values()]
        def value(v):
            quote = self.quotes[v]
            return detail(quote.text, core) * (1. if v in labels else .1)
        # Score only surviving incremental details, subtract displaced terminal evidence.
        gain = sum(value(v) for v in sorted(y-x))
        loss = sum(value(v) for v in sorted(x-y))
        cap = max(1,self.frames[-1]["cap"])
        pressure = max(self.size(x),self.size(y))/cap
        delta_tokens = self.size(y)-self.size(x)
        probe, future = None, 0.
        if ask and changed and questions:
            relevant = [z for z in questions if changed.intersection(z["evidence_ids"])]
            question = Random(seed).choice(relevant or questions)
            left,right = [read(question,_read_bank(bank,self.records(pool))) for pool in (x,y)]
            future = right["answer_f1"]-left["answer_f1"]
            probe = dict(qa_sign=question["qa_sign"],targeted=bool(relevant),discard=left,keep=right)
        parts = dict(recovery=cfg["recovery_weight"]*(gain-loss), future=cfg["future_weight"]*future,
                     cost=-cfg["cost_weight"]*delta_tokens/cap*pressure**cfg["pressure_exponent"])
        if cfg.get("residual_v2"):
            parts.update(citation=0., context=0., cross=0.)
            if probe:
                gold = set(question["evidence_ids"])
                def coverage(row):
                    return len(gold.intersection(row["context_evidence_ids"])) / max(1,len(gold))
                a_cov, b_cov = coverage(left), coverage(right)
                parts["citation"] = cfg["citation_weight"]*(right["citation_f1"]-left["citation_f1"])
                parts["context"] = cfg["context_weight"]*(b_cov-a_cov)
                if len({x.split(":")[0] for x in gold}) > 1:
                    parts["cross"] = cfg["cross_weight"]*(int(b_cov==1)-int(a_cov==1))
        delta = sum(parts.values())
        rel = local_branch_advantages([0.,delta],["DISCARD","KEEP"],weight=0.,value_scale=1.,
                                       std_floor=cfg["reward_std_floor"],clip=2.)
        return dict(dia_id=k,session_id=q.session_id,text=q.text,quote_tokens=q.cost,
                    local_lost=sorted(a-b),local_gained=sorted(b-a),token_delta=delta_tokens,
                    terminal_gained=sorted(y-x),terminal_lost=sorted(x-y),pressure=pressure,
                    competition=self.events[k],retained_gain=gain,replacement_loss=loss,
                    recovered=gain-loss,probe=probe,qa_requested=ask,f1_delta=future,
                    components=parts,reward_delta=delta,advantages=[v["advantage"] for v in rel])


def link_candidates(question, ranked, records, limit=30):
    """Protect the ten strongest seeds. Reserve up to six candidate slots for links."""
    def ids(row):
        return {s["dia_id"] for s in row["sources"]}
    def sessions(row):
        return {s["session_id"] for s in row["sources"] if s.get("session_id") is not None}
    def tokens(row):
        return terms(row["fact_text"]) | frozenset(t for s in row["sources"]
            for t in re.findall(r"\d+",str(s.get("session_time",""))))
    def quote(row):
        return "-qd" in row["memory_id"]
    records = list(records)
    query = terms(question)
    seeds = ranked[:10]
    head = list(ranked[:min(30,limit)])
    existing = {r["memory_id"] for r in head}
    freq = Counter(t for r in records for t in tokens(r))
    links = []
    anchors = [(ids(s),sessions(s),tokens(s),quote(s)) for s in seeds]
    for r in records:
        if r["memory_id"] in existing:
            continue
        keys, dates, ts = ids(r),sessions(r),tokens(r)
        match = ts & query
        best = 0.
        for src,when,features,is_quote in anchors:
            common = features & ts
            bridge = sum(math.log((1+len(records))/(1+freq[t])) for t in sorted(common))
            if src & keys and is_quote != quote(r):
                best = max(best, 3.+len(match))
            elif match and len(common)>=2 and dates and when and dates.isdisjoint(when):
                best = max(best, len(match)+.35*bridge)
        if best:
            links.append((-best,r["memory_id"],r))
    counts = Counter(k for row in head for k in ids(row))
    slots = list(range(len(head)-1,9,-1))
    added = 0
    for _,_,row in sorted(links):
        if added >= 6:
            break
        if len(head)<limit:
            head.append(row)
        else:
            slot = next((i for i in slots if all(counts[k]>1 for k in ids(head[i]))
                         and len(tokens(head[i]) & query) <= len(tokens(row) & query)), None)
            if slot is None:
                continue
            counts.subtract(ids(head[slot]))
            slots.remove(slot)
            head[slot] = row
        counts.update(ids(row))
        added += 1
    selected = {r["memory_id"] for r in head}
    return head+[r for r in ranked if r["memory_id"] not in selected]
