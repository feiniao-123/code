"""Budgeted V8 interventions. Online selection has no access to questions or rewards."""
from collections import Counter, defaultdict
from functools import lru_cache
from random import Random
import re
from .competition import terms
from .counterfactual import keep_value
from .duo import SwapGame, nearby
from .fidelity import NON_NAMES, MONTH, NUMBER_PATTERN, NEGATION


@lru_cache(maxsize=32000)
def closest(claims, texts):
    return tuple(nearby(claims, texts, 5))


class Actions:
    """One optional override. All other proposals and decisions are recomputed."""
    def __init__(self, force=None):
        self.force = force
        self.hit = False
        self.rows = []
        self.reviewed = set()

    def context(self, game, claims, live, keys):
        texts = tuple(game.quotes[k].text for k in keys)
        options = tuple(game.quotes[k].text for k in sorted(live.difference(keys)))
        core = list(closest(tuple(claims), texts))
        # Do not include either alternative among the competing support records.
        supports = [t for t in closest(options, texts)
                    if any(len(terms(t) & terms(q)) >= 2 for q in texts)]
        return core + supports[:2]

    def choose(self, game, live, offer, kind):
        i, k, old, prompts, flip, value = offer
        key = (kind, i, k)
        take = value > 0
        if self.force and key == self.force[0]:
            if self.hit:
                raise ValueError("Duplicate intervention")
            self.hit = True
            take = self.force[1]
        if not self.force:
            base = live.difference([k], old)
            self.rows.append(dict(key=key, offer=offer, base=tuple(sorted(base)), take=take))
        return take

    def free(self, game, i, live, k):
        offer = (i,k,[],[game.prompts[k]],False,keep_value([game.cover[k]]))
        return self.choose(game,live,offer,"free")

    def review(self, game, i, live):
        # Limit churn. Test the most doubtful previously unreviewed incumbent once.
        eligible = live - self.reviewed
        if eligible:
            k = min(eligible, key=lambda x:(game.cover[x],x))
            self.reviewed.add(k)
            offer = (i,k,[],[game.prompts[k]],False,keep_value([game.cover[k]]))
            keep = self.choose(game,live,offer,"hold")
            game.events[k].update(review_session=game.frames[i]["session_id"],kept=keep)
            if not keep:
                live.remove(k)

def play(frames, score, force=None):
    decisions = Actions(force)
    game = SwapGame(frames, score, "v4", intervention=decisions)
    if force and not decisions.hit:
        raise RuntimeError("Unreproducible prefix")
    game.actions = decisions.rows
    return game


TIME = re.compile(r"\b(?:" + MONTH + r"(?: \d{1,2})?|(?:last|next|this) (?:week|month|year|summer|winter|spring|fall)|"
                  r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|yesterday|tomorrow|\d{4})\b", re.I)
PLACE = re.compile(r"\b(?:at|in|near|from|to)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)*)\b")
RELATION = re.compile(r"\b(?:sister|brother|mother|father|wife|husband|partner|coach|daughter|son|friend|mentor|cousin)\b",re.I)
CHANGE = re.compile(r"\b(?:instead|actually|changed|stopped|cancelled|canceled|formerly|correction|no longer)\b",re.I)
ENTITY = re.compile(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b")
SKIP = set("been really going got love good happy nice cool great awesome yeah thing things sounds hope thanks think said new actually last next this again here went still pretty want sure fun wait see meet don didn can aren doesn wasn isn into few those".split())


@lru_cache(maxsize=24000)
def atoms(text):
    """Weak probes: require an explicit value AND local anchor, never a bag of unrelated records."""
    who, sep, body = text.partition(": ")
    if not sep:
        who, _, body = text.partition(" ")
    result = set()
    for clause in re.split(r"(?<=[.!?;])\s+|\s+but\s+",body):
        if "?" in clause or re.search(r"\b(?:can['’]t|cannot|couldn['’]t) wait\b",clause,re.I):
            continue
        spans = []
        used = set()
        for category,pattern in (("time",TIME),("quantity",NUMBER_PATTERN),("location",PLACE),
                                 ("negation",NEGATION),("correction",CHANGE),("relation",RELATION),("entity",ENTITY)):
            for m in pattern.finditer(clause):
                n = 1 if category == "location" else 0
                value = m[n].lower()
                span = set(range(*m.span(n)))
                if used & span or (category == "entity" and (not m.start() or value in NON_NAMES)):
                    continue
                spans.append((category,value,m.start(n)))
                used |= span
        words = [(m.start(),m[0].lower()) for m in re.finditer(r"\b[A-Za-z]{3,}\b",clause)
                 if m.start() not in used and m[0].lower() in terms(clause)-SKIP]
        for dim,value,pos in spans:
            if not words:
                continue
            anchor = tuple(w for _,w in sorted(sorted(words,key=lambda x:abs(x[0]-pos))[:2]))
            polarity = bool(NEGATION.search(clause))
            result.add((dim,who.lower(),anchor,value,polarity))
    return frozenset(result)


class Evidence:
    """Reward-only index. Alternatives count once. Joint credit requires all annotated sources."""
    def __init__(self,game,questions):
        self.game = game
        self.features = {k:atoms(q.text) for k,q in game.quotes.items()}
        self.core = [set().union(*(atoms(t) for t in f["active_claims"])) for f in game.frames]
        self.links = {tuple(sorted(set(q["evidence_ids"]))) for q in questions
                      if len(set(q["evidence_ids"])) > 1 and set(q["evidence_ids"]) <= self.features.keys()}

    def features_at(self,i,ids):
        ids = set(ids)
        values = set().union(*(self.features[k] for k in ids)) - self.core[i]
        values.update(("dependency",pair) for pair in self.links if ids.issuperset(pair))
        return values

    def difference(self,i,left,right):
        a,b = self.features_at(i,left),self.features_at(i,right)
        gained,lost = b-a,a-b
        cost = self.game.size(right)-self.game.size(left)
        # No evidence is not a negative label. Charge length only on supported comparisons.
        supported = bool(gained or lost or any(self.features[k] for k in set(left)^set(right)))
        value = (len(gained)-len(lost))/max(2,len(gained)+len(lost))
        return dict(gain=dict(Counter(v[0] for v in gained)),loss=dict(Counter(v[0] for v in lost)),
                    token_delta=cost, supported=supported,
                    reward=value-(.06*max(-1,min(1,cost/64)) if supported else 0.))

    def diagnostics(self):
        g = self.game
        possible = self.features_at(-1,set(g.quotes)-{x for f in g.frames for x in f["removed"]})
        found = self.features_at(-1,g.final)
        return dict(total=len(possible), recovered=len(found & possible),
                    dimensions=dict(Counter(x[0] for x in possible)),
                    restored=dict(Counter(x[0] for x in found & possible)))


def sample(game,questions,limit,seed):
    # Stratify by action and outcome; alternate QA-backed and other decisions.
    rng = Random(seed)
    labeled = {k for q in questions for k in q["evidence_ids"]}
    groups = defaultdict(list)
    for row in game.actions:
        i,k,old,*_ = row["offer"]
        groups[row["key"][0],row["take"],bool(labeled.intersection([k]+old))].append(row)
    for pool in groups.values():
        rng.shuffle(pool)
    batch = []
    while any(groups.values()) and len(batch)<limit:
        keys = sorted(groups)
        rng.shuffle(keys)
        for key in keys:
            if groups[key] and len(batch)<limit:
                batch.append(groups[key].pop())
    return batch


def counterfactual(game,index,row,score,horizons):
    """Measure immediate exchange, then rerun the policy on both sides until the last horizon."""
    kind,i,k = row["key"]
    old = row["offer"][2]
    left,right = set(row["base"]) | set(old),set(row["base"]) | {k}
    now = index.difference(i,left,right)
    future = []
    end = min(len(game.frames),i+max(horizons)+1)
    if end>i+1:
        # The observed half is already the exact rollout of this deterministic policy.
        other = play(game.frames[:end],score,(row["key"],not row["take"]))
        if other.trace[:i]!=game.trace[:i]:
            raise RuntimeError("Intervention changed the past")
        a,b = (other,game) if row["take"] else (game,other)
        for h in horizons:
            if i+h>=end:
                continue
            x,y = a.trace[i+h],b.trace[i+h]
            future.append(dict(offset=h,left_only=sorted(set(x)-set(y)),right_only=sorted(set(y)-set(x)),
                               **index.difference(i+h,x,y)))
    return now,future


def rewards(now,future,qa,weight):
    # Include convergence (zero) in the denominator. Late decisions without a future stay local.
    immediate = now["reward"] + qa
    long = sum(r["reward"] for r in future)/len(future) if future else 0.
    return dict(A=immediate,B=immediate+weight*long,delayed=long)
