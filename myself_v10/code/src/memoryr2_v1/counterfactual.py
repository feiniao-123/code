"""Counterfactual value learning. No questions are used by online memory operations."""
import re
from collections import defaultdict

from .competition import terms, detail
from .duo import squash


def symmetric(gaps, flip):
    """Matcher logits, forward B-A logit, reverse B-A logit. Positive means take new."""
    coverage = squash(gaps[0]/6) - sum(squash(x/6) for x in gaps[1:-2])/(len(gaps)-3)
    # Cancel additive position offsets before applying the nonlinear bound.
    preference = (gaps[-2]-gaps[-1]) * (-.5 if flip else .5)
    return coverage + 2*squash(preference/6)


def keep_value(gaps, flip=None):
    return 2*squash(gaps[0]/6)


# Do not infer redundancy by stitching tokens from unrelated core records.
# A sign change alone is insufficient evidence of absorption.
_SENSITIVE = re.compile(
    r"\b(no|not|never|without|unless|only|before|after|if|until|formerly|used to|"
    r"now|today|tomorrow|yesterday|last|next|ago|since|instead|cannot|then|"
    r"previously|stopped|changed|because|except|once|later|earlier|still)\b|n['’]t\b|\d", re.I)


def witness(quote, claims):
    speaker, sep, body = quote.partition(": ")
    if not sep or _SENSITIVE.search(body) or "?" in body:
        return None
    tokens = terms(body)
    if len(tokens) < 2:
        return None
    for claim in claims:
        if _SENSITIVE.search(claim) or not claim.casefold().startswith(speaker.casefold()+" "):
            continue
        if tokens <= terms(claim):
            # Require the same word order; token sets alone lose who did what.
            seq = [w for w in re.findall(r"[\w]+",body.casefold()) if w in tokens]
            support = [w for w in re.findall(r"[\w]+",claim.casefold()) if w in tokens]
            if seq == support:
                return claim
    return None


def reconsider(game, live, frame, refreshed, pending):
    """Forget only when a new core fact persists over two successive sessions."""
    for k in sorted(live):
        event = game.events[k]
        gap = game.cover[k]
        prior = event.get("current_gap",event["matcher_gap"])
        event["current_gap"] = gap
        # Soft forgetting only affects replacement order. Recompute from admission
        # on every session so a later loss of support restores the original priority.
        initial=event["initial_novelty"]
        current=detail(game.quotes[k].text,[terms(c) for c in frame["active_claims"]])
        event["forget_factor"]=1-max(0.,initial-current) if gap<event["matcher_gap"] else 1.
        if event["forget_factor"]<1:
            event["soft_sessions"]=event.get("soft_sessions",0)+1
        if gap > 0:
            pending.pop(k,None)
            continue
        proof = pending.get(k)
        if proof is not None:
            if proof in frame["active_claims"]:
                live.remove(k)
                event.update(forgotten_at=frame["session_id"],covered_by=proof)
                game.forgotten[k] = game.prompts[k], gap
            pending.pop(k,None)
        elif k in refreshed and prior > 0:
            proof = witness(game.quotes[k].text,frame["active_claims"])
            if proof and proof not in game.previous_claims:
                pending[k] = proof
                event["recheck_at"] = frame["session_id"]


def plan_probes(game, questions, budget, rng):
    """Pair distinct, side-specific questions. Spend spare probes on single deletions."""
    lookup = defaultdict(list)
    for question in questions:
        for k in sorted(set(question["evidence_ids"])):
            lookup[k].append(question)
    swaps = []
    for offer in game.offers:
        _, k, old, *_ = offer
        new_q = [q for q in lookup[k] if set(old).isdisjoint(q["evidence_ids"])]
        old_q = {q["qa_sign"]:q for x in old for q in lookup[x] if k not in q["evidence_ids"]}
        if not new_q or not old_q or game.contrast(offer) is None:
            continue
        new = rng.choice(new_q)
        other = [q for sign,q in old_q.items() if sign != new["qa_sign"]]
        if other:
            swaps.append((offer, [("new",new),("old",rng.choice(other))]))
    rng.shuffle(swaps)
    # Reserve up to four of the 24 question pairs for the marginal keep/drop objective.
    drops=[]
    for k in sorted(set(game.final).union(game.forgotten)):
        if not lookup[k] or any(k in f["removed"] for f in game.frames[game.index[k]:]):
            continue
        # A forgotten item can only be restored if no third item must be dropped.
        if k not in game.final and game.size(game.final)+game.quotes[k].cost>game.frames[-1]["cap"]:
            continue
        prompt,gap = game.forgotten.get(k,(game.prompts[k],game.cover[k]))
        offer=(game.index[k],k,[],[prompt],False,keep_value([gap]))
        drops.append((offer,[("retention",rng.choice(lookup[k]))]))
    rng.shuffle(drops)
    drops.sort(key=lambda item:item[0][1] not in game.forgotten)
    count=min(len(swaps),(budget-min(budget//6,len(drops)))//2)
    return swaps[:count]+drops[:budget-2*count]


def intervention(game, offer):
    if offer[2]:
        return game.contrast(offer)
    k=offer[1]
    base=set(game.final)-{k}
    if game.size(base|{k})>game.frames[-1]["cap"]:
        raise ValueError("Unmatched deletion background")
    return game.records(base),game.records(base|{k})


def evaluate_offer(game, offer, tasks, read, reward):
    left,right = intervention(game,offer)
    probes=[]
    for side,q in tasks:
        x,y = read(q,left),read(q,right)
        parts=reward(q,x,y)
        probes.append(dict(side=side,qa_sign=q["qa_sign"],left=x,right=y,
                           components=parts,delta=sum(parts.values())))
    if offer[2]:
        if [r["side"] for r in probes]!=["new","old"] or probes[0]["qa_sign"]==probes[1]["qa_sign"]:
            raise ValueError("Two distinct question sources required")
        gain,loss=probes[0]["delta"],-probes[1]["delta"]
        return dict(kind="swap",probes=probes,new_gain=gain,old_loss=loss,reward_delta=gain-loss)
    return dict(kind="keep",probes=probes,reward_delta=probes[0]["delta"])
