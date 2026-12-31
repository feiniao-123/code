"""V5-C. One question-driven follow-up, with a fixed final context budget."""
import re
from time import monotonic

from .memory import QUERY_STOP_WORDS
from .qa_reranker import apply_reranker, evidence_ids

_STOP = QUERY_STOP_WORDS | set("s can could should would may might her him his she he you your their more "
                               "else other different multiple all both list give name many any about "
                               "kind kinds type types around out up herself himself during into take place "
                               "some there then than were much being most own these those while such".split())
_MULTI = re.compile(r"\b(?:and|both|between|other|else|different|all|list|how many|multiple|various)\b", re.I)
_TIME = re.compile(r"\b(?:when|what (?:year|date|time|month|day)|how long|since when)\b", re.I)
_DATE = re.compile(r"\d|\b(?:yesterday|today|tomorrow|last|next|ago|since|month|year|week|"
                   r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|"
                   r"march|april|may|june|july|august|september|october|november|december)s?\b", re.I)
_WHY = re.compile(r"\b(?:why|reason|motivat\w*)\b", re.I)
_CAUSE = re.compile(r"\b(?:because|due to|as a result|reason|motivat\w*|so that|wanted|in order to)\b", re.I)


def _terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - _STOP


def _key(record):
    return record["memory_id"]


def _sessions(records):
    return {s["session_id"] for r in records for s in r["sources"] if s.get("session_id") is not None}


def _stem(word):
    if len(word)>4 and word.endswith("ies"):
        return word[:-3]+"y"
    return re.sub(r"(?<=\w{4})(?:ing|ed|s)$", "", word)


def _gap(question, head, first):
    query = _terms(question)
    text = " ".join(r["fact_text"] for r in head)
    names = {w.casefold() for w in re.findall(r"\b[A-Z]\w+", question)} & query
    covered = {_stem(t) for r in first for t in _terms(r["fact_text"])}
    missing = {t for t in query if _stem(t) not in covered}
    cues = []
    if _TIME.search(question) and not _DATE.search(text):
        cues.append("date duration")
    if _WHY.search(question) and not _CAUSE.search(text):
        cues.append("reason because")
    if _MULTI.search(question) and len(_sessions(head)) < 2:
        cues.append("additional events")
    # Keep entity anchors and one topic even when the only deficit is a relation.
    topics = [t for t in re.findall(r"[^\W_]+", question.casefold()) if t in query-names]
    focus = sorted(names | missing | set(topics[-2:])) + cues
    # Avoid an extra model call just for a lone weak lexical mismatch.
    trigger = cues or missing & names or any(t.isdigit() for t in missing) or (
        missing and (len(missing)>=2 or not (query-names-missing)))
    return missing, cues, " ".join(focus) if trigger and query else ""


def follow_up(question, memory, ordered, info, tokenizer, max_tokens, top_k, generate):
    """Only the raw question, the first ranking and the live bank are available."""
    started = monotonic()
    first = ordered[:top_k]
    chosen = set(info["reranker_selected_ids"])
    head = first[:len(chosen) or 3]
    missing, cues, query = _gap(question, head, first)
    trace = dict(query=query, missing=sorted(missing), cues=cues,
                 first_top_ids=list(map(_key, first)), first_pool=info["reranker_candidate_ids"],
                 first_pool_sources=info["reranker_candidate_evidence_ids"],
                 searched=False, pool=[], promoted=[], valid=None)
    result = ordered
    if query and len(first) == top_k and top_k > max(2,len(chosen)):
        trace["searched"] = True
        hits = memory.answer_context(query, None, method="hybrid")
        sessions = _sessions(head)
        known = {_key(r) for r in first}
        seen = {" ".join(r["fact_text"].casefold().split()) for r in first}
        pool = []
        for rank, r in enumerate(hits):
            text = r["fact_text"]
            norm = " ".join(text.casefold().split())
            if _key(r) in known or norm in seen:
                continue
            stems = {_stem(t) for t in _terms(text)}
            overlap = {t for t in _terms(question) if _stem(t) in stems}
            if not overlap:
                continue
            gain = len(overlap & missing)
            gain += int("date duration" in cues and bool(_DATE.search(text)))
            gain += int("reason because" in cues and bool(_CAUSE.search(text)))
            gain += int("additional events" in cues and bool(_sessions([r])-sessions))
            if gain:
                pool.append((-gain, rank, r))
                seen.add(norm)
        if pool:
            shortlist = [r for _,_,r in sorted(pool)[:12]]
            focus = question + "\nFind additional evidence for: " + query
            _, extra = apply_reranker(tokenizer, focus, shortlist, max_tokens, 2, generate, limit=12)
            trace.update(pool=extra["reranker_candidate_ids"], valid=extra["reranker_valid_selection"])
            info["reranker_seconds"] += extra["reranker_seconds"]
            visible = set(trace["pool"])
            info["reranker_candidate_ids"] = list(dict.fromkeys(trace["first_pool"]+trace["pool"]))
            info["reranker_candidate_evidence_ids"] = sorted(
                set(trace["first_pool_sources"]) | evidence_ids(r for r in shortlist if _key(r) in visible))
            # Protect explicit first-pass choices. Replace at most two fallback slots.
            anchor = max(2, len(chosen))
            trace["promoted"] = extra["reranker_selected_ids"][:max(0, top_k-anchor)]
            if trace["promoted"]:
                by_id = {_key(r):r for r in shortlist}
                result = (ordered[:anchor] + [by_id[k] for k in trace["promoted"]] +
                          [r for r in ordered[anchor:] if _key(r) not in trace["promoted"]])
    trace["seconds"] = monotonic()-started
    info.update(residual_read=trace, qa_reranker_candidate_method="hybrid_residual")
    return result
