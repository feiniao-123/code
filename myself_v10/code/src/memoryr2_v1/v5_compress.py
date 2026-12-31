"""V5-A. Extract a contiguous span using only the current write-time core."""
import math
import re

from .duo import match_prompt, nearby
from .fidelity import NEGATION, NUMBER_PATTERN, NAME, NON_NAMES
from .retention import words

# Cut only at sentence boundaries. Never join disjoint clauses into a synthetic claim.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_LINK = re.compile(
    r"^(?:it|its|they|them|this|these|those|that|he|she|his|her|their|we|so|then|"
    r"but|and|also|instead|actually|however|because|which|there|yes|no|yep)\b", re.I)
_GUARD = re.compile(
    r"\b(?:if|unless|instead|before|after|only|except|until|since|because|although|"
    r"last|next|later|first|previously|formerly|yet|still|now|ago|today|tonight|"
    r"tomorrow|yesterday|used to|stopped|changed|actually|rather|but|always)\b", re.I)
_CHAT = re.compile(
    r"(?:hey|hi|hello)(?:,? there)?|(?:wow|cool|awesome|nice|sure|thanks|thank you)"
    r"(?: so much)?|(?:that['’]s |sounds )(?:great|cool|awesome|amazing|lovely|fun)"
    r"|(?:how (?:are you|have you been)|what['’]s up|good to see you|take care|bye)"
    r"|(?:how|what) about you|how are you|see you later|talk soon|good morning|nice to hear from you", re.I)


def parts(text):
    speaker, sep, body = text.partition(": ")
    if not sep or not speaker or re.search(r"\b(?:Dr|Mrs?|Ms|Prof|St|Jr|[A-Z])\. ", body):
        return speaker, [body]
    return speaker, _BOUNDARY.split(body)


def _chat(s):
    return bool(_CHAT.fullmatch(s.strip(" .!?")))


def _guarded(s):
    return bool(NEGATION.search(s) or NUMBER_PATTERN.search(s) or _GUARD.search(s)
                or any(n.casefold() not in NON_NAMES for n in NAME.findall(s)))


def _covered(speaker, s, claims):
    # Only a single same-speaker claim can support a redundancy decision.
    terms = words(s)
    return bool(len(terms) >= 2 and any(
        c.casefold().startswith(speaker.casefold()+" ") and
        len(terms & words(c)) / len(terms) >= .5 for c in claims))


def _labels(key, pieces, margins):
    labels = []
    strong = any(margins.get((key, i), 0) >= 3 for i in range(len(pieces)))
    for i, (s, chat, covered) in enumerate(pieces):
        gap = margins.get((key, i))
        if chat:
            label = "chat"
        elif gap is None or _guarded(s):
            label = "keep"
        elif covered and gap <= 0:
            label = "covered"
        elif strong and gap <= -4:
            label = "relative_low"
        elif gap <= -3 and ("?" in s or re.search(
                r"^(?:sounds|looks|that['’]s|it['’]s|what a|hope you|glad|congrats|wow|cool|nice)\b", s, re.I)):
            label = "low_detail"
        else:
            label = "keep"
        labels.append(label)
    return labels


def compress(frames, count, score):
    """score is sharded Matcher inference. All candidates keep their original source ID."""
    jobs, groups = {}, {}
    for f in frames:
        claims = f["active_claims"]
        for row in f["candidates"]:
            key = row["dia_id"]
            speaker, sentences = parts(row["text"])
            if len(sentences) < 2 or len(sentences) > 10:
                continue
            pieces = []
            for i, sentence in enumerate(sentences):
                chat = _chat(sentence)
                covered = not chat and not _guarded(sentence) and _covered(speaker, sentence, claims)
                pieces.append((sentence, chat, covered))
                if not chat and not _guarded(sentence):
                    text = speaker + ": " + sentence
                    jobs[key, i] = match_prompt(nearby(claims, [text]), text)
            groups[key] = (speaker, pieces)
    margins = score("matcher", jobs) if jobs else {}
    if margins.keys() != jobs.keys() or not all(math.isfinite(x) for x in margins.values()):
        raise ValueError("Incomplete sentence scoring")
    result, trace = [], []
    for f in frames:
        candidates = []
        for row in f["candidates"]:
            key = row["dia_id"]
            source = row["text"]
            updated = row
            log = dict(dia_id=key, session=f["session_id"], original=source,
                       original_tokens=row["cost"], reason="whole", start=0, end=len(source))
            if key in groups:
                speaker, pieces = groups[key]
                # Protected sentences and uncertain matches are mandatory. Trim only edges.
                labels = _labels(key, pieces, margins)
                keep = [i for i,label in enumerate(labels) if label=="keep"]
                log.update(labels=labels, sentence_gaps=[margins.get((key,i)) for i in range(len(pieces))])
                if keep and any(margins.get((key,i), 1) > 0 for i in keep):
                    lo, hi = keep[0], keep[-1]
                    # Keep antecedents and attached explanations even if otherwise redundant.
                    while lo and _LINK.search(pieces[lo][0]) and labels[lo-1] != "chat":
                        lo -= 1
                    while hi+1 < len(pieces) and _LINK.search(pieces[hi+1][0]) and labels[hi+1]!="chat":
                        hi += 1
                    prefix = speaker+": "
                    bounds = list(_BOUNDARY.finditer(source[len(prefix):]))
                    start = len(prefix) + (bounds[lo-1].end() if lo else 0)
                    end = len(prefix)+bounds[hi].start() if hi < len(bounds) else len(source)
                    text = prefix+source[start:end]
                    if (lo or hi+1<len(pieces)) and len(words(source[start:end])) >= 2:
                        cost = count(text)
                        if 0 < cost < row["cost"]:
                            updated = dict(row, text=text, cost=cost,
                                           priority=row["priority"]*row["cost"]/cost)
                            log.update(reason="sentence" if lo==hi else "span", start=start, end=end)
            log.update(text=updated["text"], tokens=updated["cost"], saved=row["cost"]-updated["cost"])
            trace.append(log)
            candidates.append(updated)
        result.append(dict(f, candidates=candidates))
    return result, trace
