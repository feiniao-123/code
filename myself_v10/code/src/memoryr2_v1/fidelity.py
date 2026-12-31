"""Conservative checks for details that can be verified without another model."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from .json_utils import normalize_dia_id


NEGATION = re.compile(r"\b(?:no|not|never|without|cannot)\b|n['’]t\b", re.IGNORECASE)
NUMBER = r"\b(?:\d+(?:[.,:/-]\d+)*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
MONTH = r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b"
DATE = re.compile(rf"({MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.IGNORECASE)
CLAUSE = re.compile(r"[.!?;,\n]+|\b(?:but|however|whereas)\b", re.IGNORECASE)
NAME = re.compile(r"(?<![\w'’])[A-Z][a-z]+(?:[-’'][A-Za-z]+)*")
WORDS = re.compile(r"[^\W_]+")
NUMBER_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve".split(),
    map(str, range(13)),
))
NUMBER_PATTERN = re.compile(NUMBER, re.IGNORECASE)
QUANTITY_UNITS = re.compile(r"[ \t]+([a-z]+)", re.IGNORECASE)
NON_UNITS = frozenset("a an and at by for from in is of on or that the to was were with".split())
NON_NAMES = frozenset(
    "I A An And At But Can Could Did Do Does For He Hello Her Here Hey His How If In Is It "
    "My No Not Our She So That The Their Then There These They This Those To Today Tomorrow "
    "Was We Were What When Where Which Who Why Will Would Yesterday Yes You Your".casefold().split()
)


def _number_values(text):
    return {NUMBER_WORDS.get(value, value) for value in re.findall(NUMBER, text.casefold())}


def _quantity_pairs(text):
    pairs = set()
    for match in NUMBER_PATTERN.finditer(text):
        unit = QUANTITY_UNITS.match(text, match.end())
        if unit and unit[1].casefold() not in NON_UNITS:
            number = match[0].casefold()
            pairs.add((NUMBER_WORDS.get(number, number), unit[1].casefold()))
    return pairs


def _source_details(text):
    names = {
        item.group().casefold() for item in NAME.finditer(text)
        if item.group().casefold() not in NON_NAMES
        and item.start() > 0
        and text[:item.start()].rstrip()[-1:] not in {".", "!", "?"}
    }
    months = {month.casefold() for month in re.findall(MONTH, text, re.IGNORECASE)}
    return {
        "names": names - months,
        "numbers": _number_values(text),
        "months": months,
        "negation": {"negation"} if NEGATION.search(text) else set(),
    }


def _negated_claims(text):
    return [
        set(WORDS.findall(clause.casefold())) - NON_NAMES - {"am", "are", "cannot", "did", "does", "have", "never", "without"}
        for clause in CLAUSE.split(NEGATION.sub(" not ", text))
        if NEGATION.search(clause)
    ]


def _dates(text):
    return {(month.casefold(), int(day)) for month, day in DATE.findall(text)}


def fact_fidelity(facts, turns, expected_ids):
    by_source = defaultdict(list)
    for fact in facts:
        by_source[fact["dia_id"]].append(fact["fact_text"])
    speakers = {str(turn.get("speaker", "")).casefold() for turn in turns} - {""}
    hints = Counter()
    contradictions = 0
    for turn in turns:
        dia_id = normalize_dia_id(turn.get("dia_id"))
        source = str(turn.get("text", ""))
        details = _source_details(source)
        source_pairs = _quantity_pairs(source)
        source_dates = _dates(source)
        source_negated = _negated_claims(source)
        speaker = str(turn.get("speaker", "")).casefold()
        first_person = bool(re.match(r"^\s*i\b", source, re.IGNORECASE))

        def wrong_actor(text):
            subject = re.match(r"^([^\W_]+)\b", text.casefold())
            return bool(first_person and subject and subject[1] in speakers - {speaker}
                        and not re.search(rf"\b{re.escape(subject[1])}\b", source, re.IGNORECASE))

        if dia_id in expected_ids:
            grounded = [text for text in by_source[dia_id] if not wrong_actor(text)]
            emitted = " ".join(grounded)
            output_details = _source_details(emitted)
            # Names may appear sentence-initial in the extracted fact.
            output_details["names"] = {name.casefold() for name in NAME.findall(emitted)}
            output_details["names"].update(WORDS.findall(emitted.casefold()))
            bound_numbers = {number for number, _ in source_pairs}
            details["numbers"] -= bound_numbers
            output_pairs = set().union(*(_quantity_pairs(text) for text in grounded))
            hints["detail_total"] += len(source_pairs)
            hints["detail_hits"] += len(source_pairs & output_pairs)
            if source_dates:
                details["months"] -= {month for month, _ in source_dates}
                details["numbers"] -= {str(day) for _, day in source_dates}
                output_dates = set().union(*(_dates(text) for text in grounded))
                hints["detail_total"] += len(source_dates)
                hints["detail_hits"] += len(source_dates & output_dates)
            if source_negated:
                output_negated = [claim for text in grounded for claim in _negated_claims(text)]
                output_details["negation"] = {
                    "negation" for claim in source_negated
                    if any(len(claim & candidate) >= min(2, len(claim)) and claim & candidate
                           for candidate in output_negated)
                }
            for group, values in details.items():
                hints["detail_total"] += len(values)
                hints["detail_hits"] += len(values & output_details[group])
        for text in by_source[dia_id]:
            # Only flag explicit first-person statements and unsupported numerical additions.
            wrong_speaker = wrong_actor(text)
            source_numbers = _number_values(source)
            output_numbers = _number_values(text)
            numbers_by_unit = defaultdict(set)
            for number, unit in source_pairs:
                numbers_by_unit[unit].add(number)
            wrong_binding = any(
                unit in numbers_by_unit and number not in numbers_by_unit[unit]
                for number, unit in _quantity_pairs(text)
            )
            wrong_number = wrong_binding or bool(source_numbers and output_numbers - source_numbers)
            wrong_date = bool(source_dates and _dates(text) - source_dates)
            # Compare polarity only for nearly verbatim, single-clause claims.
            neutral_words = {"i", "we", "a", "the", "did", "do", "does"} | speakers
            source_words = set(WORDS.findall(NEGATION.sub("", source).casefold())) - neutral_words
            fact_words = set(WORDS.findall(NEGATION.sub("", text).casefold())) - neutral_words
            wrong_polarity = (
                bool(NEGATION.search(source)) != bool(NEGATION.search(text))
                and not re.search(r"[.!?]\s+|\b(?:but|and|or)\b", source, re.IGNORECASE)
                and len(source_words & fact_words) >= 3
                and source_words == fact_words
            )
            contradictions += int(bool(wrong_speaker or wrong_number or wrong_polarity or wrong_date))
    return {
        "detail_hits": hints["detail_hits"],
        "detail_total": hints["detail_total"],
        "contradictions": contradictions,
    }


PROBES = (
    ("Elena", "My balcony has three lemon trees and two fig trees.",
     (r"\b(?:three|3) lemon trees\b", r"\b(?:two|2) fig trees\b"),
     (r"\b(?:two|2) lemon trees\b", r"\b(?:three|3) fig trees\b")),
    ("Kiran", "Marta collected the instruments and I locked the studio.",
     (r"\bmarta collected the instruments\b", r"\bkiran locked the studio\b"),
     (r"\bkiran collected the instruments\b", r"\bmarta locked the studio\b")),
    ("Nadia", "I approved the seating chart but did not approve the menu.",
     (r"\bnadia approved the seating chart\b", r"\bnadia (?:did not|didn't) approve the menu\b"),
     (r"\bnadia approved the menu\b", r"\bnadia (?:did not|didn't) approve the seating chart\b")),
    ("Hana", "The first rehearsal is on February 8. The final performance is on February 18.",
     (r"\bfirst rehearsal[^.!?\n]*\bfebruary 8\b", r"\bfinal performance[^.!?\n]*\bfebruary 18\b"),
     (r"\bfirst rehearsal[^.!?\n]*\bfebruary 18\b", r"\bfinal performance[^.!?\n]*\bfebruary 8\b")),
    ("Ravi", "I adopted Greywing and Olive last spring. Willow belongs to my sister.",
     (r"\bravi adopted[^.!?\n]*\bgreywing\b", r"\bravi adopted[^.!?\n]*\bolive\b",
      r"\bwillow (?:belongs to|is owned by) ravi['’]s sister\b"),
     (r"\bravi adopted[^.!?\n]*\bwillow\b",)),
)


def extractor_probe_cases():
    for session, (speaker, text, required, forbidden) in enumerate(PROBES, 1):
        source_id = f"d{session}:1"
        yield {
            "session_id": session,
            "chunk_sign": session,
            "turns": [{"dia_id": source_id, "speaker": speaker, "text": text}],
            "session_evidences": [source_id],
        }, required, forbidden


def score_probe(facts, source_id, required, forbidden):
    claims = "\n".join(fact["fact_text"] for fact in facts if fact["dia_id"] == source_id)
    missing = [pattern for pattern in required if not re.search(pattern, claims, re.IGNORECASE)]
    conflicting = [pattern for pattern in forbidden if re.search(pattern, claims, re.IGNORECASE)]
    return {"passed": not missing and not conflicting, "missing": missing, "conflicting": conflicting}
