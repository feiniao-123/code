"""Training-only prediction probes. Never place the held-out utterance in a role prompt."""
from __future__ import annotations

from collections import Counter
import math
import re
from dataclasses import dataclass, field

from .memory import QUERY_STOP_WORDS

WORD = re.compile(r"\b[\w'-]+\b")
STOP = QUERY_STOP_WORDS | set("""
me my we us our yours they their them your she he his her hers its myself this
there here have has had been did does would could should can will just about
really very some from with like what when where why how good great thanks thank
you too also still want going much sounds know said nice happy hope more
amazing awesome cool love lately something anything things keep last time
they're you're i've it's that's don't can't won't didn't i'm we're
""".split())


def terms(text):
    words = WORD.findall(text.replace("’", "'"))
    return {w.casefold() for w in words if (len(w) >= 4 or w.isdigit() or (len(w) >= 2 and w.istitle()))
            and w.casefold() not in STOP and "'" not in w}


def training_idf(samples):
    """Compute document frequencies from training chunks only."""
    counts = Counter()
    total = 0
    for sample in samples:
        for chunk in sample["chunks"]:
            document = set()
            for turn in chunk["turns"]:
                if turn.get("split") != "train":
                    raise ValueError("IDF requires training data only")
                document.update(terms(turn["text"]))
            counts.update(document)
            total += 1
    return {w: math.log((1 + total) / (1 + n)) + 1 for w, n in counts.items()}


@dataclass
class FutureProbe:
    policy: object
    chunk_sign: int
    source_terms: dict
    speaker: str
    targets: list
    mask: list
    limit: int
    cache: dict = field(default_factory=dict)

    def score(self, bank):
        # Select memories by the present dialogue only. No target-dependent retrieval.
        ranked = []
        for record in bank.records.values():
            text = record["fact_text"]
            overlap = math.fsum(self.source_terms.get(w, 0.0) for w in terms(text))
            if overlap:
                ranked.append((-overlap, record["memory_id"], text))
        texts = tuple(text for _, _, text in sorted(ranked)[:4])
        if texts not in self.cache:
            tokenizer = self.policy.tokenizer
            suffix = tokenizer.encode(f"\nNext utterance by {self.speaker}:\n", add_special_tokens=False)
            header = tokenizer.encode("Conversation memories:\n", add_special_tokens=False)
            available = self.limit - len(header) - len(suffix)
            if available <= 0:
                raise ValueError("Future prediction prompt limit too small")
            ids = tokenizer.encode("\n".join(texts), add_special_tokens=False)[:available]
            value = self.policy.future_logprob(header + ids + suffix, self.targets, self.mask)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite frozen Qwen future score")
            self.cache[texts] = value
        return self.cache[texts]

    def gain(self, bank, before):
        return math.tanh(self.score(bank) - before)


def make_probe(policy, chunk, later, settings, *, idf=None, epoch=1):
    if not settings.get("weight", 0) or not later:
        return None
    idf = idf or {}
    source = set()
    speakers = set()
    for turn in chunk["turns"]:
        if turn.get("split") != "train":
            raise ValueError("Expected a training chunk")
        source.update(terms(turn["text"]))
        speakers.update(terms(turn.get("speaker", "")))
    source -= speakers
    weights = {w: idf.get(w, 1.0) * (1.5 if w.isdigit() else 1.0) for w in source}
    options = []
    for future in later:
        if future["chunk_sign"] <= chunk["chunk_sign"]:
            raise ValueError("Prediction targets must be strictly later chunks")
        for turn in future["turns"]:
            if turn.get("split") != "train":
                raise ValueError("Future supervision requires the training split")
            text = turn["text"]
            overlap = source & terms(text)
            if overlap:
                options.append((math.fsum(weights[w] for w in overlap), future["chunk_sign"], turn))
    options.sort(key=lambda x: -x[0])
    if not options:
        return None
    # Rotate among strong matches only. Truncated targets can still fall through.
    k = min(3, sum(score >= options[0][0] * 0.7 for score, _, _ in options))
    offset = (epoch - 1) % k
    for _, sign, turn in options[offset:k] + options[:offset] + options[k:]:
        text = turn["text"]
        encoded = policy.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                   truncation=True, max_length=settings["target_tokens"])
        spans = [(m.start(), m.end()) for m in WORD.finditer(text) if m.group().casefold() in source]
        mask = [any(i < end and j > start for start, end in spans)
                for i, j in encoded["offset_mapping"]]
        if any(mask):
            return FutureProbe(policy, sign, weights, turn.get("speaker", ""), encoded["input_ids"], mask,
                               settings["prompt_tokens"])
    return None
