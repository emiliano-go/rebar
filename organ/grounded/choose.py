"""Which sentences answer a question. It returns sentence numbers and nothing else.

Each sentence gets features from the extractive reader reading the whole document (so "It leaves
at 10:30" keeps its subject), from the ranker,
and whether the sentence holds the kind of thing asked for. A small logistic combiner, fitted by
organ/grounded/calibrate.py and stored beside this file, decides.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

WEIGHTS = Path(__file__).with_name("weights.json")
# scripts/export_verifier_rust.py writes it: "does this sentence answer this question?"
VERIFIER = Path(__file__).resolve().parents[2] / "models_rust_new" / "verifier"
# what a question word asks for, and how that looks in a sentence
_WANTS = (
    ("money", r"\bhow much\b|\b(cost|price|fee|rent|total|deposit)\b|\bcu[aá]nto cuesta\b",
     r"[€$£]\s?\d|\d[\d.,]*\s?(euros?|dollars?|pounds?|€|\$)"),
    ("time", r"\bwhat time\b|\ba qu[eé] hora\b", r"\b\d{1,2}[:h]\d{2}\b|\b\d{1,2}\s?(am|pm)\b|\bnoon\b|\bmidnight\b"),
    ("count", r"\bhow many\b|\bcu[aá]nt[oa]s\b|\bgate\b|\bnumber\b", r"\b\d+\b|\b(one|two|three|four|five|six|seven|eight|nine|ten)\b"),
    ("date", r"\bwhen\b|\bwhat day\b|\bdate\b|\bcu[aá]ndo\b",
     r"\b\d{1,2}(:\d\d)?\b|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b"),
)


def wanted(question: str, sentence: str) -> float:
    """1 the sentence holds the kind asked for, -1 it does not, 0 no particular kind."""
    for _, asks, looks in _WANTS:
        if re.search(asks, question, re.I):
            return 1.0 if re.search(looks, sentence, re.I) else -1.0
    return 0.0


def features(question: str, docs: list[str], pool, reader, ranker) -> list[list[float]]:
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    whole = reader.answer(question, docs)
    ranked = ranker(question, sentences)
    rows = []
    for i, span in enumerate(pool):
        found = whole[span.src]
        here = found is not None and span.start <= found.start < span.start + span.length
        rows.append([
            min(found.margin, 12.0) / 4 if here else -0.5,
            max(min(float(ranked[i]), 8.0), -12.0) / 4,
            wanted(question, sentences[i]),
            1.0,
        ])
    return rows


def probability(row: list[float], weights: list[float]) -> float:
    return 1 / (1 + math.exp(-sum(a * b for a, b in zip(row, weights))))


def chooser(docs: list[str], pool, reader, ranker, verifier, weights=None):
    """A `select` for quote.answer."""
    stored = json.loads(WEIGHTS.read_text())
    weights = weights or stored["weights"]

    def select(question: str, _listing: str, _grammar: str) -> str:
        rows = features(question, docs, pool, reader, ranker)
        scored = sorted(((probability(r, weights), i) for i, r in enumerate(rows)), reverse=True)
        best = [(p, i) for p, i in scored[:2] if p >= stored["threshold"]]
        if len(best) == 2 and best[1][0] < best[0][0] - 0.15:   # a clearly weaker second adds noise
            best = best[:1]
        if best:   # looking similar is not enough: the sentence has to state what was asked
            stated = verifier(question, [docs[pool[i].src][pool[i].start:pool[i].start + pool[i].length]
                                         for _, i in best])
            best = [pair for pair, value in zip(best, stated) if value >= stored["verify"]]
        return ",".join(str(i) for _, i in best) or "NONE"
    return select
