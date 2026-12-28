"""Which sentences answer a question. It returns sentence numbers and nothing else.

A funnel: code shortlists, the ranker orders, the extractive reader reads the best few with the
sentences before them (so "It leaves at 10:30" keeps its subject). Features are those two scores
and whether the sentence holds the kind of thing asked for. A small logistic combiner, fitted by
organ/grounded/calibrate.py and stored beside this file, decides.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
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


SHORTLIST, READ = 48, 10   # sentences the ranker sees, and the ones the reader then reads
WINDOW = 3                 # sentences before a candidate that are read with it
# A reworded question shares no words with its sentence, so the reader often finds nothing there.
# Then a sentence the ranker puts far ahead of every other, and the checker agrees on, is quoted.
# Both set on dev questions as the loosest values adding no wrong quote there.
FAR_AHEAD, AGREED = 8.0, 5.0      # ranker logits over the runner-up, checker score


def far_ahead(rows: list[list[float]]) -> int | None:
    """The sentence the ranker puts FAR_AHEAD of all others, if there is one."""
    order = sorted(range(len(rows)), key=lambda i: -rows[i][1])
    if len(order) > 1 and 4 * (rows[order[0]][1] - rows[order[1]][1]) >= FAR_AHEAD:
        return order[0]
    return None


def shortlist(question: str, sentences: list[str], keep: int = SHORTLIST) -> list[int]:
    """The `keep` sentences sharing the rarest words with the question (BM25-style). Code, so
    that the ranker's time does not grow with the number of passages."""
    if len(sentences) <= keep:
        return list(range(len(sentences)))
    bags = [Counter(w[:6] for w in re.findall(r"\w+", s.lower())) for s in sentences]
    words = {w[:6] for w in re.findall(r"\w+", question.lower())}
    mean = sum(sum(b.values()) for b in bags) / len(bags)
    idf = {w: math.log(1 + len(bags) / (1 + sum(w in b for b in bags))) for w in words}

    def score(b):
        size = 0.25 + 0.75 * sum(b.values()) / mean
        return sum(idf[w] * b[w] * 2.2 / (b[w] + 1.2 * size) for w in words if w in b)
    return sorted(range(len(bags)), key=lambda i: -score(bags[i]))[:keep]


def features(question: str, docs: list[str], pool, reader, ranker) -> list[list[float]]:
    """One row per sentence of `pool`. Sentences the funnel dropped get the lowest scores."""
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    short = shortlist(question, sentences)
    ranked = dict(zip(short, (float(x) for x in ranker(question, [sentences[i] for i in short]))))
    read = sorted(short, key=lambda i: -ranked[i])[:READ]
    # each candidate with the sentences before it; windows that touch become one passage, so a
    # short document is read whole and a long one only around its candidates
    regions: list[list[int]] = []   # [first sentence, last sentence], in order
    for i in sorted(read):
        j = i
        while j > 0 and i - j < WINDOW and pool[j - 1].src == pool[i].src:
            j -= 1
        if regions and pool[regions[-1][0]].src == pool[i].src and j <= regions[-1][1] + 1:
            regions[-1][1] = i
        else:
            regions.append([j, i])
    texts = [docs[pool[a].src][pool[a].start:pool[b].start + pool[b].length] for a, b in regions]
    margins = {}
    for (a, b), found in zip(regions, reader.answer(question, texts)):
        if found is None:
            continue
        at = pool[a].start + found.start
        for i in range(a, b + 1):
            if pool[i].start <= at < pool[i].start + pool[i].length:
                margins[i] = min(found.margin, 12.0) / 4
    return [[margins.get(i, -0.5),
             max(min(ranked.get(i, -12.0), 8.0), -12.0) / 4,
             wanted(question, sentences[i]) if i in ranked else -1.0,
             1.0] for i in range(len(pool))]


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
        if not best:
            top = far_ahead(rows)
            if top is not None:
                sentence = docs[pool[top].src][pool[top].start:pool[top].start + pool[top].length]
                if float(verifier(question, [sentence])[0]) >= AGREED:
                    best = [(1.0, top)]
        return ",".join(str(i) for _, i in best) or "NONE"
    return select
