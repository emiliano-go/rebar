"""Read-only diagnostics for the grounded document-answer funnel.

This module mirrors the gates in ``organ.grounded.choose`` but does not decide
or alter an answer.  Callers pass the same quote spans, reader, ranker, and
verifier used by the real path, plus an optional predicate marking gold
sentences, so a measurement can report where evidence leaves the pipeline:
pool -> shortlist/read -> reader margin -> verifier feature -> probability
gate -> conflict decision -> selected sentence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

from organ.grounded import choose
from organ.grounded.quote import spans


@dataclass
class FunnelTrace:
    question: str
    pool_size: int
    shortlist_size: int
    read_size: int
    gold_indices: tuple[int, ...]
    gold_shortlist: tuple[int, ...]
    gold_read: tuple[int, ...]
    gold_reader: tuple[int, ...]
    gold_probability: dict[int, float]
    gold_verifier: dict[int, float]
    probability_candidates: tuple[int, ...]
    selected: tuple[int, ...]
    conflict: dict
    verdict: str

    def to_dict(self) -> dict:
        return asdict(self)


def _gold_indices(sentences: list[str],
                  is_gold: Callable[[str], bool] | None) -> tuple[int, ...]:
    if is_gold is None:
        return ()
    return tuple(i for i, sentence in enumerate(sentences) if is_gold(sentence))


def _verifier_scores(question: str, verifier, sentences: list[str]) -> list[float]:
    if not sentences:
        return []
    return [float(x) for x in verifier(question, sentences)]


def trace_chooser(question: str, docs: list[str], reader, ranker, verifier, *,
                  is_gold: Callable[[str], bool] | None = None,
                  weights: dict | None = None) -> FunnelTrace:
    """Trace one question through the grounded chooser without answering it."""
    pool = spans(docs)
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    policy = choose.resolve_policy(weights)

    rows = choose.features(question, docs, pool, reader, ranker, verifier)
    probabilities = [choose.probability(row, policy["weights"]) for row in rows]
    gold = _gold_indices(sentences, is_gold)
    gold_set = set(gold)

    short = choose.shortlist(question, sentences)
    ranked = dict(zip(short, (float(x) for x in ranker(
        question, [sentences[i] for i in short]))))
    read = sorted(short, key=lambda i: -ranked[i])[:choose.READ]
    read_set = set(read)

    gold_probability = {i: probabilities[i] for i in gold}
    gold_verifier = dict(zip(
        gold, _verifier_scores(question, verifier, [sentences[i] for i in gold])))

    selected, conflict = choose.select_candidates(
        question, rows, sentences, policy, verifier=verifier)

    if not selected:
        verdict = "declined"
    elif is_gold is None:
        verdict = "answered"
    elif selected and all(i in gold_set for i in selected):
        verdict = "right"
    elif any(i in gold_set for i in selected):
        verdict = "mixed"
    else:
        verdict = "wrong"

    return FunnelTrace(
        question=question,
        pool_size=len(pool),
        shortlist_size=len(short),
        read_size=len(read),
        gold_indices=gold,
        gold_shortlist=tuple(i for i in gold if i in set(short)),
        gold_read=tuple(i for i in gold if i in read_set),
        gold_reader=tuple(i for i in gold if rows[i][0] > -0.5),
        gold_probability=gold_probability,
        gold_verifier=gold_verifier,
        probability_candidates=tuple(conflict.get("probability_candidates") or ()),
        selected=tuple(selected),
        conflict=conflict,
        verdict=verdict,
    )
