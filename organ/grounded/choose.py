"""Which sentences answer a question. It returns sentence numbers and nothing else.

A funnel: code shortlists, the ranker orders, the extractive reader reads the best few with the
sentences before them (so "It leaves at 10:30" keeps its subject). Features are those two scores,
a learned answer-type match, verifier score, and bias. A small logistic combiner, fitted by
organ/grounded/calibrate.py and stored as a versioned model artifact, decides. The answer-type,
quantity, and conflict heads are small neural artifacts (organ/grounded/neural.py); this module
uses no regular expressions.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from organ.grounded.neural import (
    conflict_probability,
    number_tokens,
    numbers,
    question_kind,
    tokenize,
    wanted,
)
from organ.grounded.policy import (
    DEFAULT_CONFLICT_MARGIN,
    DEFAULT_CONFLICT_MATCH,
    FEATURES,
    load_policy,
)

# scripts/export_verifier_rust.py writes it: "does this sentence answer this question?"
VERIFIER = Path(__file__).resolve().parents[2] / "models_rust_new" / "verifier"

SHORTLIST, READ = 48, 32   # sentences the ranker sees, and the ones the reader then reads
WINDOW = 3                 # sentences on each side of a candidate that are read with it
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
    bags = [Counter(w[:6] for w in tokenize(s)) for s in sentences]
    words = {w[:6] for w in tokenize(question)}
    mean = sum(sum(b.values()) for b in bags) / len(bags)
    idf = {w: math.log(1 + len(bags) / (1 + sum(w in b for b in bags))) for w in words}

    def score(b):
        size = 0.25 + 0.75 * sum(b.values()) / mean
        return sum(idf[w] * b[w] * 2.2 / (b[w] + 1.2 * size) for w in words if w in b)
    return sorted(range(len(bags)), key=lambda i: -score(bags[i]))[:keep]


def features(question: str, docs: list[str], pool, reader, ranker,
             verifier=None, verifier_scores=None) -> list[list[float]]:
    """One row per sentence of `pool`. Sentences the funnel dropped get the lowest scores."""
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    short = list(range(len(sentences)))
    ranked = dict(zip(short, (float(x) for x in ranker(question, [sentences[i] for i in short]))))
    read = sorted(short, key=lambda i: -ranked[i])[:READ]
    # each candidate with the sentences before it; windows that touch become one passage, so a
    # short document is read whole and a long one only around its candidates
    regions: list[list[int]] = []   # [first sentence, last sentence], in order
    for i in sorted(read):
        j = i
        while j > 0 and i - j < WINDOW and pool[j - 1].src == pool[i].src:
            j -= 1
        k = i
        while k + 1 < len(pool) and k - i < WINDOW and pool[k + 1].src == pool[i].src:
            k += 1
        if regions and pool[regions[-1][0]].src == pool[i].src and j <= regions[-1][1] + 1:
            regions[-1][1] = max(regions[-1][1], k)
        else:
            regions.append([j, k])
    texts = [docs[pool[a].src][pool[a].start:pool[b].start + pool[b].length] for a, b in regions]
    margins = {}
    try:
        answers = reader.answer(question, texts, emit_best=True)
    except TypeError:              # simple/injected readers keep their two-argument API
        answers = reader.answer(question, texts)
    for (a, b), found in zip(regions, answers):
        if found is None:
            continue
        at = pool[a].start + found.start
        for i in range(a, b + 1):
            if pool[i].start <= at < pool[i].start + pool[i].length:
                margins[i] = max(-2.0, min(found.margin, 12.0)) / 4
    if verifier_scores is not None:
        stated = [float(x) for x in verifier_scores]
    elif verifier is not None:
        stated = [float(x) for x in verifier(question, sentences)]
    else:
        stated = [0.0] * len(sentences)
    if len(stated) != len(sentences):
        raise ValueError("verifier score count does not match sentence count")
    return [[margins.get(i, -0.5),
             max(min(ranked.get(i, -12.0), 8.0), -12.0) / 4,
             wanted(question, sentences[i]),
             1.0,
             max(-3.0, min(3.0, stated[i] / 4.0))]
            for i in range(len(pool))]


def probability(row: list[float], weights: list[float]) -> float:
    return 1 / (1 + math.exp(-sum(a * b for a, b in zip(row, weights))))


def resolve_policy(weights=None) -> dict:
    """Return a validated artifact policy or an injected policy dict."""
    if weights is None:
        return load_policy()
    if not isinstance(weights, dict) or "weights" not in weights or "threshold" not in weights:
        raise ValueError("grounded policy needs weights and threshold")
    vector = [float(x) for x in weights["weights"]]
    if len(vector) != len(FEATURES):
        raise ValueError(
            f"grounded policy needs {len(FEATURES)} weights, got {len(vector)}")
    margin = float(weights.get("conflict_margin", DEFAULT_CONFLICT_MARGIN))
    if not math.isfinite(margin) or margin < 0:
        raise ValueError(f"grounded policy conflict_margin invalid: {margin!r}")
    match = float(weights.get("conflict_match", DEFAULT_CONFLICT_MATCH))
    if not math.isfinite(match) or not 0.0 <= match <= 1.0:
        raise ValueError(f"grounded policy conflict_match invalid: {match!r}")
    return {"weights": vector, "threshold": float(weights["threshold"]),
            "conflict_margin": margin,
            "conflict_margin_source": "calibrated" if "conflict_margin" in weights else "default",
            "conflict_match": match,
            "conflict_match_source": "calibrated" if "conflict_match" in weights else "default",
            "features": tuple(FEATURES)}


def select_candidates(question: str, rows: list[list[float]], sentences: list[str],
                      policy: dict, *, verifier=None, verifier_scores=None):
    """Shared top-2/conflict/fallback selection used by chooser, funnel and calibrate."""
    weight_vector = policy["weights"]
    threshold = float(policy["threshold"])
    margin = float(policy.get("conflict_margin", DEFAULT_CONFLICT_MARGIN))
    match = float(policy.get("conflict_match", DEFAULT_CONFLICT_MATCH))
    scored = sorted(
        ((probability(r, weight_vector), i) for i, r in enumerate(rows)),
        key=lambda pair: -pair[0])
    ranked: list[tuple[float, int]] = []
    seen: set[str] = set()
    for p, i in scored:
        if p < threshold:
            break
        if sentences:
            key = " ".join(sentences[i].lower().split())
            if key in seen:
                continue
            seen.add(key)
        ranked.append((p, i))
        if len(ranked) == 2:
            break
    probability_candidates = tuple(i for _, i in ranked)
    if not ranked:
        top = far_ahead(rows)
        if top is not None:
            if verifier_scores is not None:
                value = float(verifier_scores[top])
            elif verifier is not None and sentences:
                value = float(verifier(question, [sentences[top]])[0])
            else:
                value = 0.0
            if value >= AGREED:
                return [top], {
                    "decision": "far_ahead",
                    "probability_candidates": (),
                    "tokens": (None, None),
                    "conflict_score": None,
                    "gap": None,
                    "conflict_margin": margin,
                }
        return [], {
            "decision": "none",
            "probability_candidates": (),
            "tokens": (None, None),
            "conflict_score": None,
            "gap": None,
            "conflict_margin": margin,
        }
    if len(ranked) == 1:
        index = ranked[0][1]
        return [index], {
            "decision": "single",
            "probability_candidates": probability_candidates,
            "tokens": (None, None),
            "conflict_score": None,
            "gap": None,
            "conflict_margin": margin,
        }
    (p1, i1), (p2, i2) = ranked
    gap = p1 - p2
    info = {
        "decision": "",
        "probability_candidates": probability_candidates,
        "tokens": (None, None),
        "conflict_score": None,
        "gap": gap,
        "conflict_margin": margin,
    }
    if sentences and question_kind(question) is not None:
        same = conflict_probability(question, sentences[i1], sentences[i2])
        info["conflict_score"] = same
        if same >= match:
            info["decision"] = "agree"
            return [i1, i2], info
        if gap >= margin:
            info["decision"] = "top_only_conflict"
            return [i1], info
        info["decision"] = "conflict_none"
        return [], info
    # Question type unavailable: fall through to the existing top-2 gap pruning.
    if gap > margin:
        info["decision"] = "top_only_gap"
        return [i1], info
    info["decision"] = "both_no_tokens"
    return [i1, i2], info


def chooser(docs: list[str], pool, reader, ranker, verifier, weights=None):
    """A `select` for quote.answer."""
    stored = resolve_policy(weights)

    def select(question: str, _listing: str, _grammar: str) -> str:
        sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
        rows = features(question, docs, pool, reader, ranker, verifier)
        selected, _ = select_candidates(
            question, rows, sentences, stored, verifier=verifier)
        return ",".join(str(i) for i in selected) or "NONE"
    return select
