"""Pure scoring and calibration helpers for the NLI pillar.

No model, tokenizer or backend imports, so every rule here is unit-testable
without the CQ runtime. The calibration prior is fitted on a separate dev
split and stored in ``nli_calibration.json``; it is never fitted on the
reported FEVER / ANLI R3 / HaluEval slices.
"""
from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LABELS = ("entailment", "contradiction", "neutral")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("""
a an the is are was were be been being to of in on at for with by from as into
about that this these those it its and or but if then than so do does did have
has had what which who whom when where why how much many my your our their his
her me you we they can could will would should may might only not no
""".split())

DEFAULT_PARAMS: Dict[str, float] = {
    "w_ent": 1.0,
    "w_con": 1.0,
    "w_neu": 1.0,
    "temperature": 1.0,
    "entail_margin": 0.0,
}


# ---------------------------------------------------------------------------
# Containment / support
# ---------------------------------------------------------------------------

def content_tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower())
            if t not in _STOPWORDS and len(t) > 1]


def containment_score(response: str, evidence: str) -> float:
    """Fraction of the response's content tokens present in the evidence."""
    toks = content_tokens(response)
    if not toks:
        return 1.0
    ev = set(content_tokens(evidence))
    return sum(1 for t in toks if t in ev) / len(toks)


def is_short_answer(response: str, max_tokens: int = 5) -> bool:
    return len(content_tokens(response)) <= max_tokens


def pair_support(
    probs: Sequence[float],
    containment: Optional[float] = None,
    short: bool = False,
) -> Tuple[int, float]:
    """Orderable support for one response: ``(contained, nli_margin)``.

    For short QA answers a fully-contained answer outranks a non-contained one
    regardless of the NLI margin; within the same containment bucket the NLI
    entailment-minus-contradiction margin decides. Long responses use the
    margin alone.
    """
    p_ent, p_con = float(probs[0]), float(probs[1])
    contained = 0
    if short and containment is not None:
        contained = 1 if containment >= 1.0 else 0
    return contained, p_ent - p_con


def pairwise_outcomes(rows: Iterable[Mapping]) -> List[float]:
    """1.0/0.0/0.5 per HaluEval pair: did the correct response outrank the hallucinated one?

    ``rows`` are per-response dicts with ``pair_id``, ``gold_hallucinated`` and
    an orderable ``support`` field.
    """
    pairs: Dict[str, Dict[int, Mapping]] = {}
    for r in rows:
        pairs.setdefault(str(r["pair_id"]), {})[int(r["gold_hallucinated"])] = r
    outcomes: List[float] = []
    for pair in pairs.values():
        if 0 not in pair or 1 not in pair:
            continue
        good, bad = pair[0]["support"], pair[1]["support"]
        if good > bad:
            outcomes.append(1.0)
        elif good < bad:
            outcomes.append(0.0)
        else:
            outcomes.append(0.5)
    return outcomes


def pairwise_assignments(
    rows: Iterable[Mapping],
    support_key: str = "support",
) -> Dict[Tuple[str, int], int]:
    """Binary hallucination flag per response from the pairwise comparison.

    Exactly one response of a pair is flagged: the one with the lower support.
    A tie flags neither (the pair then scores 0.5, and the correct response is
    never counted as a false positive for a coin-flip decision).
    """
    pairs: Dict[str, Dict[int, Mapping]] = {}
    for r in rows:
        pairs.setdefault(str(r["pair_id"]), {})[int(r["gold_hallucinated"])] = r
    out: Dict[Tuple[str, int], int] = {}
    for pid, pair in pairs.items():
        if 0 not in pair or 1 not in pair:
            continue
        good, bad = pair[0][support_key], pair[1][support_key]
        if good > bad:
            out[(pid, 0)], out[(pid, 1)] = 0, 1
        elif bad > good:
            out[(pid, 0)], out[(pid, 1)] = 1, 0
        else:
            out[(pid, 0)], out[(pid, 1)] = 0, 0
    return out


def wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> List[float]:
    """95% Wilson interval for a proportion; robust for small n and extremes."""
    if not n:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def pairwise_summary(outcomes: Sequence[float]) -> Dict[str, float]:
    n = len(outcomes)
    return {
        "n": n,
        "accuracy": round(sum(outcomes) / n, 4) if n else 0.0,
        "accuracy_ci95": wilson_ci(sum(outcomes), n),
        "ties": sum(1 for x in outcomes if x == 0.5),
    }


# ---------------------------------------------------------------------------
# OOD prior / calibration / abstain guard
# ---------------------------------------------------------------------------

def apply_prior(
    probs: Sequence[float],
    params: Optional[Mapping[str, float]] = None,
) -> Tuple[float, float, float]:
    """Reweight class probabilities by a fitted prior in log space."""
    p = params or DEFAULT_PARAMS
    temp = max(float(p.get("temperature", 1.0)), 1e-3)
    weights = (float(p.get("w_ent", 1.0)),
               float(p.get("w_con", 1.0)),
               float(p.get("w_neu", 1.0)))
    z = [math.log(max(float(pr), 1e-12)) / temp + math.log(max(w, 1e-12))
         for pr, w in zip(probs, weights)]
    m = max(z)
    ex = [math.exp(v - m) for v in z]
    s = sum(ex)
    return ex[0] / s, ex[1] / s, ex[2] / s


def decide(
    probs: Sequence[float],
    params: Optional[Mapping[str, float]] = None,
) -> Tuple[str, bool]:
    """Argmax label plus an abstain flag.

    The abstain guard demotes a weak entailment to neutral: keeping false
    entailment low matters more than squeezing recall out of an uncalibrated
    head. Contradiction/neutral are passed through.
    """
    p = params or DEFAULT_PARAMS
    ent, con, neu = float(probs[0]), float(probs[1]), float(probs[2])
    label = LABELS[max(range(3), key=lambda i: (ent, con, neu)[i])]
    abstained = False
    margin = ent - max(con, neu)
    if label == "entailment" and margin < float(p.get("entail_margin", 0.0)):
        label, abstained = "neutral", True
    return label, abstained


def binary_metrics(rows: Sequence[Mapping], pred_key: str) -> Dict:
    """Binary hallucination metrics over per-response rows."""
    n = len(rows)
    tp = sum(1 for r in rows if r["gold_hallucinated"] == 1 and r[pred_key] == 1)
    tn = sum(1 for r in rows if r["gold_hallucinated"] == 0 and r[pred_key] == 0)
    fp = sum(1 for r in rows if r["gold_hallucinated"] == 0 and r[pred_key] == 1)
    fn = sum(1 for r in rows if r["gold_hallucinated"] == 1 and r[pred_key] == 0)
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {
        "n": n,
        "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "accuracy_ci95": wilson_ci(tp + tn, n),
        "false_positive_rate_ci95": wilson_ci(fp, fp + tn),
        "hallucination_recall": round(rec, 4),
        "hallucination_precision": round(p, 4),
        "hallucination_f1": round(f, 4),
        "false_positive_rate": round(fp / max(1, fp + tn), 4),
        "correct_audited": tn,
        "correct_flagged_hallucinated": fp,
        "hallucinated_audited": tp,
        "hallucinated_missed": fn,
    }


def three_class_metrics(
    golds: Sequence[str],
    preds: Sequence[str],
    labels: Sequence[str] = LABELS,
) -> Dict:
    n = len(golds)
    counts = {lab: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for lab in labels}
    correct = 0
    for gold, pred in zip(golds, preds):
        counts[gold]["support"] += 1
        if pred == gold:
            counts[gold]["tp"] += 1
            correct += 1
        else:
            counts[pred]["fp"] += 1
            counts[gold]["fn"] += 1
    per = {}
    for lab in labels:
        c = counts[lab]
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f = 2 * p * rec / (p + rec) if p + rec else 0.0
        per[lab] = {"precision": round(p, 4), "recall": round(rec, 4),
                    "f1": round(f, 4), "support": c["support"]}
    macro = sum(v["f1"] for v in per.values()) / len(labels)
    false_ent = sum(1 for g, pr in zip(golds, preds)
                    if pr == "entailment" and g != "entailment")
    non_ent = sum(1 for g in golds if g != "entailment")
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "accuracy_ci95": wilson_ci(correct, n),
        "macro_f1": round(macro, 4),
        "per_class": per,
        "false_entailment_rate": round(false_ent / max(1, non_ent), 4),
        "false_entailment_ci95": wilson_ci(false_ent, non_ent),
        "entailment_predictions": sum(1 for p in preds if p == "entailment"),
    }


def eval_params(rows: Sequence[Mapping], params: Mapping[str, float]) -> Dict:
    golds = [r["gold"] for r in rows]
    preds = [decide(apply_prior(r["probs"], params), params)[0] for r in rows]
    return three_class_metrics(golds, preds)


def fit_prior(
    rows: Sequence[Mapping],
    w_ent_grid: Optional[Sequence[float]] = None,
    w_con_grid: Optional[Sequence[float]] = None,
    margin_grid: Optional[Sequence[float]] = None,
    max_false_entailment: float = 0.05,
) -> Tuple[Dict[str, float], Dict]:
    """Grid-search the prior under a false-entailment cap.

    Returns ``(best_params, dev_metrics)``. Rows need ``gold`` and ``probs``
    (entailment, contradiction, neutral) from the *dev* split.
    """
    w_ent_grid = w_ent_grid or [round(1.0 + 0.1 * i, 1) for i in range(21)]
    w_con_grid = w_con_grid or [round(1.0 + 0.1 * i, 1) for i in range(11)]
    margin_grid = margin_grid or [round(0.05 * i, 2) for i in range(7)]

    best: Optional[Tuple[Tuple[float, float], Dict[str, float], Dict]] = None
    for w_ent in w_ent_grid:
        for w_con in w_con_grid:
            for margin in margin_grid:
                params = {"w_ent": w_ent, "w_con": w_con, "w_neu": 1.0,
                          "temperature": 1.0, "entail_margin": margin}
                metrics = eval_params(rows, params)
                if metrics["false_entailment_rate"] > max_false_entailment + 1e-12:
                    continue
                score = (metrics["macro_f1"], metrics["accuracy"])
                if best is None or score > best[0]:
                    best = (score, params, metrics)
    if best is None:
        return dict(DEFAULT_PARAMS), eval_params(rows, DEFAULT_PARAMS)
    return best[1], best[2]
