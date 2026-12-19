"""Frozen reader evaluation: ranking, span answers and calibrated abstention.

Reader-data phase 0's exit condition is one command that prints per-type
EM/F1, coverage-precision and MRR. This module is the arithmetic half; the
split half lives in `reader_splits.py`.

Two conventions matter more than the formulas:

* A gold item is a *set*. A question can have several acceptable evidence
  sections, and scoring only the first would punish a ranker for finding the
  other one.
* An abstention is an answer, not a missing value. It is scored as wrong when
  the question has an answer and as right when it does not, which is why the
  span report carries both accuracy and the precision/coverage curve. A reader
  that answers everything has perfect coverage and no precision claim; a
  reader that answers nothing has neither.

The eval file is frozen by digest before it is used. `freeze` writes the
sha256 of the exact bytes, and `load_frozen` refuses a file that changed, so a
number cannot move because a row was quietly edited between runs.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

K_VALUES = (1, 3, 5, 10, 20)


def _norm(text):
    return " ".join(str(text or "").lower().split()).strip(" .")


def _tokens(text):
    return [t for t in _norm(text).replace(".", " ").split() if t]


def first_gold_rank(ranked, gold):
    """1-based rank of the first gold item, or len(ranked)+1 when absent."""
    gold = set(gold)
    for index, item in enumerate(ranked):
        if item in gold:
            return index + 1
    return len(ranked) + 1


def mrr(rows):
    """Mean reciprocal rank over rows with a gold set and a ranked list."""
    if not rows:
        return 0.0
    return sum(1.0 / first_gold_rank(r.get("ranked", []), r.get("gold", []))
               for r in rows) / len(rows)


def recall_at_k(rows, k):
    """Share of rows whose gold set is hit by the first k ranked items."""
    if not rows:
        return 0.0
    return sum(1 for r in rows
               if first_gold_rank(r.get("ranked", [])[:k], r.get("gold", [])) <= k
               ) / len(rows)


def exact_match(pred, gold):
    return 1.0 if _norm(pred) == _norm(gold) else 0.0


def f1(pred, gold):
    """Token F1, the SQuAD convention: multiset overlap of normalised tokens."""
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return 1.0 if not p and not g else 0.0
    common = 0
    counts = defaultdict(int)
    for token in g:
        counts[token] += 1
    for token in p:
        if counts[token]:
            counts[token] -= 1
            common += 1
    if not common:
        return 0.0
    precision = common / len(p)
    recall = common / len(g)
    return 2 * precision * recall / (precision + recall)


def wilson(successes, total, z=1.96):
    """Wilson score interval for a proportion; (low, high) or (0, 1)."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def risk_coverage(rows):
    """Precision at each confidence cut, highest confidence first.

    Rows need `score` (the reader's confidence), `correct` (0/1) and
    `answered` (0/1). Returns a list of {coverage, precision, threshold}
    from the full set down to one row, plus `auc` (mean precision over the
    curve) as a single ordering-aware number.
    """
    ordered = sorted((r for r in rows if r.get("answered", 1)),
                     key=lambda r: -float(r.get("score", 0.0)))
    if not ordered:
        return {"curve": [], "auc": 0.0}
    curve = []
    hits = 0
    for index, row in enumerate(ordered, 1):
        hits += 1 if row.get("correct") else 0
        curve.append({"coverage": index / len(ordered),
                      "precision": hits / index,
                      "threshold": float(row.get("score", 0.0))})
    return {"curve": curve, "auc": sum(c["precision"] for c in curve) / len(curve)}


def max_coverage_at_precision(rows, target):
    """Largest share of answered rows whose precision stays at or above target."""
    result = risk_coverage(rows)
    best = 0.0
    for point in result["curve"]:
        if point["precision"] >= target:
            best = max(best, point["coverage"])
    return best


def span_correct(row):
    """One span row's verdict: an abstention is judged against answerability."""
    if row.get("abstain"):
        return not bool(row.get("answerable", 1))
    return bool(row.get("answerable", 1)) and exact_match(
        row.get("pred", ""), row.get("gold", "")) > 0


def span_scored(rows):
    """Rows in the shape risk_coverage wants: confidence, verdict, answered."""
    return [{"score": float(r.get("score", 0.0)),
             "correct": 1 if span_correct(r) else 0,
             "answered": 0 if r.get("abstain") else 1} for r in rows]


def span_summary(rows):
    """Accuracy plus the abstention view for span rows.

    A row is {qid, type, gold, pred, score, abstain}. `answerable` defaults
    to 1; an unanswerable row is correct when the reader abstains. F1 is
    computed only over answered rows so an abstention cannot earn partial
    credit for an empty guess.
    """
    if not rows:
        return {}
    correct, answered = 0, 0
    f1s, ems = [], []
    scored = []
    for row in rows:
        abstained = bool(row.get("abstain"))
        answerable = bool(row.get("answerable", 1))
        if abstained:
            ok = not answerable
        else:
            answered += 1
            ok = answerable and exact_match(row.get("pred", ""), row.get("gold", "")) > 0
            if answerable:
                f1s.append(f1(row.get("pred", ""), row.get("gold", "")))
                ems.append(exact_match(row.get("pred", ""), row.get("gold", "")))
        correct += 1 if ok else 0
        scored.append({"score": row.get("score", 0.0), "correct": 1 if ok else 0,
                       "answered": 0 if abstained else 1})
    n = len(rows)
    return {
        "n": n,
        "accuracy": correct / n,
        "coverage": answered / n,
        "answered_em": sum(ems) / len(ems) if ems else 0.0,
        "answered_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "risk_coverage_auc": risk_coverage(scored)["auc"],
        "coverage_at_precision_90": max_coverage_at_precision(scored, 0.9),
        "accuracy_ci": wilson(correct, n),
    }


def by_type(rows, fn):
    """Apply a per-row metric function, grouped by the row's `type`."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("type", "all")].append(row)
    return {name: fn(group) for name, group in sorted(groups.items())}


def ranking_summary(rows):
    """MRR, R@k, per-type MRR and the gold-rank distribution."""
    if not rows:
        return {}
    ranks = [first_gold_rank(r.get("ranked", []), r.get("gold", [])) for r in rows]
    return {
        "n": len(rows),
        "mrr": mrr(rows),
        "recall": {k: recall_at_k(rows, k) for k in K_VALUES},
        "mrr_by_type": by_type(rows, mrr),
        "mean_gold_rank": sum(ranks) / len(ranks),
        "misses": sum(1 for rank in ranks if rank > len(rows[0].get("ranked", []))),
    }


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def freeze(path, out=""):
    """The digest a run must quote; optionally write it beside the file."""
    with open(path, "rb") as handle:
        digest = digest_bytes(handle.read())
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(digest + "\n")
    return digest


def load_frozen(path, expected):
    """Read a frozen file and refuse it when its digest is not the expected one."""
    with open(path, "rb") as handle:
        raw = handle.read()
    got = digest_bytes(raw)
    if expected and got != expected:
        raise ValueError("frozen eval changed: %s != %s" % (got, expected))
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rankings", default="", help="JSONL ranking rows")
    ap.add_argument("--spans", default="", help="JSONL span rows")
    ap.add_argument("--frozen", default="",
                    help="expected sha256 of the eval file")
    ap.add_argument("--freeze", default="", help="print/write the digest of this file")
    ap.add_argument("--freeze-out", default="")
    ap.add_argument("--precision-target", type=float, default=0.9)
    args = ap.parse_args(argv)

    if args.freeze:
        print(freeze(args.freeze, args.freeze_out))
        return 0
    out = {}
    if args.rankings:
        out["ranking"] = ranking_summary(load_frozen(args.rankings, args.frozen))
    if args.spans:
        rows = load_frozen(args.spans, args.frozen)
        out["span"] = span_summary(rows)
        out["span"]["by_type"] = by_type(rows, span_summary)
        out["span"]["coverage_at_target"] = max_coverage_at_precision(
            span_scored(rows), args.precision_target)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
