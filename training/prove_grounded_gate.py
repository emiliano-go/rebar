#!/usr/bin/env python3
"""Prove whether the chooser policy gate suppresses supported real-prose answers.

Uses direct single-sentence reader/ranker/verifier evidence for gold-containing
sentences found in the v9 retrieved passages, then decomposes the chooser logit
into bias and feature contributions. No policy tuning uses these rows.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import choose, engine, neural  # noqa: E402
from organ.grounded.policy import load_policy  # noqa: E402
from organ.grounded.quote import spans  # noqa: E402


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _docs(row):
    out = []
    for text in row.get("passages") or []:
        body = text.split("\n", 1)[1] if text.startswith("###") and "\n" in text else text
        if body.strip():
            out.append(body)
    return out


def _gold_sentences(sents, gold):
    gl = [str(g).lower() for g in gold]
    return [s for s in sents if any(g in s.lower() for g in gl)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=Path("/data/agent-work/bigloop-eval/bible/v9_run/stages.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/gate_proof.json"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.rows.read_text().splitlines() if l.strip()]
    reader, ranker, verifier = engine._models()
    policy = load_policy()
    weights = np.array(policy["weights"], dtype=float)
    threshold = float(policy["threshold"])
    logit_cut = math.log(threshold / (1.0 - threshold))
    stats = collections.Counter()
    examples = collections.defaultdict(list)
    all_feats = []
    for row in rows:
        if row["verdict"] == "right":
            continue
        q = row["q"]
        docs = _docs(row)
        pool = spans(docs)
        sents = [docs[s.src][s.start:s.start + s.length] for s in pool]
        golds = _gold_sentences(sents, row.get("gold") or [])
        if not golds:
            stats["no_gold_sentence_in_pool"] += 1
            continue
        stats["rows_with_gold_sentence"] += 1
        best = None
        for s in golds[:3]:
            r = reader.answer(q, [s], emit_best=True)[0]
            reader_feat = max(-2.0, min(r.margin, 12.0)) / 4.0 if r is not None else -0.5
            ranker_score = float(ranker(q, [s])[0])
            ranker_feat = max(-12.0, min(ranker_score, 8.0)) / 4.0
            verifier_score = float(verifier(q, [s])[0])
            verifier_feat = max(-3.0, min(verifier_score / 4.0, 3.0))
            wanted = float(neural.wanted(q, s))
            feats = [reader_feat, ranker_feat, wanted, 1.0, verifier_feat]
            contrib = weights * np.array(feats)
            logit = float(contrib.sum())
            prob = _sigmoid(logit)
            rec = {
                "q": q, "verdict": row["verdict"], "gold": row.get("gold"),
                "features": {name: round(float(v), 4) for name, v in zip(policy["features"], feats)},
                "contributions": {name: round(float(v), 4) for name, v in zip(policy["features"], contrib)},
                "logit": round(logit, 4), "probability": round(prob, 4),
                "threshold": threshold, "logit_cut": round(logit_cut, 4),
                "sentence": s[:240],
            }
            if best is None or prob > best[0]:
                best = (prob, rec)
        if best is None:
            continue
        prob, rec = best
        all_feats.append(rec)
        f = rec["features"]
        stats["gold_sentence_scored"] += 1
        stats["gold_prob_below_threshold"] += int(prob < threshold)
        stats["gold_prob_above_threshold"] += int(prob >= threshold)
        if f["wanted"] >= 1.0:
            stats["gold_wanted_1"] += 1
            if prob < threshold:
                stats["gold_wanted_1_failed"] += 1
        if (f["reader_margin"] > 0 and f["ranker"] > 0
                and f["wanted"] > 0 and f["verifier"] > 0):
            stats["all_four_positive"] += 1
            if prob < threshold:
                stats["all_four_positive_failed"] += 1
                examples["all_four_positive_failed"].append(rec)
        # Does a single feature contribute >0? Useful decomposition.
        other = rec["contributions"]
        non_bias = sum(v for k, v in other.items() if k != "bias")
        stats["positive_non_bias_sum_below_bias_abs"] += int(non_bias < 3.65417059)
        if prob < threshold:
            examples[f"declined_{row['verdict']}"].append(rec)
            stats[f"{row['verdict']}_gold_scored"] += 1
            stats[f"{row['verdict']}_gold_failed"] += 1
        else:
            stats[f"{row['verdict']}_gold_scored"] += 1
            stats[f"{row['verdict']}_gold_would_pass_direct"] += 1
    # Feature means/contributions for interpretation.
    agg = {}
    if all_feats:
        for name in policy["features"]:
            agg[name] = {
                "mean_feature": round(float(np.mean([r["features"][name] for r in all_feats])), 4),
                "mean_contribution": round(float(np.mean([r["contributions"][name] for r in all_feats])), 4),
            }
    out = {
        "n_policy": {"weights": weights.tolist(), "threshold": threshold,
                     "logit_cut": round(logit_cut, 6)},
        "stats": dict(stats),
        "feature_summary": agg,
        "examples": {k: v[:25] for k, v in examples.items()},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("n_policy", "stats", "feature_summary")}, indent=2))


if __name__ == "__main__":
    main()
