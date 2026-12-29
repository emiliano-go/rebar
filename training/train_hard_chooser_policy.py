#!/usr/bin/env python3
"""Fit an answerability-aware chooser gate on the open hard-negative feature set.

Fit uses train sentences; threshold and model choice use calibration rows only.
SQuAD hard-slice features are evaluated read-only after fitting.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

DATA = Path("/data/agent-work/grounded_training/hard_chooser_features.jsonl")
SQUAD = Path("/data/agent-work/grounded_training/squad_v2_eval_features.jsonl")
OUT = Path("/data/agent-work/grounded_training/hard_policy_results.json")
FEATURES = ["reader_margin", "ranker", "wanted", "bias", "verifier"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def load_by(path):
    out = collections.defaultdict(list)
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["row_id"]].append(r)
    return out


def fit_logreg(X, y, l2=1.0, balanced=False):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    sw = np.ones_like(y)
    if balanced:
        p = y.mean()
        if 0 < p < 1:
            sw = np.where(y > 0, 0.5 / p, 0.5 / (1 - p))

    def loss(w):
        z = X @ w
        ll = np.logaddexp(0, z) - y * z
        return float(np.sum(sw * ll) / len(y)) + 0.5 * l2 * float(np.sum(w ** 2))

    res = minimize(loss, np.zeros(X.shape[1]), method="L-BFGS-B")
    return res.x


def eval_rows(rows, w, threshold, split=None):
    def prob(feat):
        return float(sigmoid(float(np.dot(w, feat))))
    overall = collections.Counter()
    by_kind = collections.defaultdict(collections.Counter)
    for rid, items in rows.items():
        if split is not None and items[0].get("split") != split:
            continue
        top = max(items, key=lambda it: prob(it["features"]))
        chosen = prob(top["features"]) >= threshold
        kind = items[0].get("row_kind") or (
            "answerable" if any(it["label"] for it in items) else "unanswerable")
        verdict = ("right" if top["label"] == 1 else "wrong") if chosen else "declined"
        overall[verdict] += 1
        by_kind[kind][verdict] += 1
    return dict(overall), {k: dict(v) for k, v in by_kind.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--squad", type=Path, default=SQUAD)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rows = load_by(args.data)
    train = [it for v in rows.values() if v[0]["split"] == "train" for it in v]
    X = np.asarray([it["features"] for it in train], float)
    y = np.asarray([it["label"] for it in train], float)
    print("train sentences", len(train), "pos", int(y.sum()), "neg", int((1 - y).sum()))
    print("rows", collections.Counter(v[0]["split"] for v in rows.values()))
    print("row kinds", collections.Counter((v[0]["split"], v[0]["row_kind"]) for v in rows.values()))
    candidates = {}
    for name, l2, balanced in (
            ("raw_unweighted", 0.1, False),
            ("raw_balanced", 0.1, True),
            ("raw_unweighted_l2_1", 1.0, False),
            ("raw_balanced_l2_1", 1.0, True)):
        w = fit_logreg(X, y, l2=l2, balanced=balanced)
        best = None
        for t in np.linspace(0.05, 0.95, 91):
            ov, bk = eval_rows(rows, w, float(t), "calib")
            # wrong answer costs 2x in the selection objective (open calib only)
            obj = (ov.get("right", 0) - 2 * ov.get("wrong", 0),
                   -ov.get("wrong", 0), ov.get("right", 0))
            if best is None or obj > best[0]:
                best = (obj, float(t), ov, bk)
        candidates[name] = {
            "weights": w.tolist(), "threshold": best[1],
            "selection_objective": "right - 2*wrong on open calibration",
            "calibration": {"overall": best[2], "by_kind": best[3]},
        }
    # Evaluate each candidate on open holdout and read-only SQuAD hard slice.
    squad = load_by(args.squad) if args.squad.exists() else {}
    for name, c in candidates.items():
        w = np.asarray(c["weights"], float)
        ov, bk = eval_rows(rows, w, c["threshold"], "holdout")
        c["holdout"] = {"overall": ov, "by_kind": bk}
        if squad:
            sov, sbk = eval_rows(squad, w, c["threshold"], None)
            c["squad_eval_read_only"] = {"overall": sov, "by_kind": sbk}
    args.out.write_text(json.dumps({"features": FEATURES, "candidates": candidates}, indent=2) + "\n")
    for name, c in candidates.items():
        print("\n", name, "thr", round(c["threshold"], 3),
              "weights", [round(x, 3) for x in c["weights"]])
        print(" calib", c["calibration"])
        print(" holdout", c["holdout"])
        if "squad_eval_read_only" in c:
            print(" squad", c["squad_eval_read_only"])
    print("saved", args.out)


if __name__ == "__main__":
    main()
