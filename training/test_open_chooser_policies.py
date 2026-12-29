#!/usr/bin/env python3
"""Test candidate fixes for the chooser gate on open-domain feature rows.

All fitting uses open train rows; thresholds and candidate selection use open
calibration rows; open holdout is reported only for validation. No Bible rows
are read.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BASELINE_W = np.array([1.8658933788147796, 0.30540391289676616,
                       1.323605568279565, -3.654170593467264,
                       0.25489430958113535])
BASELINE_T = 0.51
FEATURES = ["reader_margin", "ranker", "wanted", "bias", "verifier"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def load_rows(path):
    by = collections.defaultdict(list)
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by[r["row_id"]].append(r)
    return by


def fit_logreg(X, y, l2=1.0, balanced=False, fixed=None,
               intercept_index: int | None = None):
    """Fit logistic with intercept column already in X; optionally fix slopes."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if len(y) == 0:
        return np.zeros(X.shape[1])
    sw = np.ones_like(y)
    if balanced:
        p = y.mean()
        if 0 < p < 1:
            sw = np.where(y > 0, 0.5 / p, 0.5 / (1 - p))
    w0 = np.zeros(X.shape[1])
    if fixed is not None:
        w0 = np.asarray(fixed, float).copy()

    def unpack(theta):
        if fixed is None:
            return theta
        w = np.asarray(fixed, float).copy()
        w[intercept_index if intercept_index is not None else len(w) - 1] = theta[0]
        return w

    def loss(theta):
        w = unpack(theta)
        z = X @ w
        # stable log loss
        ll = np.logaddexp(0, z) - y * z
        val = float(np.sum(sw * ll) / len(y))
        if fixed is None:
            val += 0.5 * l2 * float(np.sum(w[:-1] ** 2))
        return val

    init_idx = intercept_index if intercept_index is not None else len(w0) - 1
    x0 = w0[init_idx:init_idx + 1] if fixed is not None else w0
    res = minimize(loss, x0, method="L-BFGS-B")
    return unpack(res.x)


def rowwise(rows, score_fn, threshold, split=None):
    """Right/wrong/declined with one chosen sentence per row."""
    def blank():
        return {"right": 0, "wrong": 0, "declined": 0, "n": 0}
    out = blank()
    by_domain = collections.defaultdict(blank)
    by_source = collections.defaultdict(blank)
    for rid, items in rows.items():
        if split is not None and items[0]["split"] != split:
            continue
        probs = [score_fn(item) for item in items]
        top = max(range(len(items)), key=lambda i: probs[i])
        chosen = probs[top] >= threshold
        has_gold = any(it["label"] == 1 for it in items)
        if chosen:
            verdict = "right" if items[top]["label"] == 1 else "wrong"
        else:
            verdict = "declined"
        for d in (out, by_domain[items[0]["domain"]], by_source[items[0]["source"]]):
            d["n"] += 1
            d[verdict] += 1
    return out, dict(by_domain), dict(by_source)


def sentence_metrics(rows, score_fn, threshold, split):
    ys, ps = [], []
    for items in rows.values():
        if items[0]["split"] != split:
            continue
        for it in items:
            ys.append(it["label"])
            ps.append(score_fn(it))
    ys = np.asarray(ys)
    ps = np.asarray(ps)
    pred = ps >= threshold
    tp = int(np.sum(pred & (ys == 1)))
    fp = int(np.sum(pred & (ys == 0)))
    fn = int(np.sum(~pred & (ys == 1)))
    auc = 0.5
    pos = ps[ys == 1]
    neg = ps[ys == 0]
    if len(pos) and len(neg):
        # rank AUC without sklearn
        order = np.argsort(np.concatenate([pos, neg]))
        ranks = np.empty(len(order), float)
        ranks[order] = np.arange(1, len(order) + 1)
        auc = float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    return {"n": int(len(ys)), "pos": int(ys.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "auc": auc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/data/agent-work/grounded_training/open_chooser_features.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/open_policy_results.json"))
    args = ap.parse_args()
    rows = load_rows(args.data)
    print("rows", len(rows), "by split", collections.Counter(v[0]["split"] for v in rows.values()))
    # Prepare design matrices in fixed order.
    def X_of(items):
        return np.asarray([it["features"] for it in items], float)  # includes bias column
    train_items = [it for rid, v in rows.items() if v[0]["split"] == "train" for it in v]
    calib_items = [it for rid, v in rows.items() if v[0]["split"] == "calib" for it in v]
    Xtr, ytr = X_of(train_items), np.asarray([it["label"] for it in train_items])
    # Transforms fitted on open train features only.
    mean4 = Xtr[:, [0, 1, 2, 4]].mean(axis=0)
    std4 = Xtr[:, [0, 1, 2, 4]].std(axis=0)
    std4 = np.maximum(std4, 1e-6)

    def apply_vec(v, kind):
        v = np.asarray(v, float)
        if kind == "raw":
            return v
        if kind == "std":
            z = (v[[0, 1, 2, 4]] - mean4) / std4
            return np.array([z[0], z[1], z[2], 1.0, z[3]])
        raise ValueError(kind)

    Xtr_std = np.asarray([apply_vec(v, "std") for v in Xtr])
    # Fit weights on train only.
    w_fixed_int = fit_logreg(Xtr, ytr, fixed=BASELINE_W, intercept_index=3)
    w_refit = fit_logreg(Xtr, ytr, l2=1.0)
    w_refit_bal = fit_logreg(Xtr, ytr, l2=1.0, balanced=True)
    w_std = fit_logreg(Xtr_std, ytr, l2=1.0)
    # Drop ranker and refit.
    keep = [0, 2, 4]  # reader, wanted, verifier + bias appended
    Xtr_drop = np.asarray([[it["features"][k] for k in keep] + [1.0] for it in train_items])
    w_drop3 = fit_logreg(Xtr_drop, ytr, l2=1.0)

    def scorer_from(w, kind="raw"):
        if kind == "raw":
            return lambda it: float(sigmoid(float(np.dot(w, it["features"]))))
        if kind == "std":
            return lambda it: float(sigmoid(float(np.dot(w, apply_vec(it["features"], "std")))))
        if kind == "drop3":
            return lambda it: float(sigmoid(float(np.dot(w, [it["features"][k] for k in keep] + [1.0]))))

    policies = {
        "v1_baseline": (lambda it: float(sigmoid(float(np.dot(BASELINE_W, it["features"])))), BASELINE_T),
        "v1_rethreshold": (lambda it: float(sigmoid(float(np.dot(BASELINE_W, it["features"])))), None),
        "zero_bias_v1": (lambda it: float(sigmoid(float(np.dot(np.array([*BASELINE_W[:3], 0.0, BASELINE_W[4]]), it["features"])))), None),
        "fixed_slopes_new_intercept": (scorer_from(w_fixed_int), None),
        "refit_logistic": (scorer_from(w_refit), None),
        "refit_logistic_balanced": (scorer_from(w_refit_bal), None),
        "standardized_refit": (scorer_from(w_std, "std"), None),
        "drop_ranker_refit": (scorer_from(w_drop3, "drop3"), None),
    }
    # Threshold selected on open calibration only: maximize right - wrong, then right.
    thresholds = np.linspace(0.05, 0.95, 91)
    results = {}
    for name, (fn, fixed_t) in policies.items():
        if fixed_t is None:
            best = None
            for t in thresholds:
                r, _, _ = rowwise(rows, fn, float(t), "calib")
                obj = (r["right"] - r["wrong"], r["right"], -r["wrong"])
                if best is None or obj > best[0]:
                    best = (obj, float(t), r)
            threshold = best[1]
            calib_row = best[2]
        else:
            threshold = fixed_t
            calib_row, _, _ = rowwise(rows, fn, threshold, "calib")
        hold_row, hold_dom, hold_src = rowwise(rows, fn, threshold, "holdout")
        results[name] = {
            "threshold": threshold,
            "calibration": calib_row,
            "holdout": hold_row,
            "holdout_by_domain": hold_dom,
            "holdout_by_source": hold_src,
            "holdout_sentence": sentence_metrics(rows, fn, threshold, "holdout"),
            "weights": None if name in ("v1_baseline", "v1_rethreshold", "zero_bias_v1") else (
                (w_drop3.tolist() if name == "drop_ranker_refit" else
                 (w_std.tolist() if name == "standardized_refit" else
                  (w_fixed_int.tolist() if name == "fixed_slopes_new_intercept" else
                   (w_refit_bal.tolist() if name == "refit_logistic_balanced" else w_refit.tolist()))))),
        }
    out = {
        "data": str(args.data),
        "train_rows": sum(1 for v in rows.values() if v[0]["split"] == "train"),
        "calib_rows": sum(1 for v in rows.values() if v[0]["split"] == "calib"),
        "holdout_rows": sum(1 for v in rows.values() if v[0]["split"] == "holdout"),
        "std_mean4": mean4.tolist(), "std_std4": std4.tolist(),
        "results": results,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'policy':28} {'thr':>5} {'cal R/W/D':>13} {'hold R/W/D':>13} {'hold P/R':>11} {'auc':>5}")
    for name, r in results.items():
        c, h = r["calibration"], r["holdout"]
        s = r["holdout_sentence"]
        print(f"{name:28} {r['threshold']:5.2f} {c['right']:>3}/{c['wrong']:>2}/{c['declined']:>3} "
              f"{h['right']:>3}/{h['wrong']:>2}/{h['declined']:>3} "
              f"{s['precision']:>5.2f}/{s['recall']:.2f} {s['auc']:.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
