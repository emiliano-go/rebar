#!/usr/bin/env python3
"""Evaluate open-selected chooser candidates on the SQuAD v2 hard slice.

No fitting or threshold selection happens on SQuAD; candidate weights and
thresholds are read from the open-domain solution test results.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np

FROM = Path("/data/agent-work/grounded_training/open_policy_results.json")
DATA = Path("/data/agent-work/grounded_training/squad_v2_eval_features.jsonl")
OUT = Path("/data/agent-work/grounded_training/squad_policy_results.json")
BASELINE_W = np.array([1.8658933788147796, 0.30540391289676616,
                       1.323605568279565, -3.654170593467264,
                       0.25489430958113535])


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(x)))))


def main():
    src = json.loads(FROM.read_text())
    rows = collections.defaultdict(list)
    for line in DATA.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["row_id"]].append(r)
    mean4 = np.array(src["std_mean4"], float)
    std4 = np.array(src["std_std4"], float)
    results = {}
    for name, r in src["results"].items():
        w = r.get("weights")
        t = float(r["threshold"])
        def score(item, name=name, w=w, t=t):
            x = np.array(item["features"], float)
            if name in ("v1_baseline", "v1_rethreshold"):
                return sigmoid(float(np.dot(BASELINE_W, x)))
            if name == "zero_bias_v1":
                ww = BASELINE_W.copy(); ww[3] = 0.0
                return sigmoid(float(np.dot(ww, x)))
            if name == "fixed_slopes_new_intercept":
                return sigmoid(float(np.dot(np.array(w, float), x)))
            if name == "refit_logistic":
                return sigmoid(float(np.dot(np.array(w, float), x)))
            if name == "refit_logistic_balanced":
                return sigmoid(float(np.dot(np.array(w, float), x)))
            if name == "standardized_refit":
                z = (x[[0, 1, 2, 4]] - mean4) / std4
                zz = np.array([z[0], z[1], z[2], 1.0, z[3]])
                return sigmoid(float(np.dot(np.array(w, float), zz)))
            if name == "drop_ranker_refit":
                v = np.array([x[0], x[2], x[4], 1.0])
                return sigmoid(float(np.dot(np.array(w, float), v)))
            raise ValueError(name)
        counts = {k: collections.Counter() for k in ("overall", "answerable", "unanswerable")}
        for rid, items in rows.items():
            probs = [score(it) for it in items]
            top = max(range(len(items)), key=lambda i: probs[i])
            chosen = probs[top] >= t
            has_gold = any(it["label"] == 1 for it in items)
            kind = items[0].get("row_kind", "answerable" if has_gold else "unanswerable")
            verdict = ("right" if items[top]["label"] == 1 else "wrong") if chosen else "declined"
            counts["overall"][verdict] += 1
            counts[kind][verdict] += 1
        results[name] = {"threshold": t,
                         **{k: dict(v) for k, v in counts.items()}}
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"{'policy':30} {'thr':>5} {'ALL R/W/D':>12} {'ANS R/W/D':>12} {'UNANS R/W/D':>12}")
    for name, r in results.items():
        o, a, u = r["overall"], r["answerable"], r["unanswerable"]
        print(f"{name:30} {r['threshold']:5.2f} "
              f"{o.get('right',0):>3}/{o.get('wrong',0):>2}/{o.get('declined',0):>3} "
              f"{a.get('right',0):>3}/{a.get('wrong',0):>2}/{a.get('declined',0):>3} "
              f"{u.get('right',0):>3}/{u.get('wrong',0):>2}/{u.get('declined',0):>3}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
