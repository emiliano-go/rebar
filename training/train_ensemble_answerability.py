#!/usr/bin/env python3
"""Train and calibrate the two-stream grounded answerability ensemble.

Uses combined open v2+v3 train features for fitting and combined open calib
features for threshold selection, constrained by baseline v1 false-answer
parity. The candidate stream is only an additional feature source; labels and
calibration data remain open-only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import answerability  # noqa: E402
from training import firewall  # noqa: E402
from organ.grounded.policy import load_policy  # noqa: E402


def grouped(path: Path):
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        groups[(row.get("split"), row["row_id"])].append(row)
    return groups


def row_feature(items, weights):
    return answerability.passage_features(
        items[0]["question"],
        [item["sentence"] for item in items],
        [item["features"] for item in items],
        weights,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-features",
        type=Path,
        default=Path("/data/agent-work/grounded_training/open_selector_features_base.jsonl"),
    )
    ap.add_argument(
        "--candidate-features",
        type=Path,
        default=Path("/data/agent-work/grounded_training/open_selector_features_f.jsonl"),
    )
    ap.add_argument(
        "--baseline-model",
        type=Path,
        default=ROOT / "organ/grounded/artifacts/answerability/v1.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "organ/grounded/artifacts/answerability/ensemble_f.json",
    )
    ap.add_argument("--l2", type=float, default=0.01)
    args = ap.parse_args()
    base_path = firewall.assert_open_path(args.base_features, "ensemble training")
    cand_path = firewall.assert_open_path(args.candidate_features, "ensemble training")
    policy_weights = np.asarray(load_policy()["weights"], dtype=float)
    baseline = json.loads(args.baseline_model.read_text())
    base_groups = grouped(base_path)
    cand_groups = grouped(cand_path)
    keys = sorted(set(base_groups) & set(cand_groups))
    train_keys = [key for key in keys if key[0] == "train"]
    calib_keys = [key for key in keys if key[0] == "calib"]
    if not train_keys or not calib_keys:
        raise SystemExit("combined open data needs train and calib rows")

    def feature_for(key):
        base_items = base_groups[key]
        cand_items = cand_groups[key]
        return row_feature(base_items, policy_weights) + row_feature(
            cand_items, policy_weights)

    x_train = np.asarray([feature_for(key) for key in train_keys], dtype=float)
    y_train = np.asarray(
        [int(any(item["label"] for item in cand_groups[key])) for key in train_keys],
        dtype=float,
    )
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    standard = (x_train - mean) / scale

    def loss(vector):
        z = standard @ vector
        return float(np.mean(np.logaddexp(0.0, z) - y_train * z)) + (
            0.5 * args.l2 * float(np.sum(vector ** 2)))

    weights = minimize(loss, np.zeros(x_train.shape[1]), method="L-BFGS-B").x

    baseline_stats = collections.Counter()
    candidate_scores = []
    for key in calib_keys:
        base_feature = row_feature(base_groups[key], policy_weights)
        candidate_feature = row_feature(cand_groups[key], policy_weights)
        base_z = sum(
            ((float(value) - float(m)) / float(s)) * float(w)
            for value, m, s, w in zip(
                base_feature, baseline["mean"], baseline["scale"],
                baseline["weights"])
        ) + float(baseline.get("intercept", 0.0))
        base_prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, base_z))))
        answerable = int(any(item["label"] for item in cand_groups[key]))
        if base_prob >= float(baseline["threshold"]):
            baseline_stats["right" if answerable else "wrong"] += 1
        else:
            baseline_stats["declined"] += 1
        combined = base_feature + candidate_feature
        z = sum(
            ((float(value) - float(m)) / float(s)) * float(w)
            for value, m, s, w in zip(combined, mean, scale, weights)
        )
        candidate_scores.append((answerable, z))

    best = None
    for threshold in np.linspace(-6.0, 6.0, 241):
        right = 0
        wrong = 0
        declined = 0
        for answerable, z in candidate_scores:
            chosen = z >= threshold
            if answerable:
                right += int(chosen)
                declined += int(not chosen)
            else:
                wrong += int(chosen)
        if wrong > baseline_stats["wrong"]:
            continue
        candidate = (right, -wrong, threshold)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise SystemExit("no calibration threshold meets baseline false parity")
    right, negative_wrong, threshold_z = best
    threshold = 1.0 / (1.0 + math.exp(-threshold_z))
    model = {
        "schema": "rebar-grounded-answerability",
        "version": "v3-ensemble-f",
        "features": list(answerability.ENSEMBLE_FEATURES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "intercept": 0.0,
        "threshold": threshold,
        "threshold_logit": float(threshold_z),
        "l2": args.l2,
        "calibration_objective": (
            "maximize right subject to wrong <= baseline v1 calib wrong"),
        "calibration_stats": {
            "right": int(right),
            "wrong": int(-negative_wrong),
            "baseline": dict(baseline_stats),
        },
        "train_rows": len(train_keys),
        "calib_rows": len(calib_keys),
        "source_sha256": hashlib.sha256(
            (base_path.read_bytes() + cand_path.read_bytes())
        ).hexdigest(),
        "base_features": str(base_path),
        "candidate_features": str(cand_path),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "out": str(args.out),
        "threshold": threshold,
        "threshold_logit": float(threshold_z),
        "calibration_stats": model["calibration_stats"],
        "baseline": dict(baseline_stats),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
