"""Train the passage-level answerability head on open grounded evidence.

Uses only open train/calibration rows from hard_chooser_features.jsonl (synthetic
and open Dory grounded data). Bible/SQuAD rows are never read here.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from organ.grounded import answerability
from organ.grounded.policy import load_policy

ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = Path("/data/agent-work/grounded_training/hard_chooser_features.jsonl")
OUT = ROOT / "organ" / "grounded" / "artifacts" / "answerability" / "v1.json"


def _rows():
    groups = collections.defaultdict(list)
    for line in FEATURES_FILE.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        groups[(row.get("split"), row["row_id"])].append(row)
    out = []
    for (split, row_id), items in groups.items():
        answerable = int(any(item["label"] for item in items))
        out.append((split, row_id, answerable, items))
    return out


def _feature(question, items, weights):
    sentences = [item["sentence"] for item in items]
    rows = [item["features"] for item in items]
    return answerability.passage_features(question, sentences, rows, weights)


def _fit(rows, l2=0.01):
    train = [row for row in rows if row[0] == "train"]
    weights = np.asarray(load_policy()["weights"], dtype=float)
    X = np.asarray([_feature(row[3][0]["question"], row[3], weights) for row in train], dtype=float)
    y = np.asarray([row[2] for row in train], dtype=float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-6] = 1.0
    standard = (X - mean) / scale
    prior = float(y.mean())
    sample_weight = np.where(y > 0, 0.5 / max(prior, 1e-6), 0.5 / max(1.0 - prior, 1e-6))

    def loss(vector):
        z = standard @ vector
        logloss = np.logaddexp(0.0, z) - y * z
        return float(np.sum(sample_weight * logloss) / len(y)) + 0.5 * l2 * float(np.sum(vector ** 2))

    vector = minimize(loss, np.zeros(X.shape[1]), method="L-BFGS-B").x
    return mean.tolist(), scale.tolist(), vector.tolist(), prior


def _eval(rows, mean, scale, model_weights, threshold):
    policy_weights = np.asarray(load_policy()["weights"], dtype=float)
    stats = collections.Counter()
    for split, _row_id, answerable, items in rows:
        if split != "calib":
            continue
        feature = _feature(items[0]["question"], items, policy_weights)
        total = sum(
            ((float(v) - m) / s) * w
            for v, m, s, w in zip(feature, mean, scale, model_weights))
        prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, total))))
        chosen = prob >= threshold
        if answerable:
            stats["right" if chosen else "declined"] += 1
        else:
            stats["wrong" if chosen else "declined"] += 1
    return stats


def main():
    rows = _rows()
    if not any(row[0] == "train" for row in rows):
        raise SystemExit("no open train split rows")
    mean, scale, weights, prior = _fit(rows)
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        stats = _eval(rows, mean, scale, weights, float(threshold))
        objective = stats["right"] - 2 * stats["wrong"]
        candidate = (objective, stats["right"], -stats["wrong"], float(threshold), stats)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        raise SystemExit("calibration produced no operating point")
    threshold = best[3]
    # Recompute intercept so standardized dot + intercept stays equivalent.
    intercept = 0.0
    model = {
        "schema": "rebar-grounded-answerability",
        "version": "v1",
        "features": list(answerability.FEATURES),
        "mean": mean,
        "scale": scale,
        "weights": weights,
        "intercept": intercept,
        "threshold": threshold,
        "l2": 0.01,
        "calibration_objective": "right - 2*wrong",
        "train_rows": sum(1 for row in rows if row[0] == "train"),
        "calib_rows": sum(1 for row in rows if row[0] == "calib"),
        "source_sha256": hashlib.sha256(FEATURES_FILE.read_bytes()).hexdigest(),
        "source": str(FEATURES_FILE),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} threshold={threshold:.3f} calib={dict(best[4])}")


if __name__ == "__main__":
    main()
