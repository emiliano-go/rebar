#!/usr/bin/env python3
"""Train/calibrate the passage answerability selector on open_data_v3 features.

Uses train rows for fitting and calib rows for the operating point only.
Final split is never read here.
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

FEATURES = Path("/data/agent-work/grounded_training/open_v3_chooser_features.jsonl")
OUT = ROOT / "organ" / "grounded" / "artifacts" / "answerability" / "v2_open_v3.json"


def _rows(path: Path):
    groups = collections.defaultdict(list)
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "final":
            continue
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
        total = sum(((float(v) - m) / s) * w
                    for v, m, s, w in zip(feature, mean, scale, model_weights))
        prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, total))))
        chosen = prob >= threshold
        if answerable:
            stats["right" if chosen else "declined"] += 1
        else:
            stats["wrong" if chosen else "declined"] += 1
    return stats


def artifact_version(out: Path, version: str | None) -> str:
    """Require an explicit version whose filename matches its metadata."""
    if not version:
        raise SystemExit("--version is required (for example v3-open-v3)")
    expected = version.replace("-", "_") + ".json"
    if out.name != expected:
        raise SystemExit(
            f"artifact filename {out.name!r} must match version {version!r}: "
            f"expected {expected!r}")
    return version


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=FEATURES)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--version", required=True,
                    help="artifact version, e.g. v2-open-v3; must match the output filename")
    ap.add_argument("--max-calib-wrong", type=int, default=None,
                    help="Constrain the operating point to at most this many calibration wrong answers")
    args = ap.parse_args()
    version = artifact_version(args.out, args.version)
    path = firewall.assert_open_path(args.features, "selector training")
    rows = _rows(path)
    if not any(row[0] == "train" for row in rows):
        raise SystemExit("no open train split rows")
    if not any(row[0] == "calib" for row in rows):
        raise SystemExit("no open calib split rows")
    mean, scale, weights, prior = _fit(rows)
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        stats = _eval(rows, mean, scale, weights, float(threshold))
        if args.max_calib_wrong is not None and stats["wrong"] > args.max_calib_wrong:
            continue
        objective = stats["right"] - 2 * stats["wrong"]
        candidate = (objective, stats["right"], -stats["wrong"], float(threshold), stats)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        raise SystemExit("calibration produced no operating point")
    model = {
        "schema": "rebar-grounded-answerability",
        "version": version,
        "features": list(answerability.FEATURES),
        "mean": mean,
        "scale": scale,
        "weights": weights,
        "intercept": 0.0,
        "threshold": best[3],
        "l2": 0.01,
        "calibration_objective": "right - 2*wrong",
        "calibration_max_wrong": args.max_calib_wrong,
        "train_rows": sum(1 for row in rows if row[0] == "train"),
        "calib_rows": sum(1 for row in rows if row[0] == "calib"),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": str(path),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} threshold={best[3]:.3f} calib={dict(best[4])}")


if __name__ == "__main__":
    main()
