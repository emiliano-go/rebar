#!/usr/bin/env python3
"""Calibrate compatibility/span/fallback thresholds on open calib pairs only."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import train_grounded_compat as T  # noqa: E402
from organ.grounded import compat, neural  # noqa: E402


def best_threshold(probs, labels):
    """Choose threshold on calib maximizing balanced accuracy."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = probs >= t
        tpr = float(((pred == 1) & (labels == 1)).sum() / max(1, (labels == 1).sum()))
        tnr = float(((pred == 0) & (labels == 0)).sum() / max(1, (labels == 0).sum()))
        score = (tpr + tnr) / 2.0
        if score > best_score:
            best_t, best_score = float(t), score
    return round(best_t, 3), round(best_score, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=T.DATA)
    ap.add_argument("--prose", type=Path, default=T.PROSE)
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/compat_thresholds.json"))
    args = ap.parse_args()
    rows = T._load_rows(args.data)
    prose = T._load_prose(args.prose)
    x, y = T.build_pairs(rows, prose, random.Random(T.SEED), split="calib", max_rows=1200)
    probs = compat._model().probability(x)[:, 0]
    compat_t, compat_score = best_threshold(probs, y)
    # Span threshold: positives are sentence-level compatible rows; use the
    # same calibrated point for the span prior by default.
    out = {
        "split": "calib",
        "n": int(len(y)),
        "compat_threshold": compat_t,
        "span_threshold": compat_t,
        "fallback_threshold": max(0.75, compat_t),
        "balanced_accuracy": compat_score,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
