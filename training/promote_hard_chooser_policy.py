#!/usr/bin/env python3
"""Promote a selected hard-negative chooser candidate into a versioned artifact.

Selection/metrics come only from the open train/calibration/holdout feature file;
the caller chooses the candidate from calibration, never from Bible or SQuAD.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded.policy import FEATURES, write_policy  # noqa: E402

LEGACY_WEIGHTS = [
    1.8658933788147796,
    0.30540391289676616,
    1.323605568279565,
    -3.654170593467264,
    0.25489430958113535,
]


def _sha(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True).encode())
    return h.hexdigest()


def _metrics(rows, weights, threshold):
    byrow = collections.defaultdict(list)
    for row in rows:
        byrow[row["row_id"]].append(row)
    out = collections.Counter()

    def prob(features):
        z = max(-40.0, min(40.0, float(np.dot(weights, features))))
        return 1.0 / (1.0 + math.exp(-z))

    for items in byrow.values():
        top = max(items, key=lambda item: prob(item["features"]))
        chosen = prob(top["features"]) >= threshold
        if any(item["label"] for item in items):
            out["answerable"] += 1
            if chosen:
                out["right" if top["label"] == 1 else "wrong_quote"] += 1
            else:
                out["wrongly_declined"] += 1
        else:
            out["unanswerable"] += 1
            if not chosen:
                out["declined"] += 1
    return {k: int(out[k]) for k in (
        "answerable", "right", "wrong_quote", "wrongly_declined",
        "unanswerable", "declined")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path,
                    default=Path("/data/agent-work/grounded_training/hard_policy_results.json"))
    ap.add_argument("--features", type=Path,
                    default=Path("/data/agent-work/grounded_training/hard_chooser_features.jsonl"))
    ap.add_argument("--candidate", default="raw_unweighted")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "organ/grounded/artifacts/v3")
    args = ap.parse_args()

    results = json.loads(args.results.read_text())
    candidate = results["candidates"][args.candidate]
    weights = candidate["weights"]
    threshold = candidate["threshold"]
    bysplit = collections.defaultdict(list)
    for line in args.features.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            bysplit[row["split"]].append(row)
    metrics = {
        key: _metrics(bysplit[split], np.array(weights), threshold)
        for split, key in (("train", "train"), ("calib", "calibration"),
                           ("holdout", "holdout"))
    }
    legacy = _metrics(bysplit["holdout"], np.array(LEGACY_WEIGHTS), 0.51)
    provenance = {
        "caveat": ("Open synthetic/Dory with valid missing-fact and near-miss "
                   "negatives; SQuAD/Bible not used for fitting or selection."),
        "generator": ("training/build_hard_chooser_features.py + "
                      "training/train_hard_chooser_policy.py + "
                      "training/promote_hard_chooser_policy.py"),
        "split_policy": ("open synthetic + Dory train/calib; legal-domain "
                         "holdout + valid hard negatives"),
        "threshold_split": "calibration",
        "conflict_margin_split": "calibration",
        "conflict_match_split": "calibration",
        "split": {
            key: {"n": len(bysplit[split]), "sha256": _sha(bysplit[split])}
            for split, key in (("train", "train"), ("calib", "calibration"),
                               ("holdout", "holdout"))
        },
        "metrics": metrics,
        "legacy_ab": {
            "method": ("v1 5-feature gate evaluated on same holdout rows for "
                       "provenance A/B only"),
            "holdout": legacy,
            "holdout_worth": (legacy["right"] + legacy["declined"]
                              - 2 * legacy["wrong_quote"]),
        },
        "model": {"candidate": args.candidate, "features": FEATURES,
                  "weights": weights, "threshold": threshold},
    }
    write_policy(weights, threshold, provenance, out_dir=args.out,
                 conflict_margin=0.02, conflict_match=0.05)
    print("wrote", args.out, "candidate", args.candidate, "threshold", threshold)
    print("holdout", metrics["holdout"], "calibration", metrics["calibration"])


if __name__ == "__main__":
    main()
