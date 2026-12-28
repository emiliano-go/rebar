"""Fit the loop's move picker from its own step journal (no benchmark data, no gold answers).

Each step of a run is a row: the features of the move the loop chose, from the state it saw before
that move. The label is the check: 1 when the move's check passed and the run ended "done" (its
answer was quoted or computed and every check held), 0 otherwise. Gold answers are never read.

Usage: train_picker.py JOURNAL_DIR [JOURNAL_DIR ...] --out models_rust_new/loop_picker/picker.json
Only journals from dev runs are accepted: any path with "test" or "recall" in it is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from organ.grounded.loop import LAST_RESORT  # noqa: E402
from organ.grounded.loop_picker import FEATURES, features  # noqa: E402


def rows(paths: list[Path]):
    by_run: dict[str, list[dict]] = {}
    finals: dict[str, str] = {}
    for path in paths:
        for line in (path / "steps.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if "chosen" in rec:
                by_run.setdefault(rec["run"], []).append(rec)
            else:
                finals[rec["run"]] = rec["final"]
    X, y = [], []
    for run, steps in by_run.items():
        done = finals.get(run) == "done"
        for rec in steps:
            kind, arg = rec["chosen"]
            if kind in LAST_RESORT:      # never scored (organ/grounded/loop.py)
                continue
            ok = rec["outcome"] == "ok" and done
            X.append(features(kind, arg, rec["state"]))
            y.append(1.0 if ok else 0.0)
    return np.asarray(X, dtype=np.float64), np.asarray(y)


def fit(X, y, l2=1e-2, steps=3000, lr=0.5):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (p - y) / len(y) + l2 * w
        w -= lr * grad
    return w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("journals", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for j in args.journals:
        if any(k in str(j).lower() for k in ("test", "recall")):
            raise SystemExit(f"refused: {j} is not a dev journal")
    X, y = rows(args.journals)
    if len(y) < 20 or y.min() == y.max():
        raise SystemExit(f"not enough labelled steps ({len(y)} rows, positives {int(y.sum())})")
    w = fit(X, y)
    acc = float((((X @ w) > 0) == (y > 0.5)).mean())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"w": w.tolist(), "version": f"dev-{len(y)}rows", "features": FEATURES,
                                    "train_accuracy": round(acc, 4), "positives": int(y.sum())}, indent=1))
    print(f"rows {len(y)} positives {int(y.sum())} train_accuracy {acc:.3f} -> {args.out}")
