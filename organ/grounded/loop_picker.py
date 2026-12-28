"""The move picker: a logistic scorer over the legal moves of one step, numpy only (no torch on
the serving path). Weights: models_rust_new/loop_picker/picker.json, written by
training/loop/train_picker.py from the step journal. Missing weights mean the rule order in
organ/grounded/loop.py is used, and the trace records "picker": "rules".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from organ.grounded.loop import MAX_MOVES, MAX_SEARCHES, MOVE_KINDS, Move, State
from organ.grounded.loop_memory import BONUS

WEIGHTS = Path(__file__).resolve().parents[2] / "models_rust_new" / "loop_picker" / "picker.json"
FEATURES = len(MOVE_KINDS) + 8


def features(kind: str, arg: str, summary: dict) -> list[float]:
    """One row for a candidate move, from the state summary (the same dict the journal stores)."""
    onehot = [1.0 if kind == k else 0.0 for k in MOVE_KINDS]
    names = summary.get("names", [])
    return onehot + [
        min(len(summary.get("known", [])), 4) / 4,
        min(len(summary.get("missing", [])), 4) / 4,
        summary.get("moves", 0) / MAX_MOVES,
        summary.get("searches", 0) / MAX_SEARCHES,
        1.0 if summary.get("nested") else 0.0,
        1.0 if summary.get("answered") else 0.0,
        1.0 if arg in names else 0.0,
        1.0,
    ]


def load(path: Path | None = None):
    """(weights, source name) or None when no trained picker is on disk."""
    path = path or WEIGHTS
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if len(data["w"]) != FEATURES:
        raise ValueError(f"{path}: {len(data['w'])} weights, the picker needs {FEATURES}")
    return np.asarray(data["w"], dtype=np.float64), f"model:{data.get('version', path.name)}"


def picker_from(path: Path | None = None):
    """A picker function for loop.run, or None (rules). Explicit: the caller knows which it got."""
    loaded = load(path)
    if loaded is None:
        return None
    w, source = loaded

    def pick(st: State, cands: list[Move], want: str | None = None):
        summary = st.summary()
        scores = [float(np.dot(w, features(c.kind, c.arg, summary))) + (BONUS if c.kind == want else 0.0)
                  for c in cands]
        best = max(range(len(cands)), key=lambda i: scores[i])
        return cands[best], source
    return pick
