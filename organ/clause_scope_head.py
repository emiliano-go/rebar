"""Top-level learned clause-scope head.

A candidate action mention can be the requested action, a precondition or
condition, a quoted value, or an already-completed action.  This head makes
that decision from the whole clause plus the candidate method name; it is
used before goal synthesis so a subordinate/mode mention is not expanded
into extra calls.  It is a head (not an organelle): trained and evaluated
independently, with a stable text/action interface.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from organ.conversation_head import feature_indices

_DIM = 4096
_LABELS = ["requested", "condition", "mode", "quoted", "done"]
_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "models" / "clause_scope_head" / "clause_scope_head.pt"
_MODEL = None
_META = None
_LOCK = threading.Lock()


def _text(clause: str, action: str) -> str:
    return "%s || action=%s" % (clause, action)


def _load():
    global _MODEL, _META
    if _MODEL is not None:
        return _MODEL, _META
    import torch
    path = os.environ.get("REBAR_CLAUSE_SCOPE_HEAD_CKPT") or _DEFAULT
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ScopeModel(ck["dim"], ck["hidden"], ck["label_sizes"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    _MODEL, _META = model, ck
    return _MODEL, _META


class ScopeModel:
    pass


def _build_model():
    import torch
    class Model(torch.nn.Module):
        def __init__(self, dim, hidden, n_labels):
            super().__init__()
            self.bag = torch.nn.EmbeddingBag(2 * dim, hidden, mode="sum")
            self.net = torch.nn.Sequential(
                torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                torch.nn.Linear(hidden, n_labels))
        def forward(self, indices, offsets):
            return self.net(torch.relu(self.bag(indices, offsets)))
    return Model


try:
    ScopeModel = _build_model()
except Exception:
    ScopeModel = None


def _pack(texts):
    import torch
    flat, offsets = [], []
    for text in texts:
        idx = feature_indices(text)
        offsets.append(len(flat))
        flat.extend(idx)
    return (torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long))


def enabled() -> bool:
    try:
        from organ import head_registry as H
        return H.head_enabled("clause_scope_head")
    except Exception:
        return False


def classify(clause: str, action: str) -> dict:
    if not enabled():
        return {"label": "requested", "probability": 1.0, "probs": {}}
    try:
        import torch
        model, meta = _load()
        idx, offsets = _pack([_text(str(clause or ""), str(action or ""))])
        with torch.no_grad():
            probs = torch.softmax(model(idx, offsets).squeeze(0), dim=-1).tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        labels = meta["labels"]
        return {"label": labels[best], "probability": float(probs[best]),
                "probs": {labels[i]: float(probs[i])
                          for i in range(len(probs))}}
    except Exception:
        return {"label": "requested", "probability": 1.0, "probs": {}}


def threshold() -> float:
    try:
        return float(os.environ.get("REBAR_CLAUSE_SCOPE_THRESHOLD", "0.55"))
    except Exception:
        return 0.55


def is_requested(clause: str, action: str) -> bool:
    result = classify(clause, action)
    if result["label"] == "requested":
        return True
    if result["probability"] >= threshold() and result["label"] in (
            "condition", "mode", "quoted", "done"):
        return False
    return True
