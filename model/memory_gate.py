"""Memory gate: decide whether a user message is a fact, a correction, chit-chat or other.

    from model.memory_gate import classify
    label, confidence = classify("i live in leeds")   # ("fact_statement", 0.99)

Labels: fact_statement, correction, chit_chat, other.  Only fact_statement and
correction should reach the memory store; chit_chat and other must not be saved.

The model is frozen intfloat/e5-small-v2 (loaded from the local Hugging Face
cache only) plus a one-hidden-layer head trained by training/memory_gate/train_gate.py
and saved in models/memory_gate/ (head.npz, meta.json).  A message gets a
label other than "other" only when its top class clears that class's
calibrated threshold in meta.json; otherwise the result is ("other", p_other).

Nothing is swallowed: a missing head or encoder raises.  The module imports
torch lazily, on the first call.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
HEAD_DIR = Path(os.environ.get("REBAR_MEMORY_GATE_DIR")
                or _ROOT / "models" / "memory_gate")
ENCODER_ID = "intfloat/e5-small-v2"
OTHER = "other"

_STATE: dict = {}


def _load() -> dict:
    if _STATE:
        return _STATE
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    meta = json.loads((HEAD_DIR / "meta.json").read_text(encoding="utf-8"))
    weights = np.load(HEAD_DIR / "head.npz")
    encoder = os.environ.get("REBAR_MEMORY_GATE_ENCODER") or ENCODER_ID
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    model = AutoModel.from_pretrained(encoder, local_files_only=True).eval()
    _STATE.update({
        "np": np, "torch": torch, "tokenizer": tokenizer, "model": model,
        "labels": meta["labels"], "thresholds": meta["thresholds"],
        "W1": weights["W1"], "b1": weights["b1"],
        "W2": weights["W2"], "b2": weights["b2"],
        "other_index": meta["labels"].index(OTHER),
    })
    return _STATE


def probabilities(text: str) -> dict[str, float]:
    """Probability of each label for one message."""
    if not isinstance(text, str):
        raise TypeError("classify takes a str")
    st = _load()
    torch, np = st["torch"], st["np"]
    batch = st["tokenizer"](["query: " + text], padding=True, truncation=True,
                            max_length=96, return_tensors="pt")
    with torch.no_grad():
        hidden = st["model"](**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vec = torch.nn.functional.normalize(pooled, p=2, dim=1)[0].float().cpu().numpy()
    h = np.maximum(vec @ st["W1"] + st["b1"], 0.0)
    z = h @ st["W2"] + st["b2"]
    z = z - z.max()
    e = np.exp(z)
    p = e / e.sum()
    return {lab: float(p[i]) for i, lab in enumerate(st["labels"])}


def classify(text: str) -> tuple[str, float]:
    """(label, confidence) for one message.

    The label is the top class if its probability clears its calibrated
    threshold; otherwise it is "other" with that label's probability.
    """
    if not isinstance(text, str):
        raise TypeError("classify takes a str")
    if not text.strip():
        return OTHER, 1.0
    st = _load()
    probs = probabilities(text)
    top = max(probs, key=probs.get)
    if top != OTHER and probs[top] >= st["thresholds"][top]:
        return top, probs[top]
    return OTHER, probs[OTHER]
