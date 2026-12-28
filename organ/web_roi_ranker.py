"""Lazy decision-1 ROI ranker: (query, coarse DOM region text) -> one logit.

Used by the REBAR_WEB_ROI=2 coarse->fine stage: the ROI text scored here
picks the coarse regions whose sentence children the fine lexical rank then
orders inside.  Checkpoint: REBAR_WEB_ROI_RANKER_CKPT
(default models/web_roi_ranker/ranker.pt).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Sequence

_MODEL = None
_TOKENIZER = None
_DEVICE = None
_MAX_LENGTH = 256


def _ckpt_path() -> str:
    return os.environ.get(
        "REBAR_WEB_ROI_RANKER_CKPT",
        str(Path(__file__).resolve().parents[1] / "models/web_roi_ranker/ranker.pt"))


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_ROI", "0")
    return raw.strip().lower() in ("2", "true", "on", "yes")


def _load():
    global _MODEL, _TOKENIZER, _DEVICE, _MAX_LENGTH
    if _MODEL is not None:
        return _MODEL, _TOKENIZER, _DEVICE
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )
    path = _ckpt_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu")
    base = ckpt.get("base_model",
                    "cross-encoder/ms-marco-MiniLM-L-6-v2")
    _MAX_LENGTH = int(ckpt.get("max_length", 256))
    _TOKENIZER = AutoTokenizer.from_pretrained(base)
    _MODEL = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=1)
    _MODEL.load_state_dict(ckpt["state_dict"], strict=True)
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    return _MODEL, _TOKENIZER, _DEVICE


def score(query: str, texts: Sequence[str]) -> List[float]:
    """Cross-encoder logit for each ROI text against the query."""
    model, tok, device = _load()
    import torch
    out: List[float] = []
    values = [str(t or "") for t in texts]
    with torch.no_grad():
        for i in range(0, len(values), 16):
            batch = values[i:i + 16]
            enc = tok([query] * len(batch), batch, padding=True,
                      truncation=True, max_length=_MAX_LENGTH,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1)
            out.extend(logits.cpu().tolist())
    return out


__all__ = ["enabled", "score"]
