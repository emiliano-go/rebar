"""Lazy decision-1 chunk ranker: (query, child) -> one logit.

Scores small children for a hop query so the reader sees the right evidence
first.  Enabled via REBAR_WEB_CHUNK_RANKER=1; checkpoint via
REBAR_WEB_CHUNK_RANKER_CKPT (default models/web_chunk_ranker/ranker.pt).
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
        "REBAR_WEB_CHUNK_RANKER_CKPT",
        str(Path(__file__).resolve().parents[1] / "models/web_chunk_ranker/ranker.pt"))


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_CHUNK_RANKER", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no")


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


def score(query: str, passages: Sequence[Any]) -> List[float]:
    """Cross-encoder logit for each passage against the query."""
    model, tok, device = _load()
    import torch
    texts = [str(getattr(p, "text", "") or "") for p in passages]
    out: List[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok([query] * len(texts[i:i + 32]),
                      texts[i:i + 32],
                      padding=True, truncation=True,
                      max_length=_MAX_LENGTH, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1)
            out.extend(logits.cpu().tolist())
    return out


def rerank(query: str, passages: Sequence[Any],
           keep: int = 0) -> List[Any]:
    """Re-sort passages by ranker logit (descending, stable)."""
    if not passages:
        return list(passages)
    scores = score(query, passages)
    ranked = sorted(zip(passages, scores),
                    key=lambda pair: -pair[1])
    out = [p for p, _ in ranked]
    return out[:keep] if keep else out


__all__ = ["enabled", "rerank", "score"]
