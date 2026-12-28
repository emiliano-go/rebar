"""Lazy cross-encoder passage reranker for the web IRCoT reader."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional, Sequence


_MODEL = None
_TOKENIZER = None
_DEVICE = None
_MAX_LEN = 320


def _ckpt_path() -> str:
    return os.environ.get(
        "REBAR_WEB_PASSAGE_RERANKER_CKPT",
        str(Path(__file__).resolve().parents[1] / "models/web_passage_reranker/reranker.pt"))


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_PASSAGE_RERANKER", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _load():
    global _MODEL, _TOKENIZER, _DEVICE, _MAX_LEN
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
    _MAX_LEN = int(ckpt.get("max_length", 320))
    _TOKENIZER = AutoTokenizer.from_pretrained(base)
    _MODEL = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=1)
    _MODEL.load_state_dict(ckpt["state_dict"], strict=True)
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    return _MODEL, _TOKENIZER, _DEVICE


def score_pairs(query: str, texts: Sequence[str],
                batch_size: int = 16) -> List[float]:
    model, tok, device = _load()
    import torch
    out: List[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i:i + batch_size])
            enc = tok([query] * len(batch), batch, padding=True,
                      truncation=True, max_length=_MAX_LEN,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1)
            out.extend(torch.sigmoid(logits).cpu().tolist())
    return out


def rerank_passages(passages: Sequence[Any], query: str,
                    top_k: int = 8, prefilter: int = 24) -> List[Any]:
    """Rerank the lexical top candidates and return the best top_k."""
    if not passages:
        return []
    lexical = sorted(
        passages, key=lambda p: (-float(getattr(p, "score", 0.0)),
                                 int(getattr(p, "rank", 0)),
                                 getattr(p, "text", "")))[:prefilter]
    scores = score_pairs(query, [getattr(p, "text", "") for p in lexical])
    for passage, score in zip(lexical, scores):
        passage.score = float(score)
    return sorted(
        lexical, key=lambda p: (-float(getattr(p, "score", 0.0)),
                                int(getattr(p, "rank", 0)),
                                getattr(p, "text", "")))[:top_k]


__all__ = [
    "enabled",
    "rerank_passages",
    "score_pairs",
]
