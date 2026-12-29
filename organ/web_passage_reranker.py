"""Lazy cross-encoder passage reranker for the web IRCoT reader (Rust encoder)."""
from __future__ import annotations

import math
import os
from typing import Any, List, Sequence

from model.rust_encoder import MODELS, Ranker

_MODEL = None
_MAX_LEN = 320


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_PASSAGE_RERANKER", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _load():
    global _MODEL
    if _MODEL is None:
        _MODEL = Ranker(MODELS / "web_passage_reranker")
    return _MODEL


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    e = math.exp(value)
    return e / (1.0 + e)


def score_pairs(query: str, texts: Sequence[str],
                batch_size: int = 16) -> List[float]:
    model = _load()
    return [_sigmoid(logit) for logit in model(query, list(texts))]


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
