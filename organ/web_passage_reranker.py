"""Lazy cross-encoder passage reranker for the web IRCoT reader."""
from __future__ import annotations

import os
from typing import Any, List, Sequence

import numpy as np


#: the model folder scripts/export_web_passage_reranker.py writes
MODEL_NAME = "web_passage_reranker"
MAX_LENGTH = 320
_RANKER = None


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_PASSAGE_RERANKER", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _load():
    global _RANKER
    if _RANKER is None:
        from model.rust_encoder import MODELS, Ranker
        _RANKER = Ranker(MODELS / MODEL_NAME, max_length=MAX_LENGTH)
        # both sides may be long here: cut the longer one first, as in training
        _RANKER.tokenizer.enable_truncation(MAX_LENGTH, strategy="longest_first")
    return _RANKER


def score_pairs(query: str, texts: Sequence[str]) -> List[float]:
    """Relevance in (0, 1) of each text to the query."""
    logits = np.asarray(_load()(query, list(texts)), np.float64)
    return (1.0 / (1.0 + np.exp(-logits))).tolist()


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
