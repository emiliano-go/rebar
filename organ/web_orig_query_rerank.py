"""Rank reader passages by the ORIGINAL user question, not the hop sub-question.

REBAR_WEB_ORIG_QUERY_RANK selects the scorer used by the IRCoT reader:
    0 / off (default)  the hop ranker is used unchanged
    ce                 cross-encoder/ms-marco-MiniLM-L-6-v2 (local HF cache)
    para               the repo's web_paragraph_reranker weights

An unknown value, or a scorer whose weights cannot be loaded, raises.
There is no fallback to the hop ranker.
"""
from __future__ import annotations

import os
from typing import Any, List, Sequence

CE_MODEL = os.environ.get(
    "REBAR_WEB_ORIG_QUERY_CE", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_MAX_LEN = 256
_ce = None


def mode() -> str:
    raw = os.environ.get("REBAR_WEB_ORIG_QUERY_RANK", "0").strip().lower()
    if raw in ("", "0", "off", "no", "false"):
        return "0"
    if raw not in ("ce", "para"):
        raise ValueError("REBAR_WEB_ORIG_QUERY_RANK must be 0, ce or para; "
                         "got %r" % raw)
    return raw


def load_ce():
    """Load the cross-encoder or raise; no silent fallback."""
    global _ce
    if _ce is None:
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)
        tok = AutoTokenizer.from_pretrained(CE_MODEL, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            CE_MODEL, local_files_only=True).eval()
        _ce = (tok, model)
    return _ce


def _text(passage: Any) -> str:
    return (str(getattr(passage, "title", "") or "") + "\n"
            + str(getattr(passage, "text", "") or "")).strip()


def ce_scores(question: str, texts: Sequence[str], batch: int = 16) -> List[float]:
    import torch
    tok, model = load_ce()
    out: List[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            part = list(texts[i:i + batch])
            enc = tok([question] * len(part), part, padding=True,
                      truncation=True, max_length=_MAX_LEN,
                      return_tensors="pt")
            out.extend(model(**enc).logits.view(-1).float().tolist())
    return out


def rerank(passages: Sequence[Any], question: str, k: int) -> List[Any]:
    """Top-k of the pool by relevance to the original question."""
    m = mode()
    if m == "0" or not passages:
        return list(passages)
    texts = [_text(p) for p in passages]
    if m == "ce":
        scores = ce_scores(question, texts)
    else:
        from organ import web_paragraph_reranker
        scores = web_paragraph_reranker.score(question, texts)
    if len(scores) != len(passages):
        raise RuntimeError("scorer returned %d scores for %d passages"
                           % (len(scores), len(passages)))
    order = sorted(range(len(passages)), key=lambda i: -float(scores[i]))
    return [passages[i] for i in order][:k]
