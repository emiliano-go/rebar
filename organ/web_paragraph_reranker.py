"""Paragraph-level cross-encoder reranker for the web IRCoT reader.

Trained on open HotpotQA distractor paragraphs (query -> paragraph is a
supporting paragraph) by bench/build_paragraph_reranker_data.py and
training/train_web_paragraph_reranker.py.  At runtime the unit is a
paragraph: chunks that share a parent paragraph are scored once via the
paragraph text, and chunks of the winning paragraphs come first.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple


_MODEL = None
_TOKENIZER = None
_DEVICE = None
_MAX_LEN = 320


def _ckpt_path() -> str:
    return os.environ.get(
        "REBAR_WEB_PARAGRAPH_RERANK_CKPT",
        "models/web_paragraph_reranker/reranker.pt")


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_PARAGRAPH_RERANK", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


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


def score(query: str, texts: Sequence[str],
          batch_size: int = 16) -> List[float]:
    """Relevance probability in [0, 1] for each (query, text) pair."""
    if not texts:
        return []
    model, tok, device = _load()
    import torch
    out: List[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            enc = tok([query] * len(batch), batch, padding=True,
                      truncation=True, max_length=_MAX_LEN,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1)
            out.extend(torch.sigmoid(logits).cpu().tolist())
    return out


def _paragraph_key(p: Any) -> Tuple[str, str, str]:
    url = str(getattr(p, "url", "") or "")
    title = str(getattr(p, "title", "") or "")
    text = str(getattr(p, "text", "") or "")
    parent = str(getattr(p, "parent_text", "") or "")
    # Chunks from one parent paragraph share one key; a standalone sentence
    # passage is its own paragraph.
    return (url, title, parent if parent else text)


def _paragraph_text(key: Tuple[str, str, str]) -> str:
    _url, title, body = key
    return (title + ". " + body).strip() if title else body


def rerank_passages(passages: Sequence[Any], query: str,
                    top_k: int = 12, prefilter: int = 48
                    ) -> List[Any]:
    """Rank paragraphs by cross-encoder score and return best chunks.

    The top ``prefilter`` lexically ranked passages are grouped by parent
    paragraph.  Paragraphs are scored once (no per-chunk cost) and ordered
    by score; chunks within a paragraph keep their lexical order, so the
    chunks of the best paragraph lead and remain the paragraph's strongest.
    """
    if not passages:
        return []
    head = list(passages)[:max(1, prefilter)]
    groups: Dict[Tuple[str, str, str], List[Any]] = {}
    order: List[Tuple[str, str, str]] = []
    for p in head:
        key = _paragraph_key(p)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(p)
    try:
        scores = score(query, [_paragraph_text(k) for k in order])
    except Exception:
        return []
    by_key = {k: float(s) for k, s in zip(order, scores)}
    ranked_keys = sorted(order, key=lambda k: (-by_key[k], order.index(k)))
    out: List[Any] = []
    for key in ranked_keys:
        for p in groups[key]:
            try:
                p.score = by_key[key]
            except Exception:
                pass
            out.append(p)
            if len(out) >= top_k:
                return out
    return out


__all__ = [
    "enabled",
    "score",
    "rerank_passages",
]
