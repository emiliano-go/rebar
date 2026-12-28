"""Semantic method ranking via a frozen sentence embedder."""
from __future__ import annotations

import threading
from typing import Any

_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()
#: the model folder of sentence-transformers/all-MiniLM-L6-v2
_MODEL_NAME = "minilm"


def _encode(texts):
    """[len(texts), 384] unit vectors."""
    from model.rust_encoder import embedder
    return embedder(_MODEL_NAME, 160)(list(texts))


def rank_methods(clause: str, methods):
    global _CACHE
    specs = []
    for m in methods:
        desc = str(getattr(m, "description", "") or "")
        if "tool description:" in desc.lower():
            desc = desc.split("Tool description:", 1)[1]
        name = str(getattr(m, "name", "") or "")
        params = ", ".join(getattr(m, "params", []) or [])
        specs.append(f"{name}: {desc[:300]} params={params}"[:500])
    with _LOCK:
        missing = [s for s in specs if s not in _CACHE]
        if missing:
            vecs = _encode(missing)
            for s, v in zip(missing, vecs):
                _CACHE[s] = v
        qv = _encode([str(clause or "")])[0]
        scores = [float(qv @ _CACHE[s]) for s in specs]
    return scores
