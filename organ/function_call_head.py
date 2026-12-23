"""Schema-conditioned function-calling head.

This head sits on top of the frozen ModernBERT 4-head core.  It uses the
core's description-conditioned tool embeddings to rank offered functions
from serialized JSON schemas, and accepts an optional trained linear
projection (see ``training/train_function_call_head.py``).

The planner still performs copy-first argument binding; this head owns the
schema-conditioned tool-selection decision and exposes the ranked shortlist.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from organ.cq_core_backend import Q_ID, TOOL_ID, get_cq_backend

DEFAULT_WEIGHTS = "models/function_call_head/function_call_head.npz"


def _spec_dict(entry: Any) -> Dict[str, Any]:
    if isinstance(entry, tuple) and entry:
        entry = entry[0]
    return entry if isinstance(entry, dict) else {}


def _schema_text(name: str, entry: Any) -> str:
    spec = _spec_dict(entry)
    params = spec.get("parameters")
    parts: List[str] = [str(spec.get("name") or name)]
    desc = str(spec.get("description") or "").strip()
    if desc:
        parts.append(desc)
    if isinstance(params, dict):
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        for field, decl in props.items():
            decl = decl if isinstance(decl, dict) else {}
            typ = decl.get("type") or "any"
            tag = "%s:%s%s" % (
                field,
                typ,
                "*" if field in required else "",
            )
            enum = decl.get("enum")
            if isinstance(enum, list) and enum:
                tag += "[" + "|".join(str(x) for x in enum[:12]) + "]"
            parts.append(tag)
    return " | ".join(parts)[:2000]


class SchemaFunctionCallHead:
    """Neural schema-conditioned tool selector with optional projection."""

    def __init__(
        self,
        backend: Any = None,
        projection: Optional[np.ndarray] = None,
    ) -> None:
        self.backend = backend
        self.projection = None if projection is None else np.asarray(projection, dtype=np.float32)
        self._cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _ensure_backend(self) -> Any:
        if self.backend is None:
            self.backend = get_cq_backend()
        return self.backend

    def embed_query(self, query: str) -> np.ndarray:
        backend = self._ensure_backend()
        if backend is None:
            raise RuntimeError("CQ backend unavailable")
        vec = np.asarray(
            backend.embed_tool_text(query, prefix_id=Q_ID), dtype=np.float32
        )
        if self.projection is not None and self.projection.size:
            p = self.projection
            if p.shape == (vec.shape[0], vec.shape[0]):
                vec = p @ vec
            elif p.shape == (vec.shape[0],):
                vec = p * vec
        return vec

    def embed_tool(self, name: str, entry: Any) -> np.ndarray:
        text = _schema_text(name, entry)
        with self._lock:
            cached = self._cache.get(text)
        if cached is not None:
            return cached
        backend = self._ensure_backend()
        if backend is None:
            raise RuntimeError("CQ backend unavailable")
        vec = np.asarray(
            backend.embed_tool_text(text, prefix_id=TOOL_ID), dtype=np.float32
        )
        with self._lock:
            if len(self._cache) >= 20000:
                self._cache.clear()
            self._cache[text] = vec
        return vec

    def rank(
        self,
        query: str,
        specs: Dict[str, Any],
        top_k: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        if not specs:
            return []
        try:
            q = self.embed_query(query)
            scored = []
            for name, entry in specs.items():
                t = self.embed_tool(name, entry)
                scored.append((float(np.dot(q, t)), name))
            scored.sort(reverse=True)
            if top_k is not None:
                scored = scored[: max(0, int(top_k))]
            return [(name, score) for score, name in scored]
        except Exception:
            return []

    def shortlist(
        self,
        query: str,
        specs: Dict[str, Any],
        top_k: int = 1,
    ) -> List[str]:
        return [name for name, _ in self.rank(query, specs, top_k=top_k)]

    @classmethod
    def from_weights(
        cls,
        path: Optional[Path] = None,
        backend: Any = None,
    ) -> "SchemaFunctionCallHead":
        if path is None:
            raw = os.environ.get("REBAR_FC_HEAD_WEIGHTS", "").strip()
            path = Path(raw) if raw else Path(DEFAULT_WEIGHTS)
        projection = None
        try:
            if Path(path).is_file():
                data = np.load(path)
                key = "A" if "A" in data else list(data.keys())[0]
                projection = np.asarray(data[key], dtype=np.float32)
        except Exception:
            projection = None
        return cls(backend=backend, projection=projection)


_SINGLETON: Optional[SchemaFunctionCallHead] = None
_SINGLETON_LOCK = threading.Lock()


def get_function_call_head() -> SchemaFunctionCallHead:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = SchemaFunctionCallHead.from_weights()
    return _SINGLETON


def reset_function_call_head() -> None:
    global _SINGLETON
    with _SINGLETON_LOCK:
        _SINGLETON = None
