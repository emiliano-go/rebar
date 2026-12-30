"""Schema-conditioned function-calling head.

This head sits on top of the frozen ModernBERT 4-head core.  It uses the
core's description-conditioned tool embeddings to rank offered functions
from serialized JSON schemas, and accepts an optional trained linear
projection (see ``training/train_function_call_head.py``).

The planner still performs copy-first argument binding; this head owns the
schema-conditioned tool-selection decision and exposes the ranked shortlist.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import os
import math
import re
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from organ.cq_core_backend import Q_ID, TOOL_ID, get_cq_backend

DEFAULT_WEIGHTS = "models/function_call_head/function_call_head.npz"
DEFAULT_ARGUMENT_WEIGHTS = "models/function_call_head/argument_head.npz"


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
            # The argument's own prose says what it operates on ("city",
            # "ISO-8601 date"), which is exactly the wording a request
            # reuses.  Kept short: the tag and the name are the strong part.
            pdesc = str(decl.get("description") or "").strip()
            if pdesc:
                tag += " " + pdesc[:120]
            parts.append(tag)
    return " | ".join(parts)[:2000]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, 0.0 for a zero vector or a non-finite result."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    value = float(np.dot(a, b) / (na * nb))
    return value if math.isfinite(value) else 0.0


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
        """Every offered tool, best first, with a finite score."""
        ranked, _used = self.rank_info(query, specs, top_k=top_k)
        return ranked

    def rank_info(
        self,
        query: str,
        specs: Dict[str, Any],
        top_k: Optional[int] = None,
    ) -> Tuple[List[Tuple[str, float]], bool]:
        """Rank tools and say whether the neural CQ encoder produced it.

        The CQ tool router is the evidence when it is available; when the
        backend or the model is missing the ranking degrades to the
        field-weighted lexical shortlist instead of returning nothing.  An
        empty answer used to switch the whole shortlist off in callers that
        fall back to the full catalogue, so "no model" silently meant "no
        ranking at all".  Only an empty catalogue returns [].  The second
        value is False for that lexical fallback, so callers can tell the
        missing-weights case apart from a neural ranking and say/count it.
        """
        if not specs:
            return [], False
        scored: List[Tuple[float, str]] = []
        used_neural = False
        try:
            q = self.embed_query(query)
            scored = [(_cosine(q, self.embed_tool(name, entry)), str(name))
                      for name, entry in specs.items()]
            if scored and max(score for score, _name in scored) > 0.0:
                used_neural = True
        except Exception:
            _fell_back()
            scored = []
        if not used_neural:
            scored = self._lexical_ranking(query, specs)
        with _USAGE_LOCK:
            _USAGE["neural" if used_neural else "lexical"] += 1
        scored.sort(key=lambda item: (-item[0], item[1]))
        if top_k is not None:
            scored = scored[: max(0, int(top_k))]
        return [(name, score) for score, name in scored], used_neural

    @staticmethod
    def _lexical_ranking(
        query: str, specs: Dict[str, Any]
    ) -> List[Tuple[float, str]]:
        """The model-free fallback: the schema surface's field evidence."""
        from core_py.schema_surface import _spec_function, bounded_shortlist

        docs = []
        for key, entry in specs.items():
            docs.append(_spec_dict(entry))
        short = bounded_shortlist(query, docs, k=len(docs), expand_to=len(docs))
        score_list = short.get("score_list") or []
        scores = []
        index = 0
        for doc in docs:
            if not str(_spec_function(doc).get("name") or ""):
                scores.append(0.0)
                continue
            scores.append(float(score_list[index]))
            index += 1
        return [(score, str(key)) for score, key in zip(scores, specs)]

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
            _fell_back()
            projection = None
        return cls(backend=backend, projection=projection)


_USAGE: Dict[str, int] = {"neural": 0, "lexical": 0}
_USAGE_LOCK = threading.Lock()


def tool_head_usage() -> Dict[str, int]:
    """How many rankings used the neural head vs the lexical fallback."""
    with _USAGE_LOCK:
        return dict(_USAGE)


def reset_tool_head_usage() -> None:
    with _USAGE_LOCK:
        _USAGE.update({"neural": 0, "lexical": 0})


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


_ARG_KIND_BUCKETS = 16


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def _value_norm(value: Any) -> str:
    text = str(value).strip().strip("'\"").lower()
    try:
        num = float(text.replace(",", ""))
        if num.is_integer():
            return str(int(num))
        return str(num)
    except Exception:
        _fell_back()
        return re.sub(r"\s+", " ", text)


def argument_features(
    query: str,
    field: str,
    decl: Any,
    candidate: Dict[str, Any],
    required: bool,
) -> List[float]:
    """Stable feature vector for one (field, candidate) pair."""
    decl = decl if isinstance(decl, dict) else {}
    q = query or ""
    qlow = q.lower()
    text = str(candidate.get("value", ""))
    start = int(candidate.get("start") or 0)
    end = int(candidate.get("end") or start + len(text))
    qlen = max(1, len(q))
    score = float(candidate.get("score") or 0.0)
    kind = str(candidate.get("kind") or "")
    field_text = ("%s %s" % (field, decl.get("description") or "")).strip()
    ftoks = set(_tokens(field_text))
    vtoks = set(_tokens(text))
    overlap = len(ftoks & vtoks) / max(1, len(vtoks))
    before = 0.0
    after = 0.0
    for tok in _tokens(field):
        for m in re.finditer(re.escape(tok), qlow):
            if m.end() <= start:
                before = max(before, 1.0 / (1.0 + (start - m.end()) / 20.0))
            elif m.start() >= end:
                after = max(after, 1.0 / (1.0 + (m.start() - end) / 20.0))
    typ = str(decl.get("type") or "any").lower()
    if typ in ("integer", "int", "number", "float"):
        type_match = 1.0 if kind in (
            "number", "year", "money", "unit", "temperature", "rating_num",
            "party_num", "rating_den"
        ) else 0.0
    elif typ in ("boolean", "bool"):
        type_match = 1.0 if kind == "bool" else 0.0
    elif typ in ("array", "list", "tuple"):
        type_match = 1.0 if kind in ("list", "kv") else 0.0
    else:
        type_match = 1.0 if kind in (
            "code", "title", "enum", "place", "person", "temporal", "date",
            "time", "topic", "owner", "type", "service", "cuisine", "venue",
            "condition", "hobby", "artist", "playlist", "series", "code"
        ) else 0.0
    enum = decl.get("enum")
    enum_match = 1.0 if isinstance(enum, list) and any(
        _value_norm(x) == _value_norm(text) for x in enum
    ) else 0.0
    bucket = abs(hash(kind)) % _ARG_KIND_BUCKETS
    base = [
        1.0,
        score / 5.0,
        math.log1p(abs(score)),
        min(1.0, len(text) / 40.0),
        start / qlen,
        end / qlen,
        type_match,
        1.0 if required else 0.0,
        before,
        after,
        overlap,
        1.0 if any(ch.isdigit() for ch in text) else 0.0,
        1.0 if any(ch.isdigit() for ch in field_text) else 0.0,
        enum_match,
    ]
    base.extend(1.0 if i == bucket else 0.0 for i in range(_ARG_KIND_BUCKETS))
    return base


class SchemaArgumentHead:
    """Logistic candidate scorer for schema-declared argument fields."""

    def __init__(self, w: Optional[np.ndarray] = None, b: float = 0.0,
                 mean: Optional[np.ndarray] = None,
                 std: Optional[np.ndarray] = None, threshold: float = 0.7):
        self.w = None if w is None else np.asarray(w, dtype=np.float32)
        self.b = float(b)
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)
        self.threshold = float(threshold)

    def _prob(self, x: List[float]) -> float:
        if self.w is None:
            # conservative fallback: prefer anchored, high-reader-score spans
            return 1.0 / (1.0 + math.exp(-min(20.0, max(-20.0,
                0.5 * x[1] + 0.4 * x[2] + x[7] + 0.7 * x[8] + 0.5 * x[13]))))
        arr = np.asarray(x, dtype=np.float32)
        if self.mean is not None:
            arr = arr - self.mean
        if self.std is not None:
            arr = arr / np.maximum(self.std, 1e-6)
        z = float(np.dot(self.w, arr) + self.b)
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def rank(
        self,
        query: str,
        field: str,
        decl: Any,
        candidates: Sequence[Dict[str, Any]],
        required: bool,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        out = []
        for cand in candidates:
            out.append((
                self._prob(argument_features(query, field, decl, cand, required)),
                cand,
            ))
        out.sort(key=lambda item: item[0], reverse=True)
        return out

    def best(
        self,
        query: str,
        field: str,
        decl: Any,
        candidates: Sequence[Dict[str, Any]],
        required: bool,
    ) -> Optional[Dict[str, Any]]:
        ranked = self.rank(query, field, decl, candidates, required)
        if not ranked:
            return None
        score, cand = ranked[0]
        if score < self.threshold:
            return None
        # refuse a near tie: two candidates that the model cannot separate
        if len(ranked) > 1 and score - ranked[1][0] < 0.08:
            return None
        return cand

    @classmethod
    def from_weights(cls, path: Optional[Path] = None) -> "SchemaArgumentHead":
        if path is None:
            raw = os.environ.get("REBAR_ARG_HEAD_WEIGHTS", "").strip()
            path = Path(raw) if raw else Path(DEFAULT_ARGUMENT_WEIGHTS)
        try:
            if Path(path).is_file():
                data = np.load(path)
                return cls(
                    w=data.get("w"), b=float(data.get("b", 0.0)),
                    mean=data.get("mean"), std=data.get("std"),
                    threshold=float(data.get("threshold", 0.7)),
                )
        except Exception:
            _fell_back()
            pass
        return cls()


_ARG_SINGLETON: Optional[SchemaArgumentHead] = None
_ARG_LOCK = threading.Lock()


def get_argument_head() -> SchemaArgumentHead:
    global _ARG_SINGLETON
    if _ARG_SINGLETON is None:
        with _ARG_LOCK:
            if _ARG_SINGLETON is None:
                _ARG_SINGLETON = SchemaArgumentHead.from_weights()
    return _ARG_SINGLETON


def reset_argument_head() -> None:
    global _ARG_SINGLETON
    with _ARG_LOCK:
        _ARG_SINGLETON = None
