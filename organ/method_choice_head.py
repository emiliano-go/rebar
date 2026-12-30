"""Top-level learned method-choice head for multi-turn tool calls.

This is a head, not an organelle: it owns the *choice* of method from a
catalogue and is trained/evaluated independently of the agent.  Organs pass
a catalogue of function documents and receive ranked names; the head does
not execute, bind arguments, or read benchmark answers.

The model is a small listwise-linear ranker over generic text/schema
features.  It does not use the hand-written verb-family table, the
benchmark episode files, or the BFCL gold calls.  Training data comes from
open function-calling corpora (Glaive/Hermes) and tool *documents* only
(schema descriptions, not episode queries).
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES = (
    "bias",
    "char_jaccard",
    "char_contain_q",
    "char_contain_m",
    "word_jaccard",
    "name_cov",
    "desc_cov",
    "pdesc_cov",
    "param_cov",
    "required_cov",
    "phrase",
    "query_len",
    "name_len",
    "n_params",
    "desc_len",
)

_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "models" / "method_choice_head" / "method_choice_head.npz"


def _stem(word: str) -> str:
    w = str(word).lower()
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ers",
                   "er", "ed", "es", "s"):
        if len(w) - len(suffix) >= 3 and w.endswith(suffix):
            return w[:-len(suffix)]
    return w


def _tokens(text: Any) -> List[str]:
    return [_stem(w) for w in _WORD.findall(str(text or ""))]


def _ngrams(text: Any, n: int = 3) -> set:
    raw = " " + " ".join(_tokens(text)) + " "
    return {raw[i:i + n] for i in range(max(0, len(raw) - n + 1))}


def _spec_function(spec: Any) -> Dict[str, Any]:
    if isinstance(spec, dict):
        fn = spec.get("function")
        return fn if isinstance(fn, dict) else spec
    return {}


def _fields(spec: Any) -> Dict[str, List[str]]:
    fn = _spec_function(spec)
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    param_tokens, pdesc_tokens = [], []
    for pname, meta in props.items():
        param_tokens.extend(_tokens(pname))
        if isinstance(meta, dict):
            pdesc_tokens.extend(_tokens(meta.get("description")))
    desc = str(fn.get("description") or "")
    # Tool docs share a long "This tool belongs to ..." prefix; the method's
    # own prose is after "Tool description:" when present.
    if "tool description:" in desc.lower():
        desc = desc.split("Tool description:", 1)[1]
    return {
        "name": _tokens(fn.get("name")),
        "desc": _tokens(desc),
        "params": param_tokens,
        "pdesc": pdesc_tokens,
        "required": [t for p in (params.get("required") or [])
                     for t in _tokens(p)],
    }


def features(query: str, spec: Any) -> np.ndarray:
    q = _tokens(query)
    qset, qchar = set(q), _ngrams(query)
    d = _fields(spec)
    mset = set(d["name"] + d["desc"] + d["params"] + d["pdesc"])
    mchar = _ngrams(" ".join(d["name"] + d["desc"] + d["params"] + d["pdesc"]))
    inter = len(qchar & mchar)
    union = max(1, len(qchar | mchar))
    name_set, desc_set = set(d["name"]), set(d["desc"])
    pdesc_set, param_set = set(d["pdesc"]), set(d["params"])
    req_set = set(d["required"])
    phrase = 0.0
    if d["name"] and len(q) >= len(d["name"]):
        phrase = 1.0 if any(q[i:i + len(d["name"])] == d["name"]
                            for i in range(len(q) - len(d["name"]) + 1)) else 0.0
    return np.asarray([
        1.0,
        inter / union,
        len(qchar & mchar) / max(1, len(qchar)),
        len(qchar & mchar) / max(1, len(mchar)),
        len(qset & mset) / max(1, len(qset | mset)),
        len(qset & name_set) / max(1, len(name_set)),
        len(qset & desc_set) / max(1, len(desc_set)),
        len(qset & pdesc_set) / max(1, len(pdesc_set)),
        len(qset & param_set) / max(1, len(param_set)),
        len(qset & req_set) / max(1, len(req_set)),
        phrase,
        min(1.0, len(q) / 40.0),
        min(1.0, len(d["name"]) / 10.0),
        min(1.0, len(d["params"]) / 10.0),
        min(1.0, len(d["desc"]) / 80.0),
    ], dtype=np.float64)


class MethodChoiceHead:
    def __init__(self, w=None, b=0.0, mean=None, std=None):
        self.w = None if w is None else np.asarray(w, dtype=np.float64)
        self.b = float(b)
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = None if std is None else np.asarray(std, dtype=np.float64)
        self._cache: Dict[str, Tuple[List[str], np.ndarray]] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.w is not None

    def scores(self, query: str, specs: Dict[str, Any]) -> Dict[str, float]:
        from organ import head_registry as H
        if not H.head_enabled("method_choice_head"):
            return {}
        if not self.available():
            return {}
        names = [str(n) for n in specs]
        if not names:
            return {}
        key = hashlib.sha1(
            (str(query) + "\0" + json.dumps(specs, sort_keys=True,
                                            default=str)).encode("utf-8")
        ).hexdigest()
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            names, X = cached
        else:
            X = np.asarray([features(query, specs[n]) for n in names],
                           dtype=np.float64)
            with self._lock:
                self._cache[key] = (names, X)
                if len(self._cache) > 128:
                    self._cache.pop(next(iter(self._cache)))
        Z = X if self.mean is None else (X - self.mean) / np.maximum(self.std, 1e-6)
        raw = Z @ self.w + self.b
        return {name: float(raw[i]) for i, name in enumerate(names)}

    def rank(self, query: str, specs: Dict[str, Any],
             top_k: Optional[int] = None) -> List[Tuple[str, float]]:
        scored = sorted(self.scores(query, specs).items(),
                        key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k] if top_k is not None else scored

    def method(self, query: str, specs: Dict[str, Any]) -> Optional[str]:
        ranked = self.rank(query, specs, top_k=1)
        return ranked[0][0] if ranked else None

    @classmethod
    def from_weights(cls, path: Optional[Path] = None) -> "MethodChoiceHead":
        raw = os.environ.get("REBAR_METHOD_CHOICE_HEAD_CKPT", "").strip()
        path = Path(raw) if path is None and raw else (path or _DEFAULT)
        try:
            data = np.load(path)
            return cls(w=data["w"], b=float(data["b"]) if "b" in data else 0.0,
                       mean=data["mean"] if "mean" in data else None,
                       std=data["std"] if "std" in data else None)
        except Exception:
            _fell_back()
            return cls()

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path is not None else _DEFAULT
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=np.asarray(self.b),
                 mean=self.mean, std=self.std,
                 features=np.asarray(FEATURE_NAMES))
        return path


_SINGLETON: Optional[MethodChoiceHead] = None
_LOCK = threading.Lock()


def get_method_choice_head() -> MethodChoiceHead:
    global _SINGLETON
    if _SINGLETON is None:
        with _LOCK:
            if _SINGLETON is None:
                _SINGLETON = MethodChoiceHead.from_weights()
    return _SINGLETON


def reset_method_choice_head() -> None:
    global _SINGLETON
    _SINGLETON = None
