"""Supervised method selector: which function does a clause mean?

One clause of a request can be served by many methods of the turn's
catalogue, and the hand-weighted overlap in the multi-turn planner is a
fixed rule.  This organ learns the weights instead: each ``(clause,
function)`` pair becomes a small evidence vector - the CQ tool head's
query/tool cosine, the field-weighted lexical shortlist score, BM25 over the
schema text, name/description/parameter overlap, phrase and required-parameter
coverage, and optionally the multi-turn matcher's own ranking as a prior -
and a linear model trained on Savant function-calling rows ranks the
catalogue.

The organ is inference only: training lives in
``training/train_method_select.py`` and the weights are a ``.npz`` saved next
to this module (``REBAR_METHOD_SELECT_WEIGHTS`` overrides the path).  A
missing CQ backend is not fatal: the embedding features report themselves as
unavailable (``cq_ok`` 0) and the rest of the evidence still ranks.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import hashlib
import json
import math
import os
import re
import threading
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core_py.schema_surface import (
    bounded_shortlist,
    match_tokens,
    name_tokens,
)

_SHIPPED_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / \
    "method_select" / "method_select.npz"
DEFAULT_WEIGHTS = (_SHIPPED_WEIGHTS
                   if _SHIPPED_WEIGHTS.is_file()
                   else Path(__file__).with_name("method_select.npz"))

#: One entry per column of ``MethodSelector.feature_matrix``.  Order is the
#: model's contract: a saved weight vector is meaningless without it.
FEATURE_NAMES = (
    "bias",
    "cq_cos",          # CQ tool-head cosine(query, method)
    "cq_ok",           # 1 when the CQ head produced an embedding
    "lex",             # bounded_shortlist score, max-normalised per catalogue
    "lex_rr",          # reciprocal rank of the lexical shortlist
    "bm25",            # Okapi BM25 over the schema text, max-normalised
    "name_cov",        # share of the method's name words the clause says
    "name_hits",       # capped count of shared name words
    "desc_cov",        # share of the clause's words found in the description
    "param_cov",       # share of the method's parameter names the clause says
    "pdesc_cov",       # share of the clause's words found in parameter prose
    "phrase",          # the full method name appears as a contiguous phrase
    "req_cov",         # share of required parameter names the clause says
    "name_len",        # name length in words (a prior: short names win ties)
    "n_params",        # declared parameters
    "prior",           # hand-matcher score for the method, max-normalised
    "prior_rr",        # reciprocal rank in the hand matcher's order
)

#: Auxiliary calls that observe or resolve state for another call.  They
#: are real methods, but a clause rarely *means* one of them unless it asks
#: to observe something; otherwise they crowd out the action it requested.
_OBSERVATION_VERBS = frozenset({"display", "check", "show", "inspect",
                                "view", "monitor"})
_OBSERVATION_CUE = re.compile(
    r"\b(?:check|display|show|view|inspect|monitor|read|see|tell|list|"
    r"verify|ensure|status|level|pressure|condition|time|symbol|ticker|"
    r"current|now|state|mode|report)\b", re.I)


def auxiliary_role(spec: Any) -> str:
    """``observation`` / ``provider`` for an auxiliary method, else ``""``.

    Derived from the method's own name, not a benchmark list: a name that
    leads with an observation verb (``displayCarStatus``,
    ``check_tire_pressure``), an ambient clock lookup (``get_current_time``),
    or a by-name resolver (``get_symbol_by_name``) is auxiliary.
    """
    fn = _spec_function(spec)
    tokens = name_tokens(fn.get("name"))
    if not tokens:
        return ""
    if tokens[0] in _OBSERVATION_VERBS:
        return "observation"
    if "current" in tokens and "time" in tokens:
        return "observation"
    if "by" in tokens and "name" in tokens:
        return "provider"
    return ""


def _mentions_observation(query: str) -> bool:
    return bool(_OBSERVATION_CUE.search(str(query or "")))


_BM25_K1 = 1.2
_BM25_B = 0.75
_WORD = re.compile(r"[a-z0-9]+")

#: The CQ encoder is the expensive part of a ranking (one forward pass per
#: text), so its outputs are kept: query vectors by text, and whole feature
#: matrices by (query, catalogue, prior).  A multi-turn agent ranks the same
#: turn text once per clause and often ranks it twice per clause (once to
#: inspect the evidence, once to score), so both repeats are exact hits.
#: The bounds only cap memory: 1024 query vectors is a few megabytes, 8
#: matrices are the in-flight turn and its neighbours.
_QUERY_CACHE_MAX = 1024
_FEATURE_CACHE_MAX = 8


def _spec_function(spec: Any) -> Dict[str, Any]:
    """A function document, whether given raw or wrapped in ``{"function"}``."""
    if isinstance(spec, dict):
        fn = spec.get("function")
        if isinstance(fn, dict):
            return fn
        return spec
    return {}


def _text_tokens(text: Any) -> List[str]:
    return match_tokens(text)


def _method_fields(spec: Any) -> Dict[str, List[str]]:
    """The method's evidence as token lists per field."""
    fn = _spec_function(spec)
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    param_tokens: List[str] = []
    pdesc_tokens: List[str] = []
    for pname, meta in props.items():
        param_tokens.extend(name_tokens(pname))
        if isinstance(meta, dict):
            pdesc_tokens.extend(_text_tokens(meta.get("description")))
    return {
        "name": name_tokens(fn.get("name")),
        "desc": _text_tokens(fn.get("description")),
        "params": param_tokens,
        "pdesc": pdesc_tokens,
        "required": [t for p in (params.get("required") or [])
                     for t in name_tokens(p)],
    }


class _BM25:
    """Okapi BM25 over one catalogue, the classic field-agnostic baseline."""

    def __init__(self, docs: Dict[str, List[str]]) -> None:
        self.docs = docs
        self.n = len(docs)
        self.avg = (sum(len(d) for d in docs.values()) / self.n) if self.n else 0.0
        self.df: Counter = Counter()
        for doc in docs.values():
            self.df.update(set(doc))

    def scores(self, query: Sequence[str]) -> Dict[str, float]:
        out = {}
        k1, b = _BM25_K1, _BM25_B
        for name, doc in self.docs.items():
            counts = Counter(doc)
            value = 0.0
            for token in query:
                tf = counts.get(token, 0)
                if not tf:
                    continue
                idf = math.log(1.0 + (self.n - self.df[token] + 0.5)
                               / (self.df[token] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (len(doc) / (self.avg or 1.0)))
                value += idf * tf * (k1 + 1.0) / denom
            out[name] = value
        return out


def _contains_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    phrase = tuple(phrase or ())
    if not phrase:
        return False
    n = len(phrase)
    return any(tuple(tokens[i:i + n]) == phrase
               for i in range(len(tokens) - n + 1))


def _normalise(values: Dict[str, float]) -> Dict[str, float]:
    top = max(values.values() or [0.0])
    if top <= 0.0:
        return {name: 0.0 for name in values}
    return {name: value / top for name, value in values.items()}


class MethodSelector:
    """Linear evidence ranker over one turn's method catalogue."""

    def __init__(
        self,
        w: Optional[np.ndarray] = None,
        b: float = 0.0,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        head: Any = None,
    ) -> None:
        self.w = None if w is None else np.asarray(w, dtype=np.float64)
        self.b = float(b)
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = None if std is None else np.asarray(std, dtype=np.float64)
        self.head = head
        self._lock = threading.Lock()
        self._query_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._feature_cache: "OrderedDict[tuple, tuple]" = OrderedDict()

    # -- evidence ----------------------------------------------------------
    def _head(self) -> Any:
        if self.head is None:
            from organ.function_call_head import get_function_call_head
            with self._lock:
                if self.head is None:
                    self.head = get_function_call_head()
        return self.head

    def _embed_query(self, query: str) -> np.ndarray:
        """The CQ query vector, computed once per distinct text."""
        with self._lock:
            cached = self._query_cache.get(query)
            if cached is not None:
                self._query_cache.move_to_end(query)
                return cached
        vec = np.asarray(self._head().embed_query(query), dtype=np.float64)
        with self._lock:
            self._query_cache[query] = vec
            while len(self._query_cache) > _QUERY_CACHE_MAX:
                self._query_cache.popitem(last=False)
        return vec

    def _cq_scores(
        self, query: str, specs: Dict[str, Any]
    ) -> Optional[Dict[str, float]]:
        """CQ cosine per method, or None when the backend is unavailable."""
        try:
            head = self._head()
            q = self._embed_query(query)
            nq = float(np.linalg.norm(q))
            if nq <= 0.0:
                return None
            out = {}
            for name, spec in specs.items():
                t = np.asarray(head.embed_tool(name, spec), dtype=np.float64)
                nt = float(np.linalg.norm(t))
                out[name] = float(np.dot(q, t) / (nq * nt)) if nt > 0 else 0.0
            return out
        except Exception:
            _fell_back()
            return None

    @staticmethod
    def _catalogue_key(specs: Dict[str, Any]) -> str:
        """Identity of a catalogue for the feature memo.

        Everything the features read is hashed: the entry name and the
        function document, so a spec that changes in any field cannot reuse
        a matrix computed for the old one.
        """
        digest = hashlib.sha1()
        for name, spec in specs.items():
            digest.update(str(name).encode("utf-8"))
            digest.update(b"\0")
            digest.update(json.dumps(spec, sort_keys=True,
                                     default=str).encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()

    def feature_matrix(
        self, query: str, specs: Dict[str, Any],
        prior: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """One row of evidence per method of the catalogue.

        ``prior`` optionally supplies another selector's scores (the
        multi-turn matcher's hand-weighted ranking); they become two more
        columns so the trained model can learn how far to trust it.  Without
        it those columns are zero - a model trained with them is still
        usable, just blind to the prior.
        """
        names = [str(n) for n in specs]
        if not names:
            return [], np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
        key = (query, self._catalogue_key(specs),
               tuple(sorted((prior or {}).items())))
        with self._lock:
            cached = self._feature_cache.get(key)
            if cached is not None:
                self._feature_cache.move_to_end(key)
                return list(cached[0]), cached[1].copy()
        q_tokens = _text_tokens(query)
        q_set = set(q_tokens)
        docs = {name: _method_fields(specs[name]) for name in names}

        cq = self._cq_scores(query, specs)
        lex = bounded_shortlist(query, [_spec_function(specs[n]) for n in names],
                                k=len(names), expand_to=len(names))
        lex_scores = {k: max(0.0, float(v))
                      for k, v in (lex.get("scores") or {}).items()}
        if lex.get("weak"):
            # grammar-only overlap ("is", "to") is not method evidence
            lex_scores = {name: 0.0 for name in names}
        lex_norm = _normalise(lex_scores)
        lex_order = sorted(names, key=lambda n: (-lex_scores.get(n, 0.0), n))
        lex_rank = {name: i + 1 for i, name in enumerate(lex_order)}

        bm = _BM25({name: (d["name"] + d["desc"] + d["params"] + d["pdesc"])
                    for name, d in docs.items()})
        bm_norm = _normalise(bm.scores(q_tokens))
        prior_scores = {k: max(0.0, float(v)) for k, v in (prior or {}).items()}
        prior_norm = _normalise(prior_scores)
        prior_order = sorted(names, key=lambda n: (-prior_scores.get(n, 0.0), n))
        prior_rank = {name: i + 1 for i, name in enumerate(prior_order)}

        rows = []
        for name in names:
            d = docs[name]
            name_set = set(d["name"])
            desc_set = set(d["desc"])
            param_set = set(d["params"])
            pdesc_set = set(d["pdesc"])
            req_set = set(d["required"])
            rows.append([
                1.0,
                float(cq.get(name, 0.0)) if cq else 0.0,
                1.0 if cq else 0.0,
                lex_norm.get(name, 0.0),
                1.0 / lex_rank.get(name, len(names) + 1),
                bm_norm.get(name, 0.0),
                len(q_set & name_set) / max(1, len(name_set)),
                min(3, len(q_set & name_set)) / 3.0,
                len(q_set & desc_set) / max(1, len(q_set)),
                len(q_set & param_set) / max(1, len(param_set)),
                len(q_set & pdesc_set) / max(1, len(q_set)),
                1.0 if _contains_phrase(q_tokens, d["name"]) else 0.0,
                len(q_set & req_set) / max(1, len(req_set)),
                len(d["name"]) / 10.0,
                len(param_set) / 10.0,
                prior_norm.get(name, 0.0),
                (1.0 / prior_rank[name]) if prior_scores.get(name) else 0.0,
            ])
        X = np.asarray(rows, dtype=np.float64)
        with self._lock:
            self._feature_cache[key] = (names, X)
            while len(self._feature_cache) > _FEATURE_CACHE_MAX:
                self._feature_cache.popitem(last=False)
        return list(names), X.copy()

    # -- inference ---------------------------------------------------------
    def scores(self, query: str, specs: Dict[str, Any],
               prior: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        names, X = self.feature_matrix(query, specs, prior=prior)
        if not names:
            return {}
        if self.w is None:
            # untrained: the CQ cosine when it exists, else lexical evidence
            col = FEATURE_NAMES.index("cq_cos") if any(X[:, 1]) \
                else FEATURE_NAMES.index("lex")
            return {name: float(X[i, col]) for i, name in enumerate(names)}
        Z = X
        if self.mean is not None:
            Z = Z - self.mean
        if self.std is not None:
            Z = Z / np.maximum(self.std, 1e-6)
        raw = Z @ self.w + self.b
        return {name: float(raw[i]) for i, name in enumerate(names)}

    def rank(
        self, query: str, specs: Dict[str, Any], top_k: Optional[int] = None,
        prior: Optional[Dict[str, float]] = None,
        demote_auxiliary: bool = False,
    ) -> List[Tuple[str, float]]:
        """Methods of ``specs`` for one request, best first.

        ``query`` should be the whole request the method has to serve, not a
        fragment: when a turn is split into clauses, passing the full turn as
        the query (the gold set is the turn's call set) measured any-gold@6
        98-100% on BFCL multi-turn against 81.5% for the clause alone, and
        per-gold top-1 32.6% against 25.4%.

        With ``demote_auxiliary`` an observation/provider method is ranked
        below the primary methods unless the clause explicitly asks to
        observe or resolve something.  The candidate stays in the list, so
        a shortlist can still offer it to the planner; it just no longer
        wins a clause that never requested it.
        """
        scored = sorted(self.scores(query, specs, prior=prior).items(),
                        key=lambda kv: (-kv[1], kv[0]))
        if demote_auxiliary and not _mentions_observation(query) \
                and scored and auxiliary_role(specs.get(scored[0][0])):
            # Only the top pick is demoted: the auxiliary method stays near
            # the front (rank 2) so a shortlist still offers it when the
            # planner needs an observation like displayCarStatus.
            first_primary = next(
                (i for i, (name, _score) in enumerate(scored)
                 if not auxiliary_role(specs.get(name))), None)
            if first_primary is not None:
                primary = scored.pop(first_primary)
                scored.insert(1 if first_primary else 0, primary)
                scored.insert(0, scored.pop(1))
        if top_k is not None:
            scored = scored[: max(0, int(top_k))]
        return scored

    def shortlist(self, query: str, specs: Dict[str, Any],
                  top_k: int = 6,
                  prior: Optional[Dict[str, float]] = None,
                  demote_auxiliary: bool = False) -> List[str]:
        return [name for name, _score in self.rank(
            query, specs, top_k, prior=prior,
            demote_auxiliary=demote_auxiliary)]

    # -- persistence -------------------------------------------------------
    @classmethod
    def from_weights(cls, path: Optional[Path] = None) -> "MethodSelector":
        raw = os.environ.get("REBAR_METHOD_SELECT_WEIGHTS", "").strip()
        path = Path(raw) if path is None and raw else (path or DEFAULT_WEIGHTS)
        try:
            data = np.load(path)
            mean = data["mean"] if "mean" in data else None
            std = data["std"] if "std" in data else None
            # np.savez turns None into an object array; a scalar object is
            # not a real statistic, so treat it as absent
            if mean is not None and np.asarray(mean).dtype == object:
                mean = None
            if std is not None and np.asarray(std).dtype == object:
                std = None
            return cls(w=data["w"], b=float(data["b"]) if "b" in data else 0.0,
                       mean=mean, std=std)
        except Exception:
            _fell_back()
            return cls()

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path is not None else DEFAULT_WEIGHTS
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=np.asarray(self.b),
                 mean=self.mean, std=self.std,
                 features=np.asarray(FEATURE_NAMES))
        return path


_SINGLETON: Optional[MethodSelector] = None
_SINGLETON_LOCK = threading.Lock()


def get_method_selector() -> MethodSelector:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = MethodSelector.from_weights()
    return _SINGLETON


def reset_method_selector() -> None:
    global _SINGLETON
    with _SINGLETON_LOCK:
        _SINGLETON = None
