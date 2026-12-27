"""Tool retriever (C1): field-weighted lexical features, then top-k by margin.

Code builds the pool and the features for every offered tool. An injected ranker may
rescore that pool; it can neither add a tool nor name one outside it. Without a ranker
the lexical score is used. Nothing is guessed: an empty result is "missing", and a
ranker that breaks the contract is "failed".
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.trace import NULL_TURN, TurnTrace

FIELDS = ("name", "description", "parameters", "enums")
DEFAULT_WEIGHTS: Mapping[str, float] = {
    "name": 3.0, "description": 1.0, "parameters": 1.0, "enums": 1.0,
}
DEFAULT_K = 3
DEFAULT_MARGIN = 0.2
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is", "it",
    "of", "on", "or", "the", "to", "with", "this", "that", "via", "its", "if", "any", "each",
})

Ranker = Callable[[str, tuple["Hit", ...]], Mapping[str, float]]


class RetrievalError(GraphError):
    """A tool set, query or weight table is malformed. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Hit:
    """One tool in the pool. `fields` holds the per-field overlap in [0, 1]."""

    name: str
    score: float
    fields: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Retrieval:
    """Outcome of retrieve(). `status` is done, missing or failed."""

    status: str
    hits: tuple[Hit, ...] = ()
    reason: str = ""
    ranker: str = "lexical"


def _stem(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text: str) -> frozenset[str]:
    """Lowercase word tokens with camelCase split, stop words dropped, plural 's' stripped."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[a-z0-9]+", spaced.lower())
    return frozenset(_stem(w) for w in words if w not in _STOP)


def _field_tokens(tool: Mapping[str, Any]) -> dict[str, frozenset[str]]:
    """Tokens of each scored field. Parameters count their names and descriptions."""
    params = tool.get("parameters", {})
    props = params.get("properties", {}) if isinstance(params, dict) else {}
    param_words: set[str] = set()
    enum_words: set[str] = set()
    for pname, prop in props.items():
        param_words |= tokens(pname)
        if isinstance(prop, dict):
            desc = prop.get("description")
            if isinstance(desc, str):
                param_words |= tokens(desc)
            for member in prop.get("enum", []) or []:
                if isinstance(member, str):
                    enum_words |= tokens(member)
    description = tool.get("description", "")
    return {
        "name": tokens(tool["name"]),
        "description": tokens(description if isinstance(description, str) else ""),
        "parameters": frozenset(param_words),
        "enums": frozenset(enum_words),
    }


def _check_tools(tools: Sequence[Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping):
            raise RetrievalError("invalid_tool", "each tool must be an object")
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RetrievalError("invalid_tool", "each tool needs a non-empty string name")
        if name in seen:
            raise RetrievalError("duplicate_tool", f"tool {name!r} is offered twice")
        seen.add(name)


def _check_weights(weights: Mapping[str, float]) -> None:
    if set(weights) != set(FIELDS):
        raise RetrievalError("invalid_weights", f"weights must name exactly {FIELDS}")
    for field_name, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RetrievalError("invalid_weights", f"weight {field_name} must be a number")
        if not math.isfinite(value) or value < 0:
            raise RetrievalError("invalid_weights", f"weight {field_name} must be >= 0")
    if sum(weights.values()) <= 0:
        raise RetrievalError("invalid_weights", "at least one weight must be positive")


def lexical_hit(query_terms: frozenset[str], tool: Mapping[str, Any],
                weights: Mapping[str, float]) -> Hit:
    """Weighted overlap of query terms with each field, normalised to [0, 1]."""
    field_tokens = _field_tokens(tool)
    per_field = tuple(
        (name, len(query_terms & field_tokens[name]) / len(query_terms)) for name in FIELDS
    )
    total = sum(weights[name] for name in FIELDS)
    score = sum(weights[name] * value for name, value in per_field) / total
    return Hit(name=tool["name"], score=score, fields=per_field)


def retrieve(query: str, tools: Sequence[Mapping[str, Any]], *, k: int = DEFAULT_K,
             margin: float = DEFAULT_MARGIN, ranker: Ranker | None = None,
             weights: Mapping[str, float] | None = None,
             trace: TurnTrace | None = None) -> Retrieval:
    """Retrieve (see _retrieve) and record the chosen tools on `trace`."""
    result = _retrieve(query, tools, k=k, margin=margin, ranker=ranker, weights=weights)
    t = trace or NULL_TURN
    if t.enabled:
        names = [tool.get("name") for tool in tools if isinstance(tool, Mapping)]
        t.decision("retriever", "select_tools", [h.name for h in result.hits],
                   candidates=names, reason=result.reason or result.status,
                   scores={h.name: round(h.score, 4) for h in result.hits})
    return result


def _retrieve(query: str, tools: Sequence[Mapping[str, Any]], *, k: int = DEFAULT_K,
              margin: float = DEFAULT_MARGIN, ranker: Ranker | None = None,
              weights: Mapping[str, float] | None = None) -> Retrieval:
    """Return up to `k` tools whose score is within `margin` of the best one.

    Every offered tool is in the pool. With `ranker`, it is called once with the query and
    the pool; it returns {tool name: score in [0, 1]} for the tools it scores. A name it
    leaves out scores 0. It may not name a tool outside the pool.
    """
    if not isinstance(query, str):
        raise RetrievalError("wrong_type", "query must be a string")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise RetrievalError("invalid_k", "k must be a positive integer")
    if not 0.0 <= margin <= 1.0:
        raise RetrievalError("invalid_margin", "margin must be within [0, 1]")
    _check_tools(tools)
    table = dict(DEFAULT_WEIGHTS if weights is None else weights)
    _check_weights(table)

    terms = tokens(query)
    if not terms:
        return Retrieval(status="missing", reason="no_query_terms")

    pool = sorted((lexical_hit(terms, tool, table) for tool in tools),
                  key=lambda h: (-h.score, h.name))
    ranked_by = "lexical"
    if ranker is not None:
        ranked_by = "injected"
        scores = ranker(query, tuple(pool))
        pool_names = {h.name for h in pool}
        for name, value in scores.items():
            if name not in pool_names:
                return Retrieval(status="failed", reason="ranker_out_of_pool", ranker=ranked_by)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                return Retrieval(status="failed", reason="ranker_bad_score", ranker=ranked_by)
        pool = sorted((Hit(h.name, float(scores.get(h.name, 0.0)), h.fields) for h in pool),
                      key=lambda h: (-h.score, h.name))

    positive = [h for h in pool if h.score > 0.0]
    if not positive:
        return Retrieval(status="missing", reason="no_match", ranker=ranked_by)
    top = positive[0].score
    kept = tuple([h for h in positive if top - h.score <= margin][:k])
    return Retrieval(status="done", hits=kept, ranker=ranked_by)
