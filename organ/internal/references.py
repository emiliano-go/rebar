"""Reference resolver (S2): what "it", "that file" or "the previous one" points to.

Code takes the live user or tool-result entries of the ledger, keeps those whose value fits
the expected type, and collapses equal values. Each candidate scores by recency: the newest
turn scores 1 and each earlier turn multiplies by `decay`. An injected scorer may replace
those scores; it must score exactly the candidates it was given. The best candidate is
used only when it beats the next one by at least `margin`. Otherwise the reference is
`ambiguous` and the caller should ask.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.schema import TYPES, SchemaError, validate
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.ledger import Ledger

REFERENCE_SOURCES = ("user", "tool_result")
DEFAULT_MARGIN = 0.2
DEFAULT_DECAY = 0.5
Scorer = Callable[[str, tuple["Referent", ...]], Mapping[str, float]]


class ReferenceRequestError(GraphError):
    """A reference request is malformed. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Referent:
    """One ledger entry that a reference could mean. `score` is in [0, 1]."""

    entry_id: str
    value: Any
    turn: int
    score: float


@dataclass(frozen=True)
class Resolution:
    """Outcome of resolve(). `referent` is set only when status is done."""

    status: str
    surface: str
    referent: Referent | None = None
    candidates: tuple[Referent, ...] = ()
    reason: str = ""


def _fits(value: Any, expected_type: str | None) -> bool:
    if expected_type is None:
        return True
    try:
        validate(value, {"type": expected_type})
    except SchemaError:
        return False
    return True


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def resolve(surface: str, ledger: Ledger, expected_type: str | None = None, *,
            margin: float = DEFAULT_MARGIN, decay: float = DEFAULT_DECAY,
            scorer: Scorer | None = None, trace: TurnTrace | None = None) -> Resolution:
    """Resolve (see _resolve) and record the chosen referent on `trace`."""
    result = _resolve(surface, ledger, expected_type, margin=margin, decay=decay,
                      scorer=scorer)
    t = trace or NULL_TURN
    if t.enabled:
        chosen = result.referent.entry_id if result.referent is not None else None
        t.decision("references", "resolve", chosen,
                   candidates=[r.entry_id for r in result.candidates],
                   reason=result.reason or result.status,
                   scores={r.entry_id: round(r.score, 4) for r in result.candidates})
    return result


def _resolve(surface: str, ledger: Ledger, expected_type: str | None = None, *,
             margin: float = DEFAULT_MARGIN, decay: float = DEFAULT_DECAY,
             scorer: Scorer | None = None) -> Resolution:
    """Resolve a reference against the ledger. See the module docstring for the rules."""
    if not isinstance(surface, str) or not surface.strip():
        raise ReferenceRequestError("empty_value", "surface must be a non-empty string")
    if not 0.0 <= margin <= 1.0:
        raise ReferenceRequestError("invalid_margin", "margin must be within [0, 1]")
    if not 0.0 < decay <= 1.0:
        raise ReferenceRequestError("invalid_decay", "decay must be within (0, 1]")
    if expected_type is not None and expected_type not in TYPES:
        raise ReferenceRequestError("invalid_type",
                                    f"expected_type must be None or one of {TYPES}")

    live = ledger.candidates(lambda e: e["source_kind"] in REFERENCE_SOURCES)
    typed = [e for e in live if _fits(e["value"], expected_type)]
    seen: set[str] = set()
    entries: list[dict[str, Any]] = []
    for entry in typed:  # newest first; the first of equal values is kept
        canon = _canon(entry["value"])
        if canon not in seen:
            seen.add(canon)
            entries.append(entry)
    if not entries:
        return Resolution(status="missing", surface=surface, reason="no_candidates")

    latest = max(e["turn"] for e in entries)
    recency = {e["id"]: decay ** (latest - e["turn"]) for e in entries}
    referents = tuple(
        Referent(entry_id=e["id"], value=e["value"], turn=e["turn"], score=recency[e["id"]])
        for e in entries
    )
    if scorer is not None:
        scores = scorer(surface, referents)
        ids = {r.entry_id for r in referents}
        if set(scores) - ids:
            return Resolution(status="failed", surface=surface, reason="scorer_out_of_set")
        if set(scores) != ids:
            return Resolution(status="failed", surface=surface, reason="scorer_incomplete")
        for value in scores.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                return Resolution(status="failed", surface=surface, reason="scorer_bad_score")
        referents = tuple(
            Referent(entry_id=r.entry_id, value=r.value, turn=r.turn,
                     score=float(scores[r.entry_id]))
            for r in referents
        )

    ranked = sorted(referents, key=lambda r: -r.score)  # stable: newest first on ties
    top = ranked[0]
    close = tuple(r for r in ranked if top.score - r.score < margin)
    if len(close) > 1:
        return Resolution(status="ambiguous", surface=surface, candidates=close,
                          reason="below_margin")
    return Resolution(status="done", surface=surface, referent=top, candidates=tuple(ranked))
