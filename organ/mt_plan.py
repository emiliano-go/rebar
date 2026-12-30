"""Multi-turn planning organ: state context + catalogue -> next calls.

Why this exists
---------------
The multi-turn agent in ``tool_system/bfcl_mt_agent.py`` plans a turn from
the request text alone.  When the request only makes sense against what the
conversation already did ("print that file", "move it there", "do it again"),
the hand matcher has nothing to match and the turn goes empty.  Single-turn
function-calling heads cannot help either: they never see the previous tool
result.

This organ is the multi-turn adaptation of the existing machinery:

* :func:`compose_query` turns the live episode state into the same compact
  prompt shape the Savant multi-turn rows use - ``Previous tool result: ...``
  followed by ``User: ...`` - so the state is part of the text a pointer
  head can copy from;
* :class:`MTMethodSelector` wraps ``organ.method_select`` and ranks the
  turn's catalogue for the composed query (the selector is the same linear
  evidence model, trained on multi-turn rows);
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import json
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Iterable

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The planner checkpoint ships under ``models/`` (git-ignored, so a fresh
#: checkout reports the organ unavailable); ``REBAR_MT_PLANNER_CKPT``
#: overrides it.
DEFAULT_CKPT = os.path.join(_HERE, "models", "mt_planner", "mt_planner.pt")


def _default_selector():
    """The shipped selector, then the tracked organ weights as fallback."""
    shipped = os.path.join(_HERE, "models", "mt_planner", "method_select.npz")
    if os.path.isfile(shipped):
        return shipped
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "method_select.npz")


DEFAULT_SELECTOR = _default_selector()

#: How much of one tool result is kept in the prompt.  The Savant rows keep
#: the whole result; live results can be long, so they are clipped.
RESULT_LIMIT = 320


def mt_planner_on() -> bool:
    """Whether the multi-turn organ is enabled for this run."""
    return os.environ.get("REBAR_MT_PLANNER", "0").strip() == "1"


def compact_result(value: Any, limit: int = RESULT_LIMIT) -> str:
    """One tool result as compact text, bounded to ``limit`` characters."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, sort_keys=True)
        except Exception:
            _fell_back()
            text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "~"


def compose_query(
    turn_text: str,
    previous: Iterable[Any] = (),
    pending: Iterable[Any] = (),
    state_lines: Iterable[str] = (),
) -> str:
    """The multi-turn prompt: recent results, pending work, then the turn.

    ``previous`` holds tool results oldest first (the last two are kept),
    ``pending`` the requests the agent still owes, ``state_lines`` optional
    compact state facts (``cwd=...``).  The shape matches the Savant
    multi-turn rows the head is trained on.
    """
    parts: list[str] = []
    results = [compact_result(r) for r in previous]
    for result in [r for r in results if r][-2:]:
        parts.append("Previous tool result: " + result)
    owed = [str(p).strip() for p in pending if str(p).strip()]
    if owed:
        parts.append("Pending request: " + owed[0][:200])
    for line in state_lines:
        line = str(line).strip()
        if line:
            parts.append("State: " + line[:200])
    parts.append("User: " + str(turn_text or "").strip())
    return "\n".join(parts)


def specs_from_catalogue(catalogue: dict) -> dict[str, dict]:
    """Function documents for the agent's ``Method`` catalogue."""
    specs = {}
    for name, method in (catalogue or {}).items():
        specs[str(name)] = {
            "name": str(name),
            "description": getattr(method, "description", "") or "",
            "parameters": {
                "type": "dict",
                "properties": getattr(method, "properties", {}) or {},
                "required": list(getattr(method, "required", ()) or ()),
            },
        }
    return specs


class MTMethodSelector:
    """The method-selector machinery over a composed multi-turn query."""

    def __init__(self, weights: str | None = None) -> None:
        self.weights = weights or os.environ.get(
            "REBAR_MT_SELECTOR_WEIGHTS", DEFAULT_SELECTOR)
        self._selector = None
        self._lock = threading.Lock()

    def _get(self):
        if self._selector is None:
            with self._lock:
                if self._selector is None:
                    from organ.method_select import MethodSelector
                    self._selector = MethodSelector.from_weights(self.weights)
        return self._selector

    def rank(self, query: str, specs: dict, prior: dict | None = None,
             top_k: int | None = None) -> list[tuple[str, float]]:
        """Catalogue names, best first; empty when the organ cannot rank."""
        try:
            selector = self._get()
            return selector.rank(query, specs, top_k=top_k, prior=prior,
                                 demote_auxiliary=True)
        except Exception:
            _fell_back("method selector could not rank; no shortlist")
            return []

    def method(self, query: str, specs: dict,
               prior: dict | None = None) -> str | None:
        ranked = self.rank(query, specs, prior=prior, top_k=1)
        return ranked[0][0] if ranked else None





@dataclass
class AgendaItem:
    """One unit of owed work: a pending request, a request, or a fragment."""

    kind: str
    text: str
    turn: int = 0
    payload: Any = None

    def render(self) -> str:
        return str(self.text or "")


class TurnAgenda:
    """Ordered work for one turn, with fragment merging in source order."""

    def __init__(self, turn: int = 0, pending: Iterable[Any] = (),
                 clauses: Iterable[Any] = (), is_fragment=None) -> None:
        self.turn = int(turn)
        self.items: list[AgendaItem] = []
        for item in pending or ():
            self.items.append(AgendaItem(
                kind="pending", text=str(getattr(item, "text", item)),
                turn=self.turn, payload=item))
        previous = self.items[-1] if self.items else None
        for clause in clauses or ():
            text = str(clause)
            fragment = bool(is_fragment and is_fragment(text))
            if (fragment and previous is not None
                    and previous.payload is None and previous.kind == "request"):
                previous.text = (previous.text.rstrip(" .,?") + ", " + text)
                continue
            item = AgendaItem(kind="fragment" if fragment else "request",
                              text=text, turn=self.turn)
            self.items.append(item)
            previous = item

    def work(self) -> list[Any]:
        return [item.payload if item.payload is not None else item.text
                for item in self.items]

    def texts(self) -> list[str]:
        return [item.text for item in self.items]

    def pending(self) -> list[Any]:
        return [item.payload for item in self.items
                if item.payload is not None]


_FRAGMENT_BREAK = re.compile(r"(?<=[.!?])\s+")


def split_fragments(text: str) -> list[str]:
    """Split prose into sentence fragments, preserving their order."""
    raw = str(text or "")
    if not raw.strip():
        return []
    if "\n" in raw:
        return [line for line in raw.splitlines() if line.strip()]
    parts = [part for part in _FRAGMENT_BREAK.split(raw) if part.strip()]
    if len(parts) > 1:
        return parts
    chunks = re.findall(r"[A-Z][A-Za-z0-9]*(?:\s+[a-z0-9]+)+", raw.strip())
    if len(chunks) > 1 and " ".join(chunks) == raw.strip():
        return chunks
    return parts


def sort_fragments(text: str) -> str:
    """Sort fragments as units (the general rule behind sorted content)."""
    raw = str(text or "")
    if not raw.strip():
        return raw
    if "\n" in raw:
        lines = raw.splitlines()
        return "\n".join(sorted(lines))
    parts = split_fragments(raw)
    return " ".join(sorted(parts)) if len(parts) > 1 else raw


def ordered_fragments(texts: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for text in texts or ():
        norm = " ".join(str(text or "").split()).casefold()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(str(text))
    return out

