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
* :class:`MTPlanner` wraps ``model.function_planner.FunctionPlanner``: the
  selector shortlists the catalogue (the head's ``max_tools`` budget), and
  the head predicts the action, its multiplicity and the argument spans.

Everything is lazy and optional: without torch or a checkpoint the organ
abstains, and the agent keeps its symbolic plan.

The organ only proposes.  Executing a proposal is the agent's decision, and
the agent checks a proposal on an ``Env.snapshot`` replay before it touches
the real mock APIs.
"""
from __future__ import annotations

import json
import os
import threading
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
            return []

    def method(self, query: str, specs: dict,
               prior: dict | None = None) -> str | None:
        ranked = self.rank(query, specs, prior=prior, top_k=1)
        return ranked[0][0] if ranked else None


class MTPlanner:
    """Shortlist + schema-conditioned call head for multi-turn state."""

    def __init__(
        self,
        ckpt: str | None = None,
        selector_weights: str | None = None,
        max_tools: int = 8,
        max_length: int = 512,
        call_threshold: float = 0.5,
        presence_threshold: float = 0.5,
    ) -> None:
        self.ckpt = ckpt or os.environ.get("REBAR_MT_PLANNER_CKPT", DEFAULT_CKPT)
        self.selector = MTMethodSelector(selector_weights)
        self.max_tools = int(max_tools)
        self.max_length = int(max_length)
        self.call_threshold = float(call_threshold)
        self.presence_threshold = float(presence_threshold)
        self._planner = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        """Whether a checkpoint is present (torch is checked on first use)."""
        return bool(self.ckpt) and os.path.isfile(self.ckpt)

    def _get(self):
        if self._planner is None:
            with self._lock:
                if self._planner is None:
                    from model.function_planner import FunctionPlanner
                    self._planner = FunctionPlanner(
                        ckpt=self.ckpt, max_length=self.max_length,
                        call_threshold=self.call_threshold,
                        presence_threshold=self.presence_threshold)
        return self._planner

    def shortlist(self, query: str, specs: dict,
                  prior: dict | None = None) -> list[str]:
        names = [name for name, _score in self.selector.rank(
            query, specs, prior=prior, top_k=self.max_tools)]
        if not names:  # no selector: the catalogue order is the shortlist
            names = list(specs)[: self.max_tools]
        return names

    def calls(self, query: str, specs: dict,
              prior: dict | None = None) -> list[dict]:
        """Predicted calls for one query, or [] when the organ abstains."""
        if not self.available():
            return []
        shortlist = self.shortlist(query, specs, prior=prior)
        offered = {name: specs[name] for name in shortlist if name in specs}
        if not offered:
            return []
        try:
            planner = self._get()
            return planner.generate(query, offered)
        except Exception:
            return []


_SINGLETON: MTPlanner | None = None
_SINGLETON_LOCK = threading.Lock()


def get_mt_planner() -> MTPlanner:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = MTPlanner()
    return _SINGLETON


def reset_mt_planner() -> None:
    global _SINGLETON
    with _SINGLETON_LOCK:
        _SINGLETON = None
