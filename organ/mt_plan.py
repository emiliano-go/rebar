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

from core_py.loud import fell_back as _fell_back
import json
import os
import re
import threading
from dataclasses import dataclass, field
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
            _fell_back("method selector could not rank; no shortlist")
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

    def plan(self, query: str, specs: dict,
             prior: dict | None = None) -> dict:
        """Return mode + calls for a state-conditioned planner checkpoint."""
        if not self.available():
            return {}
        shortlist = self.shortlist(query, specs, prior=prior)
        offered = {name: specs[name] for name in shortlist if name in specs}
        if not offered:
            return {}
        try:
            return self._get().plan(query, offered)
        except Exception:
            if os.environ.get("REBAR_MT_STATE_DEBUG", "0") == "1":
                import traceback
                traceback.print_exc()
            return {}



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


_SINGLETON: MTPlanner | None = None
_SINGLETON_LOCK = threading.Lock()
_STATE_SINGLETON: MTPlanner | None = None
_STATE_LOCK = threading.Lock()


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


def get_mt_state_planner() -> MTPlanner:
    """State-conditioned planner (separate checkpoint/env from fallback)."""
    global _STATE_SINGLETON
    if _STATE_SINGLETON is None:
        with _STATE_LOCK:
            if _STATE_SINGLETON is None:
                ckpt = os.environ.get("REBAR_MT_STATE_PLANNER_CKPT", "")
                if not ckpt:
                    balanced = os.path.join(
                        _HERE, "models", "mt_state_planner",
                        "mt_state_planner_balanced.pt")
                    legacy = os.path.join(
                        _HERE, "models", "mt_state_planner",
                        "mt_state_planner.pt")
                    use_balanced = os.environ.get(
                        "REBAR_MT_DECODER_PRIMARY", "0").strip() == "1" or \
                        os.environ.get(
                            "REBAR_MT_DECODER_FALLBACK_ONLY", "0").strip() == "1"
                    ckpt = (balanced if use_balanced and os.path.isfile(balanced)
                            else legacy)
                max_tools = int(os.environ.get(
                    "REBAR_MT_STATE_MAX_TOOLS", "16"))
                call_threshold = float(os.environ.get(
                    "REBAR_MT_STATE_CALL_CONF", "0.5"))
                presence_threshold = float(os.environ.get(
                    "REBAR_MT_STATE_PRESENCE_CONF", str(call_threshold)))
                _STATE_SINGLETON = MTPlanner(
                    ckpt=ckpt, max_tools=max_tools,
                    max_length=int(os.environ.get(
                        "REBAR_MT_STATE_MAX_LEN", "384")),
                    call_threshold=call_threshold,
                    presence_threshold=presence_threshold)
    return _STATE_SINGLETON


def reset_mt_state_planner() -> None:
    global _STATE_SINGLETON
    with _STATE_LOCK:
        _STATE_SINGLETON = None
