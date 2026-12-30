"""Session-local operator case memory.

Runtime learning in REBAR means the workspace and session records change while
the neural weights stay fixed.  This module applies that contract to tool
plans: a successful clause plan is stored as a case keyed by its goal
signature, and a later clause with a similar goal can reuse the operator
sequence after adapting its arguments and replay-verifying it.

The memory is per agent (per episode/session).  It never reads or writes a
benchmark file and never outlives the session object, so evaluation cannot
leak across episodes.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

_WORD = re.compile(r"[A-Za-z0-9_.@-]+")
_QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"|`([^`]*)`")
_STOP = set("""a an the this that these those it its they them their we our
you your i my me to for from in on at by with about into over under of and
or but then also please kindly can could would will should may might do does
did done make sure ensure now next first last new same again there here is
are was were be been being have has had just already some any all one two
three""".split())


def _tokens(text: str) -> set[str]:
    masked = _QUOTED.sub(" ", str(text or ""))
    return {w.lower() for w in _WORD.findall(masked)
            if w.lower() not in _STOP and len(w) > 1}


def _methods(calls: Iterable[Any]) -> tuple[str, ...]:
    return tuple(sorted({str(getattr(c, "name", "") or "")
                         for c in calls if getattr(c, "name", "")}))


def goal_signature(clause: str, calls: Iterable[Any]) -> tuple:
    return (_methods(calls), frozenset(_tokens(clause)))


def signature_similarity(a: tuple, b: tuple) -> float:
    """Jaccard over goal words; method sets must agree."""
    ma, ta = a
    mb, tb = b
    if ma != mb:
        return 0.0
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))


class _MemoryCall:
    """Call-shaped value independent of the agent module import path."""

    def __init__(self, name: str, args: dict):
        self.name = name
        self.args = dict(args or {})

    def render(self) -> str:
        return "%s(%s)" % (self.name, ", ".join(
            "%s=%r" % (k, v) for k, v in self.args.items()))


@dataclass
class Case:
    key: tuple
    clause: str
    calls: tuple[dict, ...]
    before: Any = None
    after: Any = None
    uses: int = 0


class CaseMemory:
    """Bounded per-session store of replay-verified clause plans."""

    def __init__(self, limit: int = 128, min_similarity: float = 0.55):
        self.limit = int(limit)
        self.min_similarity = float(min_similarity)
        self.cases: list[Case] = []

    def record(self, clause: str, calls: Iterable[Any],
               before: Any = None, after: Any = None) -> bool:
        calls = list(calls or ())
        if not calls:
            return False
        key = goal_signature(clause, calls)
        payload = tuple({"name": str(getattr(c, "name", "") or ""),
                         "args": dict(getattr(c, "args", {}) or {})}
                        for c in calls)
        for case in self.cases:
            if case.key == key and case.calls == payload:
                case.uses += 1
                return False
        self.cases.append(Case(key, str(clause or ""), payload,
                               before, after))
        del self.cases[:-self.limit]
        return True

    def match(self, clause: str, methods: Iterable[str] | None = None):
        query = (tuple(sorted(set(methods or ()))), frozenset(_tokens(clause)))
        best = None
        best_sim = 0.0
        for case in self.cases:
            sim = signature_similarity(query, case.key)
            if sim >= self.min_similarity and sim > best_sim:
                best, best_sim = case, sim
        if best is None:
            return None
        return best, best_sim

    def _adapt_call(self, agent: Any, clause: str, name: str,
                    args: dict, exact: bool = False) -> Any | None:
        method = agent.method(name) if hasattr(agent, "method") else None
        if method is None:
            return None
        props = getattr(method, "properties", {}) or {}
        required = getattr(method, "required", ()) or ()
        low = str(clause or "").lower()
        state = getattr(agent, "state", None)
        open_files = {str(x).lower() for x in
                      (getattr(state, "open_files", ()) or ())}
        cwd = str(getattr(state, "cwd", "") or "").lower()
        # Ask the typed binder for fresh values first.
        bound = {}
        binder = getattr(agent, "_bind_with_organ", None)
        if callable(binder):
            try:
                bound = binder(method, clause, partial={}) or {}
            except Exception:
                _fell_back()
                bound = {}
        out = {}
        for key, old in args.items():
            if key not in props:
                continue
            value = old
            fresh = bound.get(key)
            if fresh is not None:
                value = fresh
            elif isinstance(old, str):
                raw = old.strip()
                if (exact or raw and raw.lower() in low
                        or raw.lower() in open_files
                        or (cwd and raw.lower() in cwd)):
                    value = old
                else:
                    return None
            out[key] = value
        for param in required:
            if param not in out or out[param] in (None, ""):
                return None
        return _MemoryCall(name, out)

    def propose(self, agent: Any, clause: str,
                methods: Iterable[str] | None = None) -> list[Any] | None:
        found = self.match(clause, methods)
        if found is None:
            return None
        case, _sim = found
        exact = (" ".join(str(case.clause).split()).lower()
                 == " ".join(str(clause).split()).lower())
        calls = []
        for item in case.calls:
            call = self._adapt_call(agent, clause, item["name"], item["args"],
                                    exact=exact)
            if call is None:
                return None
            calls.append(call)
        try:
            results, _digest = agent.replay(calls)
        except Exception:
            _fell_back()
            return None
        for result in results:
            low = str(result).lower()
            if "error" in low or "cannot" in low or "not found" in low:
                return None
        case.uses += 1
        return calls
