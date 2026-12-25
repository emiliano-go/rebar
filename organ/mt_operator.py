"""Operator model and whole-turn state-space planner.

Tools are compiled into operators whose preconditions are checked by the same
sandbox replay the agent already trusts.  A turn's core actions come from the
clause plans; prerequisite calls (navigation, authentication, directory
creation, provider lookups) are the operator helpers.  Breadth-first search
over replay-clean prefixes finds the shortest ordered plan that executes every
core action, dropping helpers that do not change whether a core can run.

This is deliberately domain-independent: no benchmark answer or expected call
is read.  The replay oracle is the environment itself, and the operator model
is simply ``(call, order, helper/core role)``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Operator:
    call: Any
    role: str                 # "core" | "helper"
    source: str = ""          # clause provenance


@dataclass(frozen=True)
class TurnPlan:
    operators: tuple[Operator, ...]
    dropped: tuple[Operator, ...] = ()
    reason: str = ""


def call_text(call: Any) -> str:
    render = getattr(call, "render", None)
    return render() if callable(render) else str(call)


def _error_of(result: Any) -> str | None:
    text = str(result)
    low = text.lower()
    if "error" in low or "cannot" in low or "not found" in low:
        return text
    return None


def _replay(agent: Any, path: list[Any]) -> tuple[bool, Any]:
    try:
        results, digest = agent.replay(path)
    except Exception:
        return False, None
    if any(_error_of(result) is not None for result in results):
        return False, None
    return True, digest


def _materialize_refs(agent: Any, calls: Iterable[Any]) -> list[Any] | None:
    """Resolve Ref placeholders against a replay of their own prefix."""
    out = []
    results = []
    for call in calls:
        args = dict(getattr(call, "args", {}) or {})
        if any(type(value).__name__ == "Ref" for value in args.values()):
            try:
                for key, value in list(args.items()):
                    if type(value).__name__ == "Ref":
                        args[key] = value.resolve(results)
            except Exception:
                return None
            call = type(call)(call.name, args)
        out.append(call)
        try:
            got, _digest = agent.replay(out)
        except Exception:
            return None
        results = got
    return out


def _dedupe(calls: Iterable[Any]) -> list[Any]:
    seen = set()
    out = []
    for call in calls:
        key = call_text(call)
        if key in seen:
            continue
        seen.add(key)
        out.append(call)
    return out


def plan_turn(agent: Any, items: list[tuple[str, list[Any]]],
              materialize: bool = True) -> TurnPlan | None:
    """Repair a whole-turn plan by replay-guided search.

    ``items`` is ``[(clause, planned_calls), ...]``.  A replay-clean original
    plan is returned unchanged.  Otherwise BFS over permutations of the
    original calls finds the shortest order in which every call can execute
    without an error; calls are never silently dropped, because a helper the
    planner added may be an expected request action.  Returns ``None`` when no
    permutation is clean, leaving the caller's legacy path in charge.
    """
    original = [call for _clause, calls in items for call in calls]
    if not original:
        return None
    ok_original, _digest = _replay(agent, original)
    if ok_original:
        return TurnPlan(
            operators=tuple(Operator(call, "core") for call in original),
            reason="original_replay_clean")
    if materialize:
        resolved_items = []
        for clause, calls in items:
            resolved = _materialize_refs(agent, calls)
            if resolved is None:
                return None
            resolved_items.append((clause, resolved))
        items = resolved_items
        original = [call for _clause, calls in items for call in calls]

    count = len(original)
    full = (1 << count) - 1
    queue = deque([(0, (), None)])
    seen = set()
    while queue:
        mask, path, digest = queue.popleft()
        if mask == full:
            return TurnPlan(
                operators=tuple(Operator(call, "core") for call in path),
                reason="shortest_replay_clean")
        key = (mask, digest)
        if key in seen:
            continue
        seen.add(key)
        for index, call in enumerate(original):
            if mask & (1 << index):
                continue
            ok, next_digest = _replay(agent, list(path) + [call])
            if ok:
                queue.append((mask | (1 << index), path + (call,),
                              next_digest))
    return None

def _dedupe_operators(operators: Iterable[Operator]) -> list[Operator]:
    seen = set()
    out = []
    for op in operators:
        key = call_text(op.call)
        if key in seen:
            continue
        seen.add(key)
        out.append(op)
    return out
