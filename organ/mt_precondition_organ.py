"""Generic precondition organ for MT planning.

Avoids emitting provider/navigation helpers when the required value or state is
already available and the plan still replays cleanly without them.  This is a
small symbolic organ (no learned weights, no benchmark gold); set
REBAR_MT_PRECONDITION_ORGAN=0 to disable it for an ablation.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import os
from typing import Any

# Read-only provider helpers that agents commonly insert before a goal call.
# They are not goals themselves unless they are the terminal/only call.
_HELPERS = {
    "get_symbol_by_name", "get_flight_cost", "get_zipcode_based_on_city",
    "get_nearest_airport_by_city", "displayCarStatus", "check_tire_pressure",
    "find_nearest_tire_shop", "get_stock_info",
}


def enabled() -> bool:
    return str(os.environ.get("REBAR_MT_PRECONDITION_ORGAN", "1")).strip().lower() not in (
        "0", "false", "off", "no")


def _error(result: Any) -> bool:
    text = str(result or "")
    return text.startswith("Error") or "Error:" in text[:30]


def _replay_ok(agent: Any, calls: list[Any]) -> bool:
    try:
        results, _digest = agent.replay(calls)
    except Exception:
        _fell_back()
        return False
    return not any(_error(r) for r in results)


def _refs(calls: list[Any]) -> int:
    """Largest Ref index used by any argument (or -1)."""
    best = -1
    for call in calls:
        for value in (getattr(call, "args", {}) or {}).values():
            idx = getattr(value, "index", None)
            if isinstance(idx, int):
                best = max(best, idx)
    return best


def _already_satisfied(agent: Any, call: Any) -> bool:
    """Whether a navigation helper's target state is already true."""
    name = str(getattr(call, "name", ""))
    args = getattr(call, "args", {}) or {}
    if name == "cd":
        folder = str(args.get("folder") or "").strip().strip("/")
        if not folder:
            return True
        try:
            cwd = [str(x) for x in getattr(agent, "_fs_cwd")()]
        except Exception:
            _fell_back()
            cwd = []
        if folder in cwd or (cwd and cwd[-1] == folder):
            return True
    return False


def filter_plan(agent: Any, clause: str, calls: list[Any]) -> list[Any]:
    """Drop redundant provider/navigation helpers while preserving replay."""
    if not enabled():
        return list(calls or ())
    calls = list(calls or ())
    if len(calls) <= 1:
        return calls
    if not _replay_ok(agent, calls):
        return calls
    ref_max = _refs(calls)
    # First remove helper calls whose result is not referenced and without which
    # the remaining plan still replays cleanly.
    index = len(calls) - 1
    while index >= 0:
        call = calls[index]
        name = str(getattr(call, "name", ""))
        removable = (
            index != len(calls) - 1
            and name in _HELPERS
            and index > ref_max
        )
        if not removable and name == "cd":
            removable = index != len(calls) - 1 and _already_satisfied(agent, call)
        if not removable:
            index -= 1
            continue
        candidate = calls[:index] + calls[index + 1:]
        if candidate and _replay_ok(agent, candidate):
            calls = candidate
            ref_max = _refs(calls)
        index -= 1
    # Remove duplicate read-only providers, keeping the last if referenced.
    seen = set()
    out = []
    for i, call in enumerate(calls):
        key = (getattr(call, "name", ""), repr(getattr(call, "args", {})))
        if key in seen and getattr(call, "name", "") in _HELPERS:
            continue
        seen.add(key)
        out.append(call)
    if out and _replay_ok(agent, out):
        calls = out
    return calls
