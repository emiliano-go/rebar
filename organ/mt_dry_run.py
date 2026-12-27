"""Schema-constrained dry-run verification against the mock executor.

Given a candidate call sequence, validate each call against the offered
schemas and replay the growing prefix on a deep-copied mock environment.
The first call that is schema-invalid or produces an execution error is
dropped together with its dependents; the real environment is never touched.
"""
from __future__ import annotations

from typing import Any, Iterable

from organ.mt_schema_world import SchemaWorld


def _error_result(result: Any) -> bool:
    text = str(result or "")
    low = text.lower()
    return (text.startswith("Error")
            or "error during execution" in low
            or low.startswith("error:")
            or "not found" in low)


def _has_ref(value: Any) -> bool:
    return hasattr(value, "resolve")


def filter_calls(agent, calls: Iterable[Any]) -> tuple[list[Any], dict]:
    """Keep only calls that pass schema validation and mock replay."""
    calls = list(calls or [])
    world = SchemaWorld.from_offered(agent.catalogue)
    kept: list[Any] = []
    report = {"checked": 0, "dropped_schema": 0, "dropped_exec": 0,
              "kept": 0, "dropped_names": []}
    for call in calls:
        report["checked"] += 1
        name = str(getattr(call, "name", ""))
        args = dict(getattr(call, "args", {}) or {})
        card = world.get(name)
        has_ref = any(_has_ref(value) for value in args.values())
        if card is None:
            report["dropped_schema"] += 1
            report["dropped_names"].append(name)
            continue
        if not has_ref and not world.validate_call(name, args).ok:
            report["dropped_schema"] += 1
            report["dropped_names"].append(name)
            continue
        candidate = kept + [call]
        try:
            results, _digest = agent.replay(candidate)
        except Exception:
            report["dropped_exec"] += 1
            report["dropped_names"].append(name)
            continue
        if not results or _error_result(results[-1]):
            report["dropped_exec"] += 1
            report["dropped_names"].append(name)
            continue
        kept.append(call)
    report["kept"] = len(kept)
    return kept, report
