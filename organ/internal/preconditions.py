"""Precondition planner (C7): unmet state needs and the tools that could provide them.

A tool declares what it needs and what it provides as state keys (optionally scoped to an
entity). `check` reads the ledger and lists, per planned operation, each need that is not
met and the offered tools that provide it, marked ready when their own needs are met.
A model may choose among those tools; code never adds one. `verify` re-reads the ledger
after execution and says whether each need is now met.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.ledger import Ledger, LedgerError


class PreconditionError(GraphError):
    """A tool declaration or request is malformed. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Need:
    """A state key, optionally about one entity. An empty entity is session-wide."""

    key: str
    entity: str = ""


@dataclass(frozen=True)
class Provider:
    """An offered tool that provides a need. `ready` means its own needs are met now."""

    name: str
    ready: bool


@dataclass(frozen=True)
class NeedState:
    """State of one need. `status` is met, unmet, or ambiguous (ledger conflict)."""

    need: Need
    status: str
    providers: tuple[Provider, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class Report:
    """Outcome of check() or verify(). `status` is done, missing, ambiguous or failed."""

    status: str
    needs: tuple[NeedState, ...] = ()
    reason: str = ""


def _parse_items(tool: Mapping[str, Any], field_name: str) -> tuple[Need, ...]:
    raw = tool.get(field_name, [])
    if not isinstance(raw, (list, tuple)):
        raise PreconditionError("wrong_type", f"{field_name} must be a list")
    out: list[Need] = []
    for item in raw:
        if isinstance(item, str):
            out.append(Need(key=item))
        elif isinstance(item, Mapping) and isinstance(item.get("key"), str):
            entity = item.get("entity", "")
            if not isinstance(entity, str):
                raise PreconditionError("wrong_type", "entity must be a string")
            out.append(Need(key=item["key"], entity=entity))
        else:
            raise PreconditionError("invalid_item", f"{field_name} items are keys or objects")
        if not out[-1].key.strip():
            raise PreconditionError("empty_value", f"{field_name} keys must be non-empty")
    return tuple(out)


def _provides(need: Need, provided: Need) -> bool:
    return provided.key == need.key and (provided.entity == "" or provided.entity == need.entity)


def _met(ledger: Ledger, need: Need) -> bool:
    return ledger.current(need.key, need.entity) is not None


def _state(ledger: Ledger, need: Need) -> str:
    """'met', 'unmet', or 'ambiguous' when the ledger reports a conflict for the need."""
    try:
        return "met" if _met(ledger, need) else "unmet"
    except LedgerError as exc:
        if exc.reason == "conflict":
            return "ambiguous"
        raise


def check(operations: Sequence[str], tools: Sequence[Mapping[str, Any]],
          ledger: Ledger, *, trace: TurnTrace | None = None) -> Report:
    """List every unmet need (see _check) and record each need's state on `trace`."""
    report = _check(operations, tools, ledger)
    t = trace or NULL_TURN
    if t.enabled:
        t.decision("preconditions", "check", report.status, candidates=list(operations),
                   reason=report.reason or ",".join(s.status for s in report.needs))
        for state in report.needs:
            t.decision("preconditions", "need", state.status,
                       candidates=[p.name for p in state.providers],
                       reason=state.reason or state.need.key)
    return report


def _check(operations: Sequence[str], tools: Sequence[Mapping[str, Any]],
           ledger: Ledger) -> Report:
    """List every unmet need of `operations` with the offered tools that could provide it."""
    by_name: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool.get("name"), str):
            raise PreconditionError("invalid_tool", "each tool needs a string name")
        by_name[tool["name"]] = tool
    for op in operations:
        if op not in by_name:
            return Report(status="failed", reason=f"unknown_operation:{op}")

    needs: list[Need] = []
    for op in operations:
        for need in _parse_items(by_name[op], "needs"):
            if need not in needs:
                needs.append(need)

    provider_pool = [(name, _parse_items(tool, "provides"), _parse_items(tool, "needs"))
                     for name, tool in sorted(by_name.items())]
    states: list[NeedState] = []
    for need in needs:
        state = _state(ledger, need)
        if state == "met":
            states.append(NeedState(need=need, status="met"))
            continue
        if state == "ambiguous":
            states.append(NeedState(need=need, status="ambiguous", reason="conflict"))
            continue
        providers = tuple(
            Provider(name=name,
                     ready=all(_state(ledger, n) == "met" for n in own_needs))
            for name, provided, own_needs in provider_pool
            if any(_provides(need, p) for p in provided)
        )
        if not providers:
            states.append(NeedState(need=need, status="unmet", reason="no_provider"))
        else:
            states.append(NeedState(need=need, status="unmet", providers=providers))

    statuses = {s.status for s in states}
    if "ambiguous" in statuses:
        status = "ambiguous"
    elif "unmet" in statuses:
        status = "missing"
    else:
        status = "done"
    return Report(status=status, needs=tuple(states))


def verify(report: Report, ledger: Ledger) -> Report:
    """Re-read every need of `report` from the ledger after execution.

    Returns done when all needs are met now, ambiguous on a conflict, and failed (listing the
    still-unmet needs) otherwise. A report that was already failed is returned unchanged.
    """
    if report.status == "failed":
        return report
    after: list[NeedState] = []
    for item in report.needs:
        state = _state(ledger, item.need)
        if state == "met":
            after.append(NeedState(need=item.need, status="met"))
        elif state == "ambiguous":
            after.append(NeedState(need=item.need, status="ambiguous", reason="conflict"))
        else:
            after.append(NeedState(need=item.need, status="unmet", reason="still_unmet"))
    statuses = {s.status for s in after}
    if "unmet" in statuses:
        return Report(status="failed", needs=tuple(after), reason="still_unmet")
    if "ambiguous" in statuses:
        return Report(status="ambiguous", needs=tuple(after), reason="conflict")
    return Report(status="done", needs=tuple(after))
