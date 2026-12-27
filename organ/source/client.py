"""Turn declared source tools into executor Operations, follow cursors within budgets, and
keep a coverage record. The caller supplies the transport: `call(tool_name, arguments)`
returns the tool's JSON object, or raises SourceError for a refusal.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from organ.graph.errors import ContractError, SchemaError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate
from organ.source.contract import (ListResult, ReadResult, Scope, Skip, SourceError,
                                   ToolDeclaration, parse_list, parse_read)
from organ.source.levels import Violation, check_aggregate, check_result, claims_for

Transport = Callable[[str, dict[str, Any]], Mapping[str, Any]]

_MODES = {"type": "string", "enum": ["exact", "term", "meaning"]}
_CURSOR = {"type": "string", "description": "Opaque cursor from a previous page"}
PARAMETERS: dict[str, dict[str, Any]] = {
    "catalogue": {"type": "object", "properties": {"scope": {"type": "string"},
                                                   "cursor": _CURSOR}},
    "search": {"type": "object", "required": ["query"],
               "properties": {"query": {"type": "string"}, "mode": _MODES,
                              "scope": {"type": "string"}, "cursor": _CURSOR}},
    "read": {"type": "object", "required": ["locator"],
             "properties": {"locator": {"type": "string"}}},
    "query": {"type": "object", "required": ["table"],
              "properties": {"table": {"type": "string"},
                             "columns": {"type": "array", "items": {"type": "string"}},
                             "cursor": _CURSOR}},
    "scan": {"type": "object", "required": ["predicate"],
             "properties": {"predicate": {"type": "string"}, "scope": {"type": "string"},
                            "cursor": _CURSOR}},
}


@dataclass(frozen=True)
class Budget:
    """Limits for following cursors. Checked between pages, so a page is never cut short."""

    max_pages: int = 8
    max_items: int = 200

    def __post_init__(self) -> None:
        for name in ("max_pages", "max_items"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ContractError("invalid_budget", f"{name} must be a positive integer")


@dataclass(frozen=True)
class Coverage:
    """What one fetch searched and how much of it came back. Attached to every list fetch."""

    tool: str
    declared_level: int
    pages: int
    items: int
    total: int | None
    complete: bool
    stop_reason: str
    searched: tuple[str, ...]
    skipped: tuple[Skip, ...]
    freshness: tuple[str, ...]

    @property
    def may_claim_absent(self) -> bool:
        """True only for full coverage at level 3 with nothing skipped. Otherwise no absence."""
        return (self.complete and self.declared_level >= 3 and not self.skipped
                and bool(self.searched))

    def claims(self) -> frozenset[str]:
        """What REBAR may say about this result, after gating on completeness."""
        out = set(claims_for(self.declared_level))
        if self.total is None:
            out.discard("count")
        if not self.complete:
            out.discard("all")
        if not self.may_claim_absent:
            out.discard("not_found_in_scope")
        return frozenset(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool, "declared_level": self.declared_level, "pages": self.pages,
            "items": self.items, "total": self.total, "complete": self.complete,
            "stop_reason": self.stop_reason, "searched": list(self.searched),
            "skipped": [dataclasses.asdict(s) for s in self.skipped],
            "freshness": list(self.freshness), "claims": sorted(self.claims()),
        }


@dataclass(frozen=True)
class Fetched:
    """One fetch: the organ result for the executor, plus the typed view and the coverage."""

    tool: str
    operation: str
    result: OrganResult
    listing: ListResult | None = None
    read: ReadResult | None = None
    coverage: Coverage | None = None
    violations: tuple[Violation, ...] = field(default=())


@dataclass(frozen=True)
class Citation:
    """Outcome of re-reading a cited locator and comparing digests."""

    locator: str
    digest: str
    verified: bool
    reason: str


class _Stop(Exception):
    """Internal: ends a fetch with a status, a reason and optional violations."""

    def __init__(self, status: str, reason: str, value: Any = None,
                 violations: tuple[Violation, ...] = ()) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.value = value
        self.violations = violations


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise _Stop("failed", "invalid_result",
                    violations=(Violation("not_json", str(exc)),)) from exc


def _as_json_item(item: Any) -> Any:
    return dataclasses.asdict(item) if dataclasses.is_dataclass(item) else item


class SourceClient:
    """Runs declared source tools for the executor and for direct callers."""

    def __init__(self, declarations: Iterable[ToolDeclaration], call: Transport,
                 budget: Budget = Budget()) -> None:
        decls = tuple(declarations)
        names = [d.name for d in decls]
        if len(set(names)) != len(names):
            raise ContractError("duplicate_tool", "tool names must be unique")
        for decl in decls:
            if not isinstance(decl, ToolDeclaration):
                raise ContractError("wrong_type", "declarations must be ToolDeclaration")
        self._decls = {d.name: d for d in decls}
        self._call = call
        self._budget = budget

    def declaration(self, name: str) -> ToolDeclaration:
        if name not in self._decls:
            raise ContractError("unknown_tool", f"no declared tool {name!r}")
        return self._decls[name]

    def operations(self) -> tuple[Operation, ...]:
        """One executor Operation per declared tool. Its name is the tool name."""
        return tuple(
            Operation(name=decl.name, parameters=PARAMETERS[decl.operation],
                      access=decl.access,
                      invoke=lambda args, name=decl.name: self.fetch(name, args).result,
                      producer=f"source:{decl.name}")
            for decl in self._decls.values())

    def fetch(self, name: str, arguments: Mapping[str, Any]) -> Fetched:
        """Call a declared tool, follow its cursors within budget and check every page."""
        decl = self.declaration(name)
        args = dict(arguments)
        try:
            validate(args, PARAMETERS[decl.operation])
        except SchemaError as exc:
            return _finish(decl.name, decl.operation, decl.level,
                           _Stop("failed", "invalid_arguments",
                                 violations=(Violation(exc.reason, exc.message),)))
        try:
            if decl.level == 0:
                return self._generic(decl, args)
            if decl.operation == "read":
                return self._read(decl, args)
            return self._list(decl, args)
        except _Stop as stop:
            return _finish(decl.name, decl.operation, decl.level, stop)

    def cite(self, read_tool: str, locator: str, digest: str) -> Citation:
        """Re-read a cited locator with a declared read tool and compare digests."""
        decl = self.declaration(read_tool)
        if decl.operation != "read" or decl.level < 1:
            raise ContractError("not_citable", f"{read_tool!r} is not a level 1+ read tool")
        fetched = self.fetch(read_tool, {"locator": locator})
        if fetched.read is None:
            return Citation(locator, digest, False, fetched.result.reason)
        if fetched.read.locator != locator:
            return Citation(locator, digest, False, "locator_mismatch")
        if fetched.read.digest != digest:
            return Citation(locator, digest, False, "digest_changed")
        return Citation(locator, digest, True, "digest_match")

    def _send(self, decl: ToolDeclaration, args: dict[str, Any]) -> Mapping[str, Any]:
        try:
            payload = self._call(decl.name, dict(args))
        except SourceError as exc:
            status = "missing" if exc.reason == "not_found" else "failed"
            raise _Stop(status, exc.reason, value={"code": exc.reason, "message": exc.message})
        if not isinstance(payload, Mapping):
            raise _Stop("failed", "invalid_result",
                        violations=(Violation("wrong_type", "result must be a JSON object"),))
        return payload

    def _generic(self, decl: ToolDeclaration, args: dict[str, Any]) -> Fetched:
        payload = _json_copy(self._send(decl, args))
        result = OrganResult("done", value={"generic": payload},
                             evidence=(("record", payload,
                                        {"tool": decl.name, "operation": decl.operation}),))
        return Fetched(tool=decl.name, operation=decl.operation, result=result)

    def _read(self, decl: ToolDeclaration, args: dict[str, Any]) -> Fetched:
        payload = self._send(decl, args)
        violations = check_result("read", payload, decl.level)
        if violations:
            raise _Stop("failed", "level_violation", violations=violations)
        read = parse_read(payload)
        value = {"locator": read.locator, "digest": read.digest, "content": read.content,
                 "version": read.version}
        result = OrganResult("done", value=value, evidence=(
            ("text", read.content, {"tool": decl.name, "locator": read.locator,
                                    "digest": read.digest}),))
        return Fetched(tool=decl.name, operation=decl.operation, result=result, read=read)

    def _list(self, decl: ToolDeclaration, args: dict[str, Any]) -> Fetched:
        level, budget = decl.level, self._budget
        call_args = dict(args)
        seen_cursors: set[str] = set()
        collected: list[Any] = []
        searched: list[str] = []
        skipped: dict[str, Skip] = {}
        freshness: list[str] = []
        total: int | None = None
        checked = 0
        pages = 0
        last: ListResult | None = None
        complete = False
        stop_reason = "level_below_2"
        while True:
            payload = self._send(decl, call_args)
            violations = check_result(decl.operation, payload, level)
            if violations:
                raise _Stop("failed", "level_violation", violations=violations)
            page = parse_list(decl.operation, payload)
            pages += 1
            last = page
            collected.extend(page.items)
            if level < 2:
                break
            if total is not None and page.total != total:
                raise _Stop("failed", "level_violation", violations=(
                    Violation("total_changed", f"total moved from {total} to {page.total}"),))
            total = page.total
            checked += page.items_checked or 0
            _merge_scope(page.scope, searched, skipped, freshness)
            if not page.truncated:
                complete, stop_reason = True, "complete"
                break
            if pages >= budget.max_pages:
                stop_reason = "page_budget"
                break
            if len(collected) >= budget.max_items:
                stop_reason = "item_budget"
                break
            if page.cursor in seen_cursors:
                raise _Stop("failed", "level_violation", violations=(
                    Violation("cursor_repeated", "the source returned a cursor it already used"),))
            seen_cursors.add(page.cursor or "")
            call_args = {**args, "cursor": page.cursor}
        if complete:
            violations = check_aggregate(decl.operation, total or 0, len(collected), checked,
                                         len(skipped))
            if violations:
                raise _Stop("failed", "level_violation", violations=violations)
        coverage = Coverage(
            tool=decl.name, declared_level=level, pages=pages, items=len(collected),
            total=total, complete=complete, stop_reason=stop_reason,
            searched=tuple(searched), skipped=tuple(skipped.values()),
            freshness=tuple(freshness))
        listing = ListResult(
            operation=decl.operation, items=tuple(collected), total=total,
            truncated=None if level < 2 else not complete,
            items_checked=checked if decl.operation == "scan" else None,
            scope=Scope(tuple(searched), tuple(skipped.values()),
                        freshness[-1] if freshness else None),
            key_columns=last.key_columns if last else ())
        items = [_as_json_item(item) for item in collected]
        value = {"operation": decl.operation, "tool": decl.name, "items": items,
                 "total": total, "coverage": coverage.to_dict()}
        evidence = (("collection", items, {"tool": decl.name, "operation": decl.operation}),)
        if not collected:
            result = OrganResult("missing", value=value, reason="no_items")
        else:
            result = OrganResult("done", value=value, evidence=evidence)
        return Fetched(tool=decl.name, operation=decl.operation, result=result,
                       listing=listing, coverage=coverage)


def _merge_scope(scope: Scope | None, searched: list[str], skipped: dict[str, Skip],
                 freshness: list[str]) -> None:
    if scope is None:
        return
    for name in scope.searched:
        if name not in searched:
            searched.append(name)
    for skip in scope.skipped:
        skipped.setdefault(skip.locator, skip)
    if scope.freshness is not None and scope.freshness not in freshness:
        freshness.append(scope.freshness)


def _finish(tool: str, operation: str, level: int, stop: _Stop) -> Fetched:
    value = stop.value
    if stop.violations:
        value = {"violations": [v.to_dict() for v in stop.violations],
                 "declared_level": level}
    result = OrganResult(stop.status, value=value, reason=stop.reason)
    return Fetched(tool=tool, operation=operation, result=result,
                   violations=stop.violations)
