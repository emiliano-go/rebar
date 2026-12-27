"""Conformance levels 0-3: what each level promises and the checks every result must pass.

Levels are cumulative and come from the tool's declaration:

  0 generic   any JSON object; quoted as the tool's own output, nothing else is claimed
  1 citable   items carry a locator and a digest; cite and re-read them
  2 complete  total count, truncated flag and cursor; "all" and counts may be claimed
  3 coverage  the searched and skipped scope and a freshness time; "not found in scope"

A result that breaks its declared level gets violations, and the client reports it failed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import ContractError
from organ.source.contract import ListResult, parse_list, parse_read, parse_timestamp

LEVEL_NAMES = {0: "generic", 1: "citable", 2: "complete", 3: "coverage"}
CLAIMS = {
    0: frozenset({"quote"}),
    1: frozenset({"cite", "reread"}),
    2: frozenset({"count", "all"}),
    3: frozenset({"not_found_in_scope"}),
}


@dataclass(frozen=True)
class Violation:
    """One way a result broke its declared level. `code` is a snake_case reason."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


def claims_for(level: int) -> frozenset[str]:
    """Claims a level permits before any per-result gating (cumulative)."""
    out: set[str] = set()
    for lvl in range(level + 1):
        out |= CLAIMS[lvl]
    return frozenset(out)


def _from_error(exc: ContractError) -> Violation:
    return Violation(exc.reason, exc.message)


def check_result(operation: str, payload: Any, level: int) -> tuple[Violation, ...]:
    """Check one raw result against the level it was declared at. Empty tuple means it passes.

    Level 0 is never checked: the result is generic output.
    """
    if level not in LEVEL_NAMES:
        raise ContractError("invalid_level", f"level must be one of {tuple(LEVEL_NAMES)}")
    if level == 0:
        return ()
    if not isinstance(payload, Mapping):
        return (Violation("wrong_type", "result must be a JSON object"),)
    if operation == "read":
        try:
            parse_read(payload)
        except ContractError as exc:
            return (_from_error(exc),)
        return ()
    try:
        result = parse_list(operation, payload)
    except ContractError as exc:
        return (_from_error(exc),)
    out: list[Violation] = []
    if operation == "query":
        out.extend(_check_query_keys(payload, result))
    if level >= 2:
        out.extend(_check_complete(operation, payload, result))
    if level >= 3:
        out.extend(_check_coverage(payload, result))
    return tuple(out)


def _check_query_keys(payload: Mapping[str, Any], result: ListResult) -> list[Violation]:
    """A query's key columns name each row, so they must be present and held by every row."""
    if "key_columns" not in payload or not result.key_columns:
        return [Violation("missing_field", "query needs non-empty key_columns")]
    out: list[Violation] = []
    for index, row in enumerate(result.items):
        absent = [key for key in result.key_columns if key not in row]
        if absent:
            out.append(Violation("inconsistent", f"row {index} lacks key column(s) {absent}"))
    return out


def _check_complete(operation: str, payload: Mapping[str, Any],
                    result: ListResult) -> list[Violation]:
    out: list[Violation] = []
    for key in ("total", "truncated", "cursor"):
        if key not in payload:
            out.append(Violation("missing_field", f"level 2 needs {key!r}"))
    if operation == "scan" and "items_checked" not in payload:
        out.append(Violation("missing_field", "level 2 scan needs 'items_checked'"))
    if out:
        return out
    if result.total is None:
        return [Violation("missing_field", "total must be an integer, not null")]
    if len(result.items) > result.total:
        out.append(Violation("inconsistent", f"page holds {len(result.items)} items but total "
                                             f"is {result.total}"))
    if result.truncated is True and result.cursor is None:
        out.append(Violation("inconsistent", "truncated is true but cursor is null"))
    if result.truncated is False and result.cursor is not None:
        out.append(Violation("inconsistent", "truncated is false but a cursor is set"))
    if operation == "scan":
        checked = result.items_checked or 0
        if checked > result.total:
            out.append(Violation("inconsistent", "items_checked exceeds total"))
        if result.scope is not None and checked + len(result.scope.skipped) > result.total:
            out.append(Violation("inconsistent", "checked and skipped exceed total"))
    return out


def _check_coverage(payload: Mapping[str, Any], result: ListResult) -> list[Violation]:
    if "scope" not in payload or result.scope is None:
        return [Violation("missing_field", "level 3 needs a scope object")]
    scope = result.scope
    out: list[Violation] = []
    if not scope.searched:
        out.append(Violation("empty_scope", "scope.searched must name what was searched"))
    if scope.freshness is None:
        out.append(Violation("missing_field", "scope.freshness is required at level 3"))
    else:
        try:
            parse_timestamp(scope.freshness)
        except ContractError as exc:
            out.append(_from_error(exc))
    return out


def check_aggregate(operation: str, total: int, count: int, checked: int,
                    skipped: int) -> tuple[Violation, ...]:
    """Check a complete, multi-page result against the total it reported.

    For scan, `total` must equal the items checked plus the items skipped. For the other
    list operations it must equal the number of items collected.
    """
    expected = checked + skipped if operation == "scan" else count
    if expected != total:
        return (Violation("count_mismatch",
                          f"{operation} reported total {total} but its pages hold {expected}"),)
    return ()
