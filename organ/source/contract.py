"""rebar.source/v1: the typed contract a tool source implements.

A source tool declares one operation (catalogue, search, read, query or scan), its access
mode, a conformance level (0-3) and the top-level result fields it guarantees. Results are
JSON objects. This module holds the declaration type, the field tables, the typed result
classes and the shape parsers. Semantic level checks live in levels.py; the executor
adapter and the citation re-read live in client.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from organ.graph.errors import ContractError, GraphError

SCHEMA_ID = "rebar.source/v1"
OPERATIONS = ("catalogue", "search", "read", "query", "scan")
ACCESS_MODES = ("read", "write")
LEVELS = (0, 1, 2, 3)
SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"

# The key that holds the items of each list-like operation.
ITEMS_KEY = {"catalogue": "sources", "search": "hits", "query": "rows", "scan": "hits"}

# Top-level fields each operation guarantees at each level. Levels are cumulative.
LEVEL_FIELDS = {
    "catalogue": {1: ("sources",), 2: ("total", "truncated", "cursor"), 3: ("scope",)},
    "search": {1: ("hits",), 2: ("total", "truncated", "cursor"), 3: ("scope",)},
    "read": {1: ("locator", "digest", "content"), 2: (), 3: ()},
    "query": {1: ("rows", "key_columns"), 2: ("total", "truncated", "cursor"), 3: ("scope",)},
    "scan": {1: ("hits",), 2: ("total", "truncated", "cursor", "items_checked"), 3: ("scope",)},
}


class SourceError(GraphError):
    """A source tool refused a request. `reason` is its code, for example `not_found`."""


def guaranteed_fields(operation: str, level: int) -> frozenset[str]:
    """Top-level fields a declaration at `level` must guarantee (cumulative)."""
    fields: set[str] = set()
    for lvl in range(1, level + 1):
        fields.update(LEVEL_FIELDS[operation].get(lvl, ()))
    return frozenset(fields)


def all_fields(operation: str) -> frozenset[str]:
    """Every top-level field the operation can guarantee."""
    return guaranteed_fields(operation, 3)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ContractError("wrong_type", f"{name} must be a string")
    if not value.strip():
        raise ContractError("empty_value", f"{name} must be non-empty")
    return value


@dataclass(frozen=True)
class ToolDeclaration:
    """One source tool: the operation it implements, its access, level and guarantees."""

    name: str
    operation: str
    access: str
    level: int
    guarantees: tuple[str, ...] = ()
    schema: str = SCHEMA_ID

    def __post_init__(self) -> None:
        _text(self.name, "name")
        if self.operation not in OPERATIONS:
            raise ContractError("unknown_operation", f"operation must be one of {OPERATIONS}")
        if self.access not in ACCESS_MODES:
            raise ContractError("invalid_access", f"access must be one of {ACCESS_MODES}")
        if isinstance(self.level, bool) or not isinstance(self.level, int) \
                or self.level not in LEVELS:
            raise ContractError("invalid_level", f"level must be one of {LEVELS}")
        if self.schema != SCHEMA_ID:
            raise ContractError("invalid_schema", f"schema must be {SCHEMA_ID}")
        if not isinstance(self.guarantees, tuple) or not all(
                isinstance(g, str) for g in self.guarantees):
            raise ContractError("wrong_type", "guarantees must be a tuple of strings")
        if len(set(self.guarantees)) != len(self.guarantees):
            raise ContractError("duplicate_guarantee", "guarantees must be unique")
        unknown = set(self.guarantees) - all_fields(self.operation)
        if unknown:
            raise ContractError("unknown_guarantee",
                                f"{self.operation} cannot guarantee {sorted(unknown)}")
        missing = guaranteed_fields(self.operation, self.level) - set(self.guarantees)
        if missing:
            raise ContractError("guarantee_missing",
                                f"level {self.level} {self.operation} must guarantee "
                                f"{sorted(missing)}")

    @classmethod
    def from_dict(cls, data: object) -> ToolDeclaration:
        """Build a declaration from its JSON object. Unknown keys are rejected here."""
        if not isinstance(data, Mapping):
            raise ContractError("wrong_type", "declaration must be an object")
        allowed = {"name", "operation", "access", "level", "guarantees", "schema"}
        unknown = set(data) - allowed
        if unknown:
            raise ContractError("unknown_key", f"declaration has unknown keys {sorted(unknown)}")
        for key in ("name", "operation", "access", "level"):
            if key not in data:
                raise ContractError("missing_key", f"declaration is missing {key!r}")
        guarantees = data.get("guarantees", [])
        if not isinstance(guarantees, list):
            raise ContractError("wrong_type", "guarantees must be an array")
        return cls(name=data["name"], operation=data["operation"], access=data["access"],
                   level=data["level"], guarantees=tuple(guarantees),
                   schema=data.get("schema", SCHEMA_ID))


@dataclass(frozen=True)
class Skip:
    """An item the source did not search or check, and why."""

    locator: str
    reason: str


@dataclass(frozen=True)
class Scope:
    """What a result searched, what it skipped, and how fresh the data is (ISO-8601)."""

    searched: tuple[str, ...]
    skipped: tuple[Skip, ...]
    freshness: str | None


@dataclass(frozen=True)
class Source:
    """One catalogue entry."""

    id: str
    title: str
    size: int | None
    freshness: str | None
    searchable: bool


@dataclass(frozen=True)
class Hit:
    """One search or scan hit. `locator` and `digest` make it citable."""

    locator: str
    digest: str
    snippet: str = ""
    line: int | None = None


@dataclass(frozen=True)
class ListResult:
    """A parsed catalogue, search, query or scan result (one page)."""

    operation: str
    items: tuple[Any, ...]
    total: int | None = None
    truncated: bool | None = None
    cursor: str | None = None
    items_checked: int | None = None
    scope: Scope | None = None
    key_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReadResult:
    """A parsed read result: exact content, its version and its digest."""

    locator: str
    digest: str
    content: str
    version: str | None = None


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp. A trailing Z means UTC. Raises ContractError if invalid."""
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError("bad_timestamp", f"{value!r} is not an ISO-8601 timestamp") from exc


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("wrong_type", f"{name} must be an object")
    return value


def _req_str(data: Mapping[str, Any], key: str) -> str:
    if key not in data or data[key] is None:
        raise ContractError("missing_field", f"{key} is required")
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ContractError("wrong_type", f"{key} must be a non-empty string")
    return value


def _opt_str(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ContractError("wrong_type", f"{key} must be a string or null")
    return value


def _opt_int(data: Mapping[str, Any], key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError("wrong_type", f"{key} must be a non-negative integer or null")
    return value


def _opt_bool(data: Mapping[str, Any], key: str) -> bool | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ContractError("wrong_type", f"{key} must be a boolean or null")
    return value


def _str_list(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ContractError("wrong_type", f"{name} must be an array")
    out = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ContractError("wrong_type", f"{name} must hold non-empty strings")
        out.append(item)
    return tuple(out)


def _parse_skip(raw: object) -> Skip:
    data = _mapping(raw, "skipped item")
    return Skip(locator=_req_str(data, "locator"), reason=_req_str(data, "reason"))


def _parse_scope(raw: object) -> Scope:
    data = _mapping(raw, "scope")
    skipped = data.get("skipped", [])
    if not isinstance(skipped, list):
        raise ContractError("wrong_type", "scope.skipped must be an array")
    return Scope(searched=_str_list(data.get("searched", []), "scope.searched"),
                 skipped=tuple(_parse_skip(item) for item in skipped),
                 freshness=_opt_str(data, "freshness"))


def _parse_item(operation: str, raw: object) -> Any:
    data = _mapping(raw, "item")
    if operation == "catalogue":
        source_id = _req_str(data, "id")
        title = _opt_str(data, "title") or source_id
        searchable = _opt_bool(data, "searchable")
        return Source(id=source_id, title=title, size=_opt_int(data, "size"),
                      freshness=_opt_str(data, "freshness"),
                      searchable=True if searchable is None else searchable)
    if operation == "query":
        return dict(data)
    return Hit(locator=_req_str(data, "locator"), digest=_req_str(data, "digest"),
               snippet=_opt_str(data, "snippet") or "", line=_opt_int(data, "line"))


def parse_list(operation: str, payload: object) -> ListResult:
    """Parse a catalogue, search, query or scan result. Shape only: levels.py checks meaning.

    Raises ContractError (reason = snake_case code) when a present field has the wrong shape
    or an item is missing a required key.
    """
    if operation not in ITEMS_KEY:
        raise ContractError("unknown_operation", f"{operation} is not a list operation")
    data = _mapping(payload, "result")
    key = ITEMS_KEY[operation]
    raw_items = data.get(key)
    if not isinstance(raw_items, list):
        raise ContractError("missing_items", f"{key} must be an array")
    items = tuple(_parse_item(operation, raw) for raw in raw_items)
    scope = None if data.get("scope") is None else _parse_scope(data["scope"])
    return ListResult(
        operation=operation,
        items=items,
        total=_opt_int(data, "total"),
        truncated=_opt_bool(data, "truncated"),
        cursor=_opt_str(data, "cursor"),
        items_checked=_opt_int(data, "items_checked"),
        scope=scope,
        key_columns=_str_list(data.get("key_columns", []), "key_columns"),
    )


def parse_read(payload: object) -> ReadResult:
    """Parse a read result. Raises ContractError on shape errors."""
    data = _mapping(payload, "result")
    content = data.get("content")
    if not isinstance(content, str):
        raise ContractError("missing_field", "content must be a string")
    return ReadResult(locator=_req_str(data, "locator"), digest=_req_str(data, "digest"),
                      content=content, version=_opt_str(data, "version"))
