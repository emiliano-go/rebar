"""Adapters: saved statements, record rows, table rows and tool results become facts in the store.

Each adapter writes the raw source first (kind "text" for statements, "record" for rows and tool
output), then one fact item per fact, whose only parent is that raw item. Every row is validated
before anything is written, so a bad value refuses the whole batch and the store is unchanged.
Missing or null fields produce no fact and are listed in the report as absent. No adapter guesses
a type, a unit or an entity: the schema says which field holds each one.

`complete` is the caller's declaration that the batch is the whole of its source (for example a
full table scan). It is recorded on every fact; nothing infers it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.store import EvidenceStore
from organ.internal.factset import (VTYPES, Fact, FactError, Value, normalize_attribute)

PRODUCER = "organ.internal.adapters"
_ROW_KEYS = frozenset({"entity_field", "fields", "valid_from_field", "valid_to_field"})
_FIELD_KEYS = frozenset({"field", "vtype", "unit", "unit_field"})
_UNIT_NONE = ""


class AdapterError(GraphError):
    """A batch is refused before anything is written. `reason` is a snake_case code."""


@dataclass(frozen=True)
class FieldSpec:
    """One attribute read from one row field. `unit` is fixed; `unit_field` names a row field."""

    field: str
    vtype: str
    unit: str = _UNIT_NONE
    unit_field: str = ""


@dataclass(frozen=True)
class RowSchema:
    """Which row field names the entity (or the key columns) and which fields become facts."""

    fields: Mapping[str, FieldSpec]
    entity_field: str = ""
    valid_from_field: str = ""
    valid_to_field: str = ""

    @staticmethod
    def from_json(data: object) -> RowSchema:
        """Parse the JSON form: {entity_field?, fields: {attr: {field, vtype, unit?}}}."""
        if not isinstance(data, Mapping) or not set(data) <= _ROW_KEYS:
            raise AdapterError("bad_schema", "a row schema has entity_field, fields and valid time")
        raw_fields = data.get("fields")
        if not isinstance(raw_fields, Mapping) or not raw_fields:
            raise AdapterError("bad_schema", "a row schema needs at least one field")
        fields: dict[str, FieldSpec] = {}
        for attr, spec in raw_fields.items():
            if not isinstance(spec, Mapping) or not set(spec) <= _FIELD_KEYS:
                raise AdapterError("bad_schema", f"field {attr!r} has unknown keys")
            if not isinstance(spec.get("field"), str) or not spec["field"]:
                raise AdapterError("bad_schema", f"field {attr!r} needs a row field name")
            if spec.get("vtype") not in VTYPES:
                raise AdapterError("bad_schema", f"field {attr!r} vtype must be one of {VTYPES}")
            unit = spec.get("unit", _UNIT_NONE)
            unit_field = spec.get("unit_field", "")
            if unit and unit_field:
                raise AdapterError("bad_schema", f"field {attr!r} sets unit and unit_field")
            if spec["vtype"] != "number" and (unit or unit_field):
                raise AdapterError("bad_schema", f"field {attr!r}: only numbers carry a unit")
            try:
                name = normalize_attribute(attr)
            except FactError as exc:
                raise AdapterError("bad_schema", exc.message) from exc
            fields[name] = FieldSpec(spec["field"], spec["vtype"], unit, unit_field)
        return RowSchema(fields=fields, entity_field=data.get("entity_field", ""),
                         valid_from_field=data.get("valid_from_field", ""),
                         valid_to_field=data.get("valid_to_field", ""))


@dataclass(frozen=True)
class Report:
    """What an adapter wrote. `absent` lists fields that were missing or null, not guessed."""

    raw: tuple[str, ...]
    facts: tuple[str, ...]
    absent: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _Pending:
    raw: Any
    source: dict[str, Any]
    facts: tuple[Fact, ...]


def _json(value: Any, name: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AdapterError("not_json", f"{name} is not JSON-compatible") from exc


def _write(store: EvidenceStore, pending: Sequence[_Pending], raw_kind: str, producer: str,
           ) -> Report:
    raw_ids: list[str] = []
    fact_ids: list[str] = []
    absent: list[dict[str, Any]] = []
    for unit in pending:
        raw_id = store.add(raw_kind, unit.raw, producer, unit.source, status="raw")
        raw_ids.append(raw_id)
        for fact in unit.facts:
            bound = replace(fact, source=raw_id)
            fact_ids.append(store.add("record", bound.payload(), producer,
                                      {"adapter": unit.source.get("adapter", "")},
                                      parents=(raw_id,), status="extracted"))
    return Report(raw=tuple(raw_ids), facts=tuple(fact_ids), absent=tuple(absent))


def _fact(entity: str, attribute: str, value: Value, *, complete: bool, confidence: float,
          valid_from: str | None, valid_to: str | None) -> Fact:
    return Fact(entity=entity, attribute=attribute, value=value, source="pending",
                confidence=confidence, valid_from=valid_from, valid_to=valid_to,
                complete=complete)


def _check_confidence(confidence: object) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
            or not 0.0 <= confidence <= 1.0:
        raise AdapterError("bad_confidence", "confidence must be within [0, 1]")
    return float(confidence)


def from_statements(store: EvidenceStore, statements: Sequence[Mapping[str, Any]], *,
                    producer: str = PRODUCER) -> Report:
    """Saved memory statements, already extracted as triples with a typed value.

    Each statement: {statement_id, subject, attribute, value, vtype, unit?, valid_from?,
    valid_to?, confidence?}. Statements are never complete: they are a partial record.
    """
    allowed = {"statement_id", "subject", "attribute", "value", "vtype", "unit", "valid_from",
               "valid_to", "confidence"}
    pending: list[_Pending] = []
    for index, stmt in enumerate(statements):
        if not isinstance(stmt, Mapping) or not {"statement_id", "subject", "attribute",
                                                 "value", "vtype"} <= set(stmt) \
                or set(stmt) - allowed:
            raise AdapterError("bad_statement", f"statement {index} has the wrong keys")
        raw = dict(stmt)
        _json(raw, "statement")
        try:
            value = Value.from_json({"vtype": stmt["vtype"], "value": stmt["value"],
                                     "unit": stmt.get("unit", "")})
            fact = _fact(stmt["subject"], normalize_attribute(stmt["attribute"]), value,
                         complete=False,
                         confidence=_check_confidence(stmt.get("confidence", 1.0)),
                         valid_from=stmt.get("valid_from"), valid_to=stmt.get("valid_to"))
        except FactError as exc:
            raise AdapterError("bad_value", f"statement {index}: {exc.message}") from exc
        pending.append(_Pending(raw=raw, source={"adapter": "statements",
                                                 "statement_id": stmt["statement_id"]},
                                facts=(fact,)))
    return _write(store, pending, "text", producer)


def from_rows(store: EvidenceStore, rows: Sequence[Mapping[str, Any]], schema: RowSchema, *,
              complete: bool, producer: str = PRODUCER, adapter: str = "rows",
              table: str = "", key_columns: Sequence[str] = ()) -> Report:
    """Record rows (expenses, contacts, meetings, ...). The entity is `entity_field` or, for a
    table, the key columns joined under the table name, which must then be unique."""
    if key_columns and not table:
        raise AdapterError("bad_schema", "key_columns needs a table name")
    if not key_columns and not schema.entity_field:
        raise AdapterError("bad_schema", "rows need entity_field or key_columns")
    seen: set[str] = set()
    pending: list[_Pending] = []
    absent: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise AdapterError("wrong_type", f"row {index} is not an object")
        raw = dict(row)
        _json(raw, f"row {index}")
        entity = _entity(row, index, schema, table, key_columns)
        if key_columns:
            if entity in seen:
                raise AdapterError("duplicate_key", f"row {index} repeats key {entity}")
            seen.add(entity)
        facts: list[Fact] = []
        valid_from = _time(row, schema.valid_from_field, index)
        valid_to = _time(row, schema.valid_to_field, index)
        for attr, spec in schema.fields.items():
            if row.get(spec.field) is None:
                absent.append({"row": index, "attribute": attr, "field": spec.field})
                continue
            unit = spec.unit
            if spec.unit_field:
                unit = row.get(spec.unit_field)
                if unit is None:
                    absent.append({"row": index, "attribute": attr, "field": spec.unit_field})
                    continue
            try:
                value = Value.from_json({"vtype": spec.vtype, "value": row[spec.field],
                                         "unit": unit})
                facts.append(_fact(entity, attr, value, complete=complete, confidence=1.0,
                                   valid_from=valid_from, valid_to=valid_to))
            except FactError as exc:
                raise AdapterError("bad_value", f"row {index} field {spec.field}: "
                                                f"{exc.message}") from exc
        pending.append(_Pending(raw=raw, source={"adapter": adapter, "table": table,
                                                 "row": index}, facts=tuple(facts)))
    report = _write(store, pending, "record", producer)
    return replace(report, absent=tuple(absent))


def _entity(row: Mapping[str, Any], index: int, schema: RowSchema, table: str,
            key_columns: Sequence[str]) -> str:
    if key_columns:
        parts = []
        for column in key_columns:
            if row.get(column) is None:
                raise AdapterError("missing_key", f"row {index} has no key column {column!r}")
            parts.append(f"{column}={row[column]}")
        if len(key_columns) == 1:
            return str(row[key_columns[0]])
        return f"{table}/" + "|".join(parts)
    entity = row.get(schema.entity_field)
    if not isinstance(entity, (str, int)) or isinstance(entity, bool) or str(entity) == "":
        raise AdapterError("missing_key", f"row {index} has no entity in {schema.entity_field!r}")
    return str(entity)


def _time(row: Mapping[str, Any], field_name: str, index: int) -> str | None:
    if not field_name:
        return None
    value = row.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise AdapterError("bad_value", f"row {index} valid time must be an ISO date text")
    return value


def from_table(store: EvidenceStore, table: str, rows: Sequence[Mapping[str, Any]],
               key_columns: Sequence[str], schema: RowSchema, *, complete: bool,
               producer: str = PRODUCER) -> Report:
    """Table or database rows keyed by `key_columns`, which must be unique. A single key column
    is the entity id itself, so the same entity matches across sources; a composite key becomes
    "<table>/k=v|..."."""
    if not key_columns:
        raise AdapterError("bad_schema", "a table needs key_columns")
    return from_rows(store, rows, schema, complete=complete, producer=producer,
                     adapter="table", table=table, key_columns=tuple(key_columns))


def from_tool_result(store: EvidenceStore, tool: str, output: object, schema: RowSchema, *,
                     complete: bool = False, producer: str = PRODUCER) -> Report:
    """Structured tool output: a row object or a list of them. Complete only if the tool says so."""
    if not isinstance(tool, str) or not tool.strip():
        raise AdapterError("empty_value", "tool name must be non-empty")
    if isinstance(output, Mapping):
        rows: list[Mapping[str, Any]] = [output]
    elif isinstance(output, list):
        rows = output
    else:
        raise AdapterError("wrong_type", "tool output must be an object or a list of objects")
    return from_rows(store, rows, schema, complete=complete, producer=producer,
                     adapter=f"tool:{tool}")
