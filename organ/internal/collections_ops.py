"""M2 collection operations: filter, sort, count, group, aggregate and set operations.

One operation, `M2_collection`, selected by the `operation` argument. Records are JSON objects.
Predicates are a flat, typed DSL: a combine mode ("all" or "any") over a list of conditions
`{field, op, value}`. Every field must exist in every record, and each field must hold one
scalar kind (number, string, bool or null). Mixed kinds refuse. Comparing a null value with
an ordering operator is `ambiguous`, not false.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any

from organ.graph.errors import SchemaError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate

PRODUCER = "organ.internal.collections_ops"
OPERATION = "M2_collection"
MAX_ITEMS = 10_000
MAX_CONDITIONS = 16
MAX_SORT_KEYS = 4
COMPARE_OPS = ("eq", "ne", "lt", "le", "gt", "ge", "in", "contains", "startswith")
ORDER_OPS = ("lt", "le", "gt", "ge")
OPERATIONS = ("filter", "sort", "count", "group", "aggregate",
              "union", "intersection", "difference")
AGGREGATES = ("sum", "min", "max", "avg")

_CONDITION = {
    "type": "object",
    "properties": {
        "field": {"type": "string"},
        "op": {"type": "string", "enum": ["eq", "ne", "lt", "le", "gt", "ge", "in",
                                          "contains", "startswith", "is_null", "not_null"]},
        "value": {"description": "Scalar; a list of scalars for 'in'. Absent for null tests."},
    },
    "required": ["field", "op"],
    "additionalProperties": False,
}

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "enum": list(OPERATIONS)},
        "items": {"type": "array", "items": {"type": "object"},
                  "description": "Records (JSON objects) for filter, sort, count, group, "
                                 "aggregate."},
        "predicate": {
            "type": "object",
            "properties": {
                "combine": {"type": "string", "enum": ["all", "any"]},
                "conditions": {"type": "array", "items": _CONDITION},
            },
            "required": ["combine", "conditions"],
            "additionalProperties": False,
        },
        "sort_by": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"field": {"type": "string"},
                               "order": {"type": "string", "enum": ["asc", "desc"]}},
                "required": ["field", "order"],
                "additionalProperties": False,
            },
        },
        "field": {"type": "string", "description": "Group key or aggregated field."},
        "aggregate": {"type": "string", "enum": list(AGGREGATES)},
        "left": {"type": "array", "items": {}, "description": "Scalars for set operations."},
        "right": {"type": "array", "items": {}, "description": "Scalars for set operations."},
    },
    "required": ["operation"],
    "additionalProperties": False,
}

# Arguments each operation may use, and the ones it must have.
_USES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "filter": (frozenset({"items", "predicate"}), frozenset({"items", "predicate"})),
    "sort": (frozenset({"items", "sort_by"}), frozenset({"items", "sort_by"})),
    "count": (frozenset({"items", "predicate"}), frozenset({"items"})),
    "group": (frozenset({"items", "field"}), frozenset({"items", "field"})),
    "aggregate": (frozenset({"items", "predicate", "field", "aggregate"}),
                  frozenset({"items", "field", "aggregate"})),
    "union": (frozenset({"left", "right"}), frozenset({"left", "right"})),
    "intersection": (frozenset({"left", "right"}), frozenset({"left", "right"})),
    "difference": (frozenset({"left", "right"}), frozenset({"left", "right"})),
}


class _Refusal(Exception):
    """Internal: stops an operation with a status and a closed reason code."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _kind(value: object) -> str | None:
    """Scalar kind of a JSON value, or None for lists, objects and non-finite numbers."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number" if not isinstance(value, float) or math.isfinite(value) else None
    if isinstance(value, str):
        return "string"
    return None


def _norm(value: object) -> object:
    """Canonical form for equality: integral floats become ints. Bools stay distinct."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _key(value: object) -> str:
    return json.dumps(_norm(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _records(items: object) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        raise _Refusal("failed", "wrong_type")
    if len(items) > MAX_ITEMS:
        raise _Refusal("failed", "too_many_items")
    for item in items:
        if not isinstance(item, dict):
            raise _Refusal("failed", "item_not_record")
    return items


def _column(records: list[dict[str, Any]], field: str) -> str:
    """Return the one scalar kind of `field` across records ('null' if all are null)."""
    kinds: set[str] = set()
    for record in records:
        if field not in record:
            raise _Refusal("failed", "missing_field")
        kind = _kind(record[field])
        if kind is None:
            raise _Refusal("failed", "non_scalar_field")
        kinds.add(kind)
    concrete = kinds - {"null"}
    if len(concrete) > 1:
        raise _Refusal("failed", "mixed_field_types")
    return concrete.pop() if concrete else "null"


def _check_condition(cond: object, records: list[dict[str, Any]]) -> tuple[str, str, Any]:
    if not isinstance(cond, dict):
        raise _Refusal("failed", "wrong_type")
    op = cond.get("op")
    field = cond.get("field")
    if op not in COMPARE_OPS and op not in ("is_null", "not_null"):
        raise _Refusal("failed", "unknown_operator")
    if not isinstance(field, str):
        raise _Refusal("failed", "wrong_type")
    if op in ("is_null", "not_null"):
        if "value" in cond:
            raise _Refusal("failed", "unexpected_value")
        _column(records, field)
        return field, op, None
    if "value" not in cond:
        raise _Refusal("failed", "missing_value")
    value = cond["value"]
    column = _column(records, field)
    if op == "in":
        if not isinstance(value, list) or not value:
            raise _Refusal("failed", "wrong_type")
        for element in value:
            kind = _kind(element)
            if kind is None or (kind != "null" and column not in ("null", kind)):
                raise _Refusal("failed", "type_mismatch")
        return field, op, [_norm(e) for e in value]
    kind = _kind(value)
    if kind is None:
        raise _Refusal("failed", "non_scalar_value")
    if op in ("eq", "ne"):
        if kind != "null" and column != "null" and kind != column:
            raise _Refusal("failed", "type_mismatch")
    elif op in ORDER_OPS:
        if kind not in ("number", "string") or column not in ("null", kind):
            raise _Refusal("failed", "type_mismatch")
    else:  # contains, startswith
        if kind != "string" or column not in ("string", "null"):
            raise _Refusal("failed", "type_mismatch")
    return field, op, _norm(value)


def _test(record: dict[str, Any], field: str, op: str, value: Any) -> bool:
    current = record[field]
    if op == "is_null":
        return current is None
    if op == "not_null":
        return current is not None
    if op in ORDER_OPS or op in ("contains", "startswith"):
        if current is None:
            raise _Refusal("ambiguous", "null_in_comparison")
    if op == "eq":
        return _norm(current) == value
    if op == "ne":
        return _norm(current) != value
    if op == "in":
        return _norm(current) in value
    if op == "contains":
        return value in current
    if op == "startswith":
        return current.startswith(value)
    if op == "lt":
        return current < value
    if op == "le":
        return current <= value
    if op == "gt":
        return current > value
    return current >= value


def _predicate(predicate: object, records: list[dict[str, Any]]) -> list[bool]:
    if not isinstance(predicate, dict):
        raise _Refusal("failed", "wrong_type")
    conditions = predicate.get("conditions")
    combine = predicate.get("combine")
    if combine not in ("all", "any"):
        raise _Refusal("failed", "unknown_combine")
    if not isinstance(conditions, list) or not conditions:
        raise _Refusal("failed", "empty_predicate")
    if len(conditions) > MAX_CONDITIONS:
        raise _Refusal("failed", "too_many_conditions")
    checked = [_check_condition(c, records) for c in conditions]
    results = []
    for record in records:
        hits = [_test(record, field, op, value) for field, op, value in checked]
        results.append(all(hits) if combine == "all" else any(hits))
    return results


def _json_number(value: Fraction) -> int | float:
    if value.denominator == 1 and abs(value.numerator) < 2 ** 53:
        return int(value.numerator)
    try:
        return float(value)
    except OverflowError as exc:
        raise _Refusal("failed", "result_out_of_float_range") from exc


def _exact_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _exact_number(value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Refusal("failed", "type_mismatch")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _Refusal("failed", "non_finite_value")
        return Fraction(repr(value))
    return Fraction(value)


def _filter(args: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    records = _records(args["items"])
    flags = _predicate(args["predicate"], records)
    return [r for r, keep in zip(records, flags) if keep], len(records)


def _sort(args: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    records = _records(args["items"])
    keys = args["sort_by"]
    if not isinstance(keys, list) or not keys or len(keys) > MAX_SORT_KEYS:
        raise _Refusal("failed", "invalid_sort_keys")
    parsed = []
    for key in keys:
        if not isinstance(key, dict) or key.get("order") not in ("asc", "desc"):
            raise _Refusal("failed", "invalid_sort_keys")
        field = key.get("field")
        if not isinstance(field, str):
            raise _Refusal("failed", "invalid_sort_keys")
        if records:
            column = _column(records, field)
            if any(r[field] is None for r in records):
                raise _Refusal("ambiguous", "null_in_sort_key")
            if column not in ("number", "string", "bool"):
                raise _Refusal("failed", "unorderable_field")
        parsed.append((field, key["order"] == "desc"))
    ordered = list(records)
    # Stable sorts applied from the least significant key to the most significant one.
    for field, descending in reversed(parsed):
        ordered.sort(key=lambda r, f=field: r[f], reverse=descending)
    return ordered, len(records)


def _count(args: dict[str, Any]) -> tuple[int, int]:
    records = _records(args["items"])
    if "predicate" not in args:
        return len(records), len(records)
    return sum(_predicate(args["predicate"], records)), len(records)


def _group(args: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    records = _records(args["items"])
    field = args["field"]
    _column(records, field)
    groups: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        key = _key(record[field])
        if key not in groups:
            groups[key] = {"key": _norm(record[field]), "count": 0, "indexes": []}
        groups[key]["count"] += 1
        groups[key]["indexes"].append(index)
    return list(groups.values()), len(records)


def _aggregate(args: dict[str, Any]) -> tuple[dict[str, Any], int]:
    records = _records(args["items"])
    field = args["field"]
    name = args["aggregate"]
    if name not in AGGREGATES:
        raise _Refusal("failed", "unknown_aggregate")
    if "predicate" in args:
        flags = _predicate(args["predicate"], records)
        records = [r for r, keep in zip(records, flags) if keep]
    if records:
        column = _column(records, field)
        if any(r[field] is None for r in records):
            raise _Refusal("ambiguous", "null_in_aggregate")
        if column != "number":
            raise _Refusal("failed", "type_mismatch")
    values = [_exact_number(r[field]) for r in records]
    if not values:
        if name == "sum":
            total: Fraction = Fraction(0)
        else:
            raise _Refusal("missing", "empty_input")
    elif name == "sum":
        total = sum(values, Fraction(0))
    elif name == "avg":
        total = sum(values, Fraction(0)) / len(values)
    elif name == "min":
        total = min(values)
    else:
        total = max(values)
    exact = _exact_text(total)
    return {"aggregate": name, "value": _json_number(total), "exact": exact,
            "count": len(values)}, len(records)


def _set_input(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise _Refusal("failed", "wrong_type")
    if len(value) > MAX_ITEMS:
        raise _Refusal("failed", "too_many_items")
    for element in value:
        if _kind(element) is None:
            raise _Refusal("failed", "non_scalar_element")
    return value


def _unique(values: list[Any]) -> list[Any]:
    seen: dict[str, Any] = {}
    for value in values:
        seen.setdefault(_key(value), _norm(value))
    return list(seen.values())


def _sets(operation: str, args: dict[str, Any]) -> tuple[list[Any], int]:
    left = _set_input(args["left"])
    right = _set_input(args["right"])
    right_keys = {_key(v) for v in right}
    if operation == "union":
        return _unique(left + right), len(left) + len(right)
    if operation == "intersection":
        return [v for v in _unique(left) if _key(v) in right_keys], len(left) + len(right)
    return [v for v in _unique(left) if _key(v) not in right_keys], len(left) + len(right)


def _run(args: dict[str, Any]) -> OrganResult:
    operation = args["operation"]
    if operation not in OPERATIONS:
        raise _Refusal("failed", "unknown_operation")
    allowed, required = _USES[operation]
    present = set(args)
    if present - allowed - {"operation"}:
        raise _Refusal("failed", "unexpected_argument")
    if required - present:
        raise _Refusal("failed", "missing_argument")
    if operation == "filter":
        value, count = _filter(args)
    elif operation == "sort":
        value, count = _sort(args)
    elif operation == "count":
        value, count = _count(args)
    elif operation == "group":
        value, count = _group(args)
    elif operation == "aggregate":
        value, count = _aggregate(args)
    else:
        value, count = _sets(operation, args)
    source = {"operation": operation, "input_count": count}
    if operation == "count":
        return OrganResult(status="done", value=value, evidence=(("number", value, source),))
    if operation == "aggregate":
        return OrganResult(status="done", value=value, evidence=(("number", value["value"],
                                                                 source),))
    return OrganResult(status="done", value=value, evidence=(("collection", value, source),))


def evaluate(args: object) -> OrganResult:
    """Run one M2 call. Invalid input returns a typed failure; it never raises."""
    if not isinstance(args, dict):
        return OrganResult(status="failed", reason="wrong_type")
    try:
        validate(args, PARAMETERS)
    except SchemaError as exc:
        return OrganResult(status="failed", reason=exc.reason)
    try:
        return _run(args)
    except _Refusal as refusal:
        return OrganResult(status=refusal.status, reason=refusal.reason)


def _invoke(args: dict[str, Any]) -> OrganResult:
    return evaluate(args)


def collection_operations() -> tuple[Operation, ...]:
    """Return the M2 operation for the executor catalogue. Pure; reads only its arguments."""
    return (Operation(name=OPERATION, parameters=PARAMETERS, access="read", invoke=_invoke,
                      producer=PRODUCER),)
