"""Typed programs over facts: a JSON operation algebra, a type checker and an exact interpreter.

A program is JSON data: {"version": 1, "let": [{"name", "expr"}, ...], "return": expr}.
An expr is {"op": NAME, ...fields}. Let names are bound once, in order, and may be used by later
expressions with {"op": "ref", "name": NAME}. Nothing else is named, and there is no recursion.

Static types: "facts", "entities", and scalars "value" (unknown vtype), "number", "date", "bool",
"text", "entity". The checker refuses a program before any evaluation: unknown ops or fields,
wrong argument types, bad literals, depth or size over budget. Runtime checks (vtype, unit,
precision, missing or conflicting evidence) yield a typed outcome, never a guess.

Outcome: status is "done", "missing" (exactly which entity and attribute), "ambiguous" (the
candidates), "conflict" (the facts that disagree) or "refused" (a reason code). Every result
carries derivation steps; each step names the evidence ids it read. `complete` is true only when
every source that could change the result declared itself complete (see factset.FactSet.covered).
count, exists and aggregate report that flag and never claim more.

Operations (fields in brackets are optional):
  find {attribute, [entity]} -> facts          entity {id} -> entities
  follow {from: entities, path: [attr...], [on_missing: fail|skip]} -> entities
  filter {input: facts|entities, where: pred} -> same type
  subjects {input: facts} -> entities          targets {input: facts} -> entities (entity values)
  get {entity: entities (one), attribute, [as_of: date]} -> value
  lit {literal} -> value                       today {} -> date (injected)
  count {input} -> number                      exists {input} -> bool
  aggregate {fn: sum|min|max|avg, input: facts} -> number
  arith {fn: add|subtract, left: number, right: number} -> number
  convert {input: number, unit} -> number
  date_diff {start: date, end: date, unit: day|month|year} -> number
  age {birth: date, [as_of: date]} -> number (whole years, at the coarser precision)
  compare {cmp: eq|ne|lt|le|gt|ge, left: value, right: value} -> bool
  logic {fn: and|or|not, args: [bool...]} -> bool
  ref {name} -> the type of that let binding

Predicates (filter.where): {"and": [...]}, {"or": [...]}, {"not": pred}, or
{"cmp": OP, "left": operand, "right": operand} where an operand is {"attr": name} (the subject's
value of that attribute), {"value": true} (the fact's own value; facts only) or {"lit": literal}.
A literal is {"vtype": text|number|bool|date|entity, "value": ..., "unit": ""}.
"""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from organ.graph.errors import GraphError, SchemaError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate
from organ.graph.store import EvidenceStore
from organ.internal.factset import (ATTRIBUTE_RE, Fact, FactError, FactSet, Value, canon_value,
                                    parse_date)

VERSION = 1
MAX_NODES = 256
MAX_DEPTH = 48
MAX_LETS = 16
MAX_PATH = 8
MAX_ARGS = 16
MAX_ITEMS = 10_000
MAX_PROGRAMS = 8
TOP_KEYS = frozenset({"version", "let", "return"})
SCALAR_TYPES = ("value", "number", "date", "bool", "text", "entity")
_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_UNITS: dict[str, tuple[str, Fraction]] = {
    "m": ("length", Fraction(1)), "km": ("length", Fraction(1000)),
    "cm": ("length", Fraction(1, 100)), "mm": ("length", Fraction(1, 1000)),
    "in": ("length", Fraction("0.0254")), "ft": ("length", Fraction("0.3048")),
    "yd": ("length", Fraction("0.9144")), "mi": ("length", Fraction("1609.344")),
    "g": ("mass", Fraction(1)), "kg": ("mass", Fraction(1000)),
    "oz": ("mass", Fraction("28.349523125")), "lb": ("mass", Fraction("453.59237")),
    "s": ("time", Fraction(1)), "min": ("time", Fraction(60)),
    "h": ("time", Fraction(3600)), "day": ("time", Fraction(86400)),
    "week": ("time", Fraction(604800)),
}
_CMP = ("eq", "ne", "lt", "le", "gt", "ge")
_ORDER_CMP = ("lt", "le", "gt", "ge")
_ORDER = {"day": 0, "month": 1, "year": 2}


class ProgramError(GraphError):
    """A program is refused before evaluation. `reason` is a snake_case code."""


class _Halt(Exception):
    """Internal: evaluation stops with a typed non-done status."""

    def __init__(self, status: str, reason: str = "", *, missing: dict[str, str] | None = None,
                 candidates: tuple[str, ...] = (), facts: tuple[str, ...] = ()) -> None:
        super().__init__(reason or status)
        self.status = status
        self.reason = reason
        self.missing = missing
        self.candidates = candidates
        self.facts = facts


@dataclass(frozen=True)
class Outcome:
    """Result of one program. `value` is JSON and set only when status is "done"."""

    status: str
    value: Any = None
    complete: bool = False
    steps: tuple[dict[str, Any], ...] = ()
    parents: tuple[str, ...] = ()
    reason: str = ""
    missing: dict[str, str] | None = None
    candidates: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"status": self.status, "value": self.value, "complete": self.complete,
                "steps": list(self.steps), "parents": list(self.parents),
                "reason": self.reason, "missing": self.missing,
                "candidates": list(self.candidates), "facts": list(self.facts)}


# -- static checks -----------------------------------------------------------------------------

def _fits(actual: str, allowed: Sequence[str]) -> bool:
    if actual in allowed:
        return True
    if actual == "value" and any(a in SCALAR_TYPES for a in allowed):
        return True
    return "value" in allowed and actual in SCALAR_TYPES


def _need(node: Mapping[str, Any], required: Sequence[str], optional: Sequence[str] = ()) -> None:
    unknown = set(node) - {"op", *required, *optional}
    if unknown:
        raise ProgramError("unknown_field", f"{node['op']}: unknown fields {sorted(unknown)}")
    missing = set(required) - set(node)
    if missing:
        raise ProgramError("missing_field", f"{node['op']}: missing fields {sorted(missing)}")


def _check_literal(lit: object) -> str:
    if not isinstance(lit, dict):
        raise ProgramError("invalid_literal", "a literal is an object")
    if not {"vtype", "value"} <= set(lit) or set(lit) - {"vtype", "value", "unit"}:
        raise ProgramError("invalid_literal", "a literal has vtype, value and optional unit")
    try:
        if lit["vtype"] == "number":
            _check_number_literal(lit)
        elif lit["vtype"] == "date":
            parse_date(lit["value"])
        elif lit["vtype"] == "bool":
            if not isinstance(lit["value"], bool):
                raise ProgramError("invalid_literal", "bool literal needs a bool")
        else:
            Value(lit["vtype"], lit["value"])
    except FactError as exc:
        raise ProgramError("invalid_literal", exc.message) from exc
    return lit["vtype"]


def _check_number_literal(lit: dict[str, Any]) -> None:
    unit = lit.get("unit", "")
    if not isinstance(unit, str):
        raise ProgramError("invalid_literal", "unit must be text")
    Value.number(lit["value"], unit)


def _check_attr(name: object) -> str:
    if not isinstance(name, str) or not ATTRIBUTE_RE.match(name):
        raise ProgramError("invalid_attribute", f"{name!r} is not a normalized attribute")
    return name


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ProgramError("invalid_text", f"{name} must be non-empty text up to 256 chars")
    return value


def _check_enum(value: object, choices: Sequence[str], name: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ProgramError("invalid_enum", f"{name} must be one of {list(choices)}")
    return value


class _Checker:
    def __init__(self) -> None:
        self.count = 0
        self.lets: dict[str, str] = {}

    def expr(self, node: object, depth: int) -> str:
        if depth > MAX_DEPTH:
            raise ProgramError("too_deep", f"expressions nest deeper than {MAX_DEPTH}")
        self.count += 1
        if self.count > MAX_NODES:
            raise ProgramError("too_large", f"programs have at most {MAX_NODES} nodes")
        if not isinstance(node, dict) or not isinstance(node.get("op"), str):
            raise ProgramError("invalid_node", "an expression is an object with an op")
        op = node["op"]
        handler = getattr(self, f"_op_{op}", None)
        if handler is None:
            raise ProgramError("unknown_op", f"unknown op {op!r}")
        return handler(node, depth + 1)

    def arg(self, node: dict[str, Any], key: str, allowed: Sequence[str], depth: int) -> str:
        actual = self.expr(node[key], depth)
        if not _fits(actual, allowed):
            raise ProgramError("type_mismatch",
                               f"{node['op']}.{key} must be {list(allowed)}, got {actual}")
        return actual

    def _op_ref(self, node, depth):
        _need(node, ["name"])
        name = node["name"]
        if name not in self.lets:
            raise ProgramError("unknown_name", f"no let binding named {name!r}")
        return self.lets[name]

    def _op_find(self, node, depth):
        _need(node, ["attribute"], ["entity"])
        _check_attr(node["attribute"])
        if "entity" in node:
            _check_text(node["entity"], "entity")
        return "facts"

    def _op_entity(self, node, depth):
        _need(node, ["id"])
        _check_text(node["id"], "id")
        return "entities"

    def _op_follow(self, node, depth):
        _need(node, ["from", "path"], ["on_missing"])
        self.arg(node, "from", ("entities",), depth)
        path = node["path"]
        if not isinstance(path, list) or not 1 <= len(path) <= MAX_PATH:
            raise ProgramError("invalid_path", f"path has 1 to {MAX_PATH} attributes")
        for attr in path:
            _check_attr(attr)
        if "on_missing" in node:
            _check_enum(node["on_missing"], ("fail", "skip"), "on_missing")
        return "entities"

    def _op_filter(self, node, depth):
        _need(node, ["input", "where"])
        kind = self.arg(node, "input", ("facts", "entities"), depth)
        self.pred(node["where"], kind, depth + 1)
        return kind

    def pred(self, node: object, kind: str, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise ProgramError("too_deep", f"predicates nest deeper than {MAX_DEPTH}")
        self.count += 1
        if self.count > MAX_NODES:
            raise ProgramError("too_large", f"programs have at most {MAX_NODES} nodes")
        if not isinstance(node, dict) or len(node) != 1:
            raise ProgramError("invalid_predicate", "a predicate has exactly one key")
        (key, body), = node.items()
        if key in ("and", "or"):
            if not isinstance(body, list) or not 1 <= len(body) <= MAX_ARGS:
                raise ProgramError("invalid_predicate", f"{key} needs 1 to {MAX_ARGS} predicates")
            for sub in body:
                self.pred(sub, kind, depth + 1)
            return
        if key == "not":
            self.pred(body, kind, depth + 1)
            return
        if key != "cmp" or not isinstance(body, dict):
            raise ProgramError("invalid_predicate", f"unknown predicate {key!r}")
        if set(body) != {"cmp", "left", "right"}:
            raise ProgramError("invalid_predicate", "cmp needs cmp, left and right")
        _check_enum(body["cmp"], _CMP, "cmp")
        self.operand(body["left"], kind)
        self.operand(body["right"], kind)

    def operand(self, node: object, kind: str) -> None:
        if not isinstance(node, dict) or len(node) != 1:
            raise ProgramError("invalid_operand", "an operand has exactly one key")
        (key, body), = node.items()
        if key == "attr":
            _check_attr(body)
        elif key == "value":
            if body is not True or kind != "facts":
                raise ProgramError("invalid_operand", "{'value': true} applies to facts only")
        elif key == "lit":
            _check_literal(body)
        else:
            raise ProgramError("invalid_operand", f"unknown operand {key!r}")

    def _op_subjects(self, node, depth):
        _need(node, ["input"])
        self.arg(node, "input", ("facts",), depth)
        return "entities"

    def _op_targets(self, node, depth):
        _need(node, ["input"])
        self.arg(node, "input", ("facts",), depth)
        return "entities"

    def _op_get(self, node, depth):
        _need(node, ["entity", "attribute"], ["as_of"])
        self.arg(node, "entity", ("entities",), depth)
        _check_attr(node["attribute"])
        if "as_of" in node:
            self.arg(node, "as_of", ("date",), depth)
        return "value"

    def _op_lit(self, node, depth):
        _need(node, ["literal"])
        return _check_literal(node["literal"])

    def _op_today(self, node, depth):
        _need(node, [])
        return "date"

    def _op_count(self, node, depth):
        _need(node, ["input"])
        self.arg(node, "input", ("facts", "entities"), depth)
        return "number"

    def _op_exists(self, node, depth):
        _need(node, ["input"])
        self.arg(node, "input", ("facts", "entities"), depth)
        return "bool"

    def _op_aggregate(self, node, depth):
        _need(node, ["fn", "input"])
        _check_enum(node["fn"], ("sum", "min", "max", "avg"), "fn")
        self.arg(node, "input", ("facts",), depth)
        return "number"

    def _op_arith(self, node, depth):
        _need(node, ["fn", "left", "right"])
        _check_enum(node["fn"], ("add", "subtract"), "fn")
        self.arg(node, "left", ("number",), depth)
        self.arg(node, "right", ("number",), depth)
        return "number"

    def _op_convert(self, node, depth):
        _need(node, ["input", "unit"])
        self.arg(node, "input", ("number",), depth)
        _check_unit(node["unit"])
        return "number"

    def _op_date_diff(self, node, depth):
        _need(node, ["start", "end", "unit"])
        self.arg(node, "start", ("date",), depth)
        self.arg(node, "end", ("date",), depth)
        _check_enum(node["unit"], ("day", "month", "year"), "unit")
        return "number"

    def _op_age(self, node, depth):
        _need(node, ["birth"], ["as_of"])
        self.arg(node, "birth", ("date",), depth)
        if "as_of" in node:
            self.arg(node, "as_of", ("date",), depth)
        return "number"

    def _op_compare(self, node, depth):
        _need(node, ["cmp", "left", "right"])
        _check_enum(node["cmp"], _CMP, "cmp")
        left = self.arg(node, "left", SCALAR_TYPES, depth)
        right = self.arg(node, "right", SCALAR_TYPES, depth)
        if "value" not in (left, right) and left != right:
            raise ProgramError("type_mismatch", f"compare sides are {left} and {right}")
        return "bool"

    def _op_logic(self, node, depth):
        _need(node, ["fn", "args"])
        _check_enum(node["fn"], ("and", "or", "not"), "fn")
        args = node["args"]
        if not isinstance(args, list) or not 1 <= len(args) <= MAX_ARGS:
            raise ProgramError("invalid_args", f"args has 1 to {MAX_ARGS} expressions")
        if node["fn"] == "not" and len(args) != 1:
            raise ProgramError("invalid_args", "not takes exactly one argument")
        for sub in args:
            actual = self.expr(sub, depth)
            if not _fits(actual, ("bool",)):
                raise ProgramError("type_mismatch", f"logic args must be bool, got {actual}")
        return "bool"


def _check_unit(unit: object) -> None:
    if not isinstance(unit, str) or not unit or not re.match(r"^[A-Za-z]{1,16}$", unit):
        raise ProgramError("invalid_unit", "unit must be letters")


def check(program: object) -> str:
    """Refuse an invalid program. Returns the static type of its return expression."""
    try:
        json.dumps(program, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProgramError("not_json", "a program is JSON data") from exc
    if not isinstance(program, dict) or not set(program) <= TOP_KEYS:
        raise ProgramError("invalid_program", "a program is an object with version, let, return")
    if program.get("version") != VERSION or type(program.get("version")) is not int:
        raise ProgramError("unsupported_version", f"version must be {VERSION}")
    if "return" not in program:
        raise ProgramError("missing_field", "a program needs a return expression")
    checker = _Checker()
    lets = program.get("let", [])
    if not isinstance(lets, list) or len(lets) > MAX_LETS:
        raise ProgramError("invalid_let", f"let has at most {MAX_LETS} bindings")
    for entry in lets:
        if not isinstance(entry, dict) or set(entry) != {"name", "expr"}:
            raise ProgramError("invalid_let", "a binding is {name, expr}")
        name = entry["name"]
        if not isinstance(name, str) or not _IDENT_RE.match(name):
            raise ProgramError("invalid_name", f"binding name {name!r} is not an identifier")
        if name in checker.lets:
            raise ProgramError("duplicate_name", f"binding {name!r} is defined twice")
        checker.lets[name] = checker.expr(entry["expr"], 1)
    return checker.expr(program["return"], 1)


# -- runtime -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Ent:
    entity: str
    parents: tuple[str, ...]


@dataclass(frozen=True)
class _Rows:
    kind: str
    items: tuple[Any, ...]
    complete: bool
    parents: tuple[str, ...]


@dataclass(frozen=True)
class _Scalar:
    value: Value
    complete: bool
    parents: tuple[str, ...]


def _uniq(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def _item_parents(rows: _Rows, item: Any) -> tuple[str, ...]:
    return (item.fact_id,) if rows.kind == "facts" else item.parents


def _to_unit(value: Value, unit: str) -> Fraction:
    """The number of `value` expressed in `unit`. Only the same dimension converts."""
    if value.unit == unit:
        return value.value
    if value.unit in _UNITS and unit in _UNITS and _UNITS[value.unit][0] == _UNITS[unit][0]:
        return value.value * _UNITS[value.unit][1] / _UNITS[unit][1]
    raise _Halt("refused", "unit_mismatch")


def _compare_values(cmp: str, left: Value, right: Value) -> bool:
    """Typed comparison. Mixed vtypes, units or date precisions refuse; nothing is coerced."""
    if left.vtype != right.vtype:
        raise _Halt("refused", "type_mismatch")
    if left.vtype == "number":
        x, y = left.value, _to_unit(right, left.unit)
    elif left.vtype == "date":
        if left.precision != right.precision:
            raise _Halt("refused", "precision_mismatch")
        x, y = left.value, right.value
    elif left.vtype in ("text", "entity", "bool") and cmp not in ("eq", "ne"):
        raise _Halt("refused", "order_on_non_number")
    else:
        x, y = left.value, right.value
    return {"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y, "gt": x > y,
            "ge": x >= y}[cmp]


def _whole(unit: str, start: Value, end: Value) -> int:
    """Whole units from start to end, answered at the coarser of the two precisions.

    Day counts need two day-precision dates. Month counts need month or finer precision; a
    day-to-day month count subtracts one when the day has not yet been reached. Year counts
    use the year index when a year-precision date is involved, else whole months divided by 12
    truncated toward zero. Anything finer than the coarser precision refuses.
    """
    if start.vtype != "date" or end.vtype != "date":
        raise _Halt("refused", "not_date")
    coarse = max(_ORDER[start.precision], _ORDER[end.precision])
    a = parse_date(start.value)[0]
    b = parse_date(end.value)[0]
    if unit == "day":
        if coarse != 0:
            raise _Halt("refused", "precision_too_coarse")
        return (b - a).days
    if unit == "year" and coarse == 2:
        return b.year - a.year
    if unit == "month" and coarse == 2:
        raise _Halt("refused", "precision_too_coarse")
    months = (b.year * 12 + b.month) - (a.year * 12 + a.month)
    if coarse == 0:
        if months > 0 and b.day < a.day:
            months -= 1
        elif months < 0 and b.day > a.day:
            months += 1
    if unit == "month":
        return months
    return int(months / 12)


class _Run:
    def __init__(self, facts: FactSet, today: datetime.date | None) -> None:
        self.facts = facts
        self.today = today
        self.lets: dict[str, Any] = {}
        self.steps: list[dict[str, Any]] = []

    def eval(self, node: dict[str, Any]) -> Any:
        op = node["op"]
        if op == "ref":
            return self.lets[node["name"]]
        result = getattr(self, f"_eval_{op}")(node)
        self.steps.append({"step": f"s{len(self.steps) + 1}", "op": op,
                           "parents": list(result.parents),
                           "result": _summary(result)})
        return result

    def rows(self, node: dict[str, Any], kinds: Sequence[str]) -> _Rows:
        result = self.eval(node)
        if not isinstance(result, _Rows) or result.kind not in kinds:
            raise _Halt("refused", "type_mismatch")
        if len(result.items) > MAX_ITEMS:
            raise _Halt("refused", "too_many_items")
        return result

    def scalar(self, node: dict[str, Any]) -> _Scalar:
        result = self.eval(node)
        if not isinstance(result, _Scalar):
            raise _Halt("refused", "type_mismatch")
        return result

    def _eval_find(self, node):
        entity = node.get("entity")
        found = self.facts.find(node["attribute"], entity)
        complete = self.facts.covered(node["attribute"], entity)
        return _Rows("facts", found, complete, tuple(f.fact_id for f in found))

    def _eval_entity(self, node):
        return _Rows("entities", (_Ent(node["id"], ()),), True, ())

    def _eval_follow(self, node):
        src = self.rows(node["from"], ("entities",))
        on_missing = node.get("on_missing", "fail")
        complete = src.complete
        frontier: tuple[_Ent, ...] = src.items
        for attr in node["path"]:
            nxt: dict[str, list[str]] = {}
            for ent in frontier:
                look = self.facts.lookup(ent.entity, attr)
                if look.status == "missing":
                    if on_missing == "fail":
                        raise _Halt("missing", missing={"entity": ent.entity, "attribute": attr})
                    complete = False
                    continue
                if look.status == "conflict":
                    raise _Halt("conflict", facts=look.ids)
                if look.value.vtype != "entity":
                    raise _Halt("refused", "not_entity")
                complete = complete and self.facts.covered(attr, ent.entity)
                bucket = nxt.setdefault(look.value.value, [])
                bucket.extend(ent.parents)
                bucket.extend(look.ids)
            frontier = tuple(_Ent(k, _uniq(v)) for k, v in nxt.items())
        parents = _uniq(p for e in frontier for p in e.parents)
        return _Rows("entities", frontier, complete, parents)

    def _eval_filter(self, node):
        src = self.rows(node["input"], ("facts", "entities"))
        used: list[str] = []
        keep = tuple(item for item in src.items
                     if self._pred(node["where"], src.kind, item, used))
        parents = _uniq([p for item in keep for p in _item_parents(src, item)] + used)
        return _Rows(src.kind, keep, src.complete, parents)

    def _pred(self, pred: dict[str, Any], kind: str, item: Any, used: list[str]) -> bool:
        (key, body), = pred.items()
        if key == "and":
            verdicts = [self._pred(sub, kind, item, used) for sub in body]
            return all(verdicts)
        if key == "or":
            verdicts = [self._pred(sub, kind, item, used) for sub in body]
            return any(verdicts)
        if key == "not":
            return not self._pred(body, kind, item, used)
        left = self._operand(body["left"], kind, item, used)
        right = self._operand(body["right"], kind, item, used)
        return _compare_values(body["cmp"], left, right)

    def _operand(self, node: dict[str, Any], kind: str, item: Any, used: list[str]) -> Value:
        (key, body), = node.items()
        if key == "value":
            return item.value
        if key == "lit":
            return Value.from_json(body)
        entity = item.entity
        look = self.facts.lookup(entity, body)
        if look.status == "missing":
            raise _Halt("missing", missing={"entity": entity, "attribute": body})
        if look.status == "conflict":
            raise _Halt("conflict", facts=look.ids)
        used.extend(look.ids)
        return look.value

    def _eval_subjects(self, node):
        src = self.rows(node["input"], ("facts",))
        merged: dict[str, list[str]] = {}
        for fact in src.items:
            merged.setdefault(fact.entity, []).append(fact.fact_id)
        items = tuple(_Ent(k, _uniq(v)) for k, v in merged.items())
        return _Rows("entities", items, src.complete, src.parents)

    def _eval_targets(self, node):
        src = self.rows(node["input"], ("facts",))
        merged: dict[str, list[str]] = {}
        for fact in src.items:
            if fact.value.vtype != "entity":
                raise _Halt("refused", "not_entity")
            merged.setdefault(fact.value.value, []).append(fact.fact_id)
        items = tuple(_Ent(k, _uniq(v)) for k, v in merged.items())
        return _Rows("entities", items, src.complete, src.parents)

    def _eval_get(self, node):
        src = self.rows(node["entity"], ("entities",))
        if not src.items:
            raise _Halt("refused", "no_entity")
        if len(src.items) > 1:
            raise _Halt("ambiguous", candidates=tuple(e.entity for e in src.items))
        ent = src.items[0]
        as_of = None
        extra: tuple[str, ...] = ()
        if "as_of" in node:
            day = self.scalar(node["as_of"])
            if day.value.vtype != "date" or day.value.precision != "day":
                raise _Halt("refused", "as_of_needs_day")
            as_of = parse_date(day.value.value)[0]
            extra = day.parents
        look = self.facts.lookup(ent.entity, node["attribute"], as_of)
        if look.status == "missing":
            raise _Halt("missing", missing={"entity": ent.entity, "attribute": node["attribute"]})
        if look.status == "conflict":
            raise _Halt("conflict", facts=look.ids)
        complete = self.facts.covered(node["attribute"], ent.entity)
        parents = _uniq(ent.parents + look.ids + extra)
        return _Scalar(look.value, complete, parents)

    def _eval_lit(self, node):
        return _Scalar(Value.from_json(node["literal"]), True, ())

    def _eval_today(self, node):
        if self.today is None:
            raise _Halt("refused", "no_today")
        return _Scalar(Value.date(self.today.isoformat()), True, ())

    def _eval_count(self, node):
        src = self.rows(node["input"], ("facts", "entities"))
        if src.kind == "facts":
            keys = self._fact_keys(src.items)
            return _Scalar(Value.number(len(keys)), src.complete, src.parents)
        return _Scalar(Value.number(len(src.items)), src.complete, src.parents)

    def _eval_exists(self, node):
        src = self.rows(node["input"], ("facts", "entities"))
        return _Scalar(Value("bool", len(src.items) > 0), src.complete, src.parents)

    def _fact_keys(self, facts: tuple[Fact, ...]) -> dict[tuple[str, str], Fact]:
        """One fact per (entity, attribute). Two distinct values for one key are a conflict."""
        keyed: dict[tuple[str, str], Fact] = {}
        for fact in facts:
            key = (fact.entity, fact.attribute)
            if key in keyed and (canon_value(keyed[key].value) != canon_value(fact.value)
                                 or fact.contested or keyed[key].contested):
                raise _Halt("conflict", facts=tuple(f.fact_id for f in facts
                                                    if (f.entity, f.attribute) == key))
            keyed.setdefault(key, fact)
        return keyed

    def _eval_aggregate(self, node):
        src = self.rows(node["input"], ("facts",))
        keyed = self._fact_keys(src.items)
        values = [f.value for f in keyed.values()]
        if any(v.vtype != "number" for v in values):
            raise _Halt("refused", "not_number")
        if not values:
            if node["fn"] != "sum":
                raise _Halt("refused", "empty_input")
            return _Scalar(Value.number(0), src.complete, src.parents)
        unit = values[0].unit
        nums = [_to_unit(v, unit) for v in values]
        if node["fn"] == "sum":
            total = sum(nums, Fraction(0))
        elif node["fn"] == "avg":
            total = sum(nums, Fraction(0)) / len(nums)
        elif node["fn"] == "min":
            total = min(nums)
        else:
            total = max(nums)
        return _Scalar(Value("number", total, unit), src.complete, src.parents)

    def _eval_arith(self, node):
        left = self.scalar(node["left"])
        right = self.scalar(node["right"])
        y = _to_unit(right.value, left.value.unit)
        x = left.value.value
        total = x + y if node["fn"] == "add" else x - y
        return _Scalar(Value("number", total, left.value.unit),
                       left.complete and right.complete, _uniq(left.parents + right.parents))

    def _eval_convert(self, node):
        src = self.scalar(node["input"])
        target = node["unit"]
        if src.value.unit == target:
            converted = src.value.value
        else:
            converted = _to_unit(src.value, target)
        return _Scalar(Value("number", converted, target), src.complete, src.parents)

    def _eval_date_diff(self, node):
        start = self.scalar(node["start"])
        end = self.scalar(node["end"])
        whole = _whole(node["unit"], start.value, end.value)
        return _Scalar(Value.number(whole, node["unit"]), start.complete and end.complete,
                       _uniq(start.parents + end.parents))

    def _eval_age(self, node):
        birth = self.scalar(node["birth"])
        if "as_of" in node:
            as_of = self.scalar(node["as_of"])
        else:
            as_of = self._eval_today({})
        whole = _whole("year", birth.value, as_of.value)
        return _Scalar(Value.number(whole, "year"), birth.complete and as_of.complete,
                       _uniq(birth.parents + as_of.parents))

    def _eval_compare(self, node):
        left = self.scalar(node["left"])
        right = self.scalar(node["right"])
        verdict = _compare_values(node["cmp"], left.value, right.value)
        return _Scalar(Value("bool", verdict), left.complete and right.complete,
                       _uniq(left.parents + right.parents))

    def _eval_logic(self, node):
        parts = [self.scalar(arg) for arg in node["args"]]
        bools = [p.value.value for p in parts]
        if node["fn"] == "and":
            verdict = all(bools)
        elif node["fn"] == "or":
            verdict = any(bools)
        else:
            verdict = not bools[0]
        complete = all(p.complete for p in parts)
        parents = _uniq([x for p in parts for x in p.parents])
        return _Scalar(Value("bool", verdict), complete, parents)


def _summary(result: Any) -> Any:
    if isinstance(result, _Rows):
        return {"kind": result.kind, "count": len(result.items), "complete": result.complete}
    return {"value": result.value.to_json(), "complete": result.complete}


def _value_json(result: Any) -> Any:
    if isinstance(result, _Rows):
        if result.kind == "facts":
            return {"kind": "facts", "ids": [f.fact_id for f in result.items]}
        return {"kind": "entities", "entities": [e.entity for e in result.items]}
    return {"kind": "scalar", **result.value.to_json()}


def run(program: object, facts: FactSet, *, today: str | None = None) -> Outcome:
    """Check, then evaluate one program. Never raises for a well-formed program."""
    check(program)
    injected = None
    if today is not None:
        injected = _iso_day(today)
    runner = _Run(facts, injected)
    try:
        for entry in program.get("let", []):
            runner.lets[entry["name"]] = runner.eval(entry["expr"])
        result = runner.eval(program["return"])
    except _Halt as halt:
        return Outcome(status=halt.status, steps=tuple(runner.steps), reason=halt.reason,
                       missing=halt.missing, candidates=halt.candidates, facts=halt.facts)
    except FactError as exc:
        return Outcome(status="refused", steps=tuple(runner.steps), reason=exc.reason)
    return Outcome(status="done", value=_value_json(result), complete=result.complete,
                   steps=tuple(runner.steps), parents=result.parents)


def _iso_day(text: str) -> datetime.date:
    start, _, precision = parse_date(text)
    if precision != "day":
        raise ProgramError("invalid_today", "today must be a full YYYY-MM-DD date")
    return start


def run_many(programs: object, facts: FactSet, *, today: str | None = None) -> tuple[Outcome, ...]:
    """Run several programs for one compound question. Each is independent."""
    if not isinstance(programs, list) or not 1 <= len(programs) <= MAX_PROGRAMS:
        raise ProgramError("invalid_programs", f"programs has 1 to {MAX_PROGRAMS} entries")
    return tuple(run(p, facts, today=today) for p in programs)


OPERATION = "R2_program"
PRODUCER = "organ.internal.program"
PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "programs": {"type": "array", "items": {"type": "object"},
                     "description": f"1 to {MAX_PROGRAMS} programs; each is checked before "
                                    "it runs."},
    },
    "required": ["programs"],
    "additionalProperties": False,
}


def _organ_result(outcomes: tuple[Outcome, ...]) -> OrganResult:
    payload = [o.to_json() for o in outcomes]
    if all(o.status == "done" for o in outcomes):
        evidence = []
        for index, outcome in enumerate(outcomes):
            kind = _evidence_kind(outcome.value)
            source = {"operation": OPERATION, "index": index, "complete": outcome.complete,
                      "parents": list(outcome.parents), "steps": list(outcome.steps)}
            evidence.append((kind, outcome.value, source))
        return OrganResult(status="done", value=payload, evidence=tuple(evidence))
    first = next(o for o in outcomes if o.status != "done")
    mapped = {"refused": "failed", "conflict": "blocked", "missing": "missing",
              "ambiguous": "ambiguous"}[first.status]
    reason = first.reason or first.status
    return OrganResult(status=mapped, reason=reason, value=payload)


def _evidence_kind(value: dict[str, Any]) -> str:
    if value["kind"] == "scalar":
        return "number" if value["vtype"] == "number" else "record"
    return "collection"


def program_operations(store: EvidenceStore, *, today: str | None) -> tuple[Operation, ...]:
    """The interpreter as an executor operation. Reads the store at each call (a snapshot)."""
    if today is not None:
        _iso_day(today)

    def _invoke(args: dict[str, Any]) -> OrganResult:
        if not isinstance(args, dict):
            return OrganResult(status="failed", reason="wrong_type")
        try:
            validate(args, PARAMETERS)
        except SchemaError as exc:
            return OrganResult(status="failed", reason=exc.reason)
        try:
            outcomes = run_many(args["programs"], FactSet(store), today=today)
        except GraphError as exc:
            return OrganResult(status="failed", reason=exc.reason)
        return _organ_result(outcomes)

    return (Operation(name=OPERATION, parameters=PARAMETERS, access="read", invoke=_invoke,
                      producer=PRODUCER),)
