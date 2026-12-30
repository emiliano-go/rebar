"""Reasoner: typed derivation steps over the evidence store, run after observations.

The reasoner writes no free text and invents no facts. Each goal names the rule it needs
(`rule` and `params`), so the question's meaning is never guessed. Candidate steps are built by
code from the store alone; an injected chooser picks which candidate to try next; every applied
step is verified and, if it proves something, appended to the store as a `derived` item whose
parents are exactly the evidence it read. A step that cannot be proven is refused with a reason.
A goal whose input is absent is reported with exactly what would be needed. A key with
conflicting or contested evidence is reported and blocks every rule that reads it; nothing is
resolved silently.

A fact is an evidence item whose value is an object with `entity` (text), `attribute` (text),
`value`, `vtype` ("number", "date", "text" or "bool") and an optional `unit` ("" when none).
Any other evidence item is not a fact and no rule reads it. Dates are ISO strings with vtype
"date". `today` is injected by the caller; nothing here reads the clock.

Units convert only inside the closed table `_UNITS` (length, mass, time), with exact rationals.

Dates carry a precision: "day" (YYYY-MM-DD), "month" (YYYY-MM) or "year" (YYYY), given by the
value's `precision` key (inferred from the format when absent). A month or year is never turned
into a day. Comparisons need equal precision; a difference is answered at the coarser of its
two precisions (days, whole months or whole years). The reserved reference `TODAY_REF` ("$today")
in a date_diff means the injected `today`; it is never an attribute name.

A rule's answer is stored under its own answer attribute (see `_answer_attribute`), so a stored
fact can never answer a goal that asks for a derived quantity (a count, an age or an elapsed time).
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from organ.graph.errors import GraphError, SchemaError, StoreError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate
from organ.graph.store import EvidenceStore
from organ.internal import compute

PRODUCER = "organ.internal.reasoner"
OPERATION = "R1_reason"
CLOCK_PRODUCER = "reasoner.clock"
CLOCK_ENTITY = "reasoner.clock"
DEFAULT_MAX_STEPS = 64
VTYPES = ("number", "date", "text", "bool")
COMPOSITE = "composite"
LEAF_RULES = ("direct", "compare", "count", "age", "date_diff", "arithmetic", "join",
              "transitive")
COMPARE_OPS = ("gt", "lt", "eq")
TODAY_REF = "$today"
COUNT_ANY = "*"
PRECISIONS = ("day", "month", "year")
_PRECISION_ORDER = {"day": 0, "month": 1, "year": 2}
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_YEAR_RE = re.compile(r"^\d{4}$")

_UNIT = re.compile(r"^[A-Za-z]{1,16}$")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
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
_FACT_KEYS = frozenset({"entity", "attribute", "value", "vtype"})
_WANT_KEYS = frozenset({"goal_id", "entity", "attribute", "unit", "rule", "params",
                        "evidence_id", "parts"})
# rule -> (required param keys, optional param keys)
_PARAM_SPEC: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "direct": ((), ()),
    "compare": (("a", "b", "op"), ()),
    "count": ((), ("value", "complete", "basis")),
    "age": ((), ("birth",)),
    "date_diff": (("start", "end"), ()),
    "arithmetic": (("expression", "operands"), ()),
    "join": (("link",), ()),
    "transitive": (("relation", "complete", "basis"), ()),
}


class ReasonerError(GraphError):
    """A reasoner request refused before or during a derivation."""


class _Refused(Exception):
    """Internal: one step cannot be proven. `reason` is a closed snake_case code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Blocked(Exception):
    """Internal: a rule read a key that has conflicting or contested evidence."""

    def __init__(self, key: tuple[str, str]) -> None:
        super().__init__(str(key))
        self.key = key


# -- goals ---------------------------------------------------------------------

@dataclass(frozen=True)
class Want:
    """One goal. A leaf names an (entity, attribute) it needs and the rule that may derive it.

    A composite (rule "composite") is a compound question: `parts` are its leaves, and
    `evidence_id` is the text item that states the question. Its parts stay inactive until a
    `split` step records the decomposition as a derived item.
    """

    goal_id: str
    entity: str = ""
    attribute: str = ""
    unit: str | None = None
    rule: str = "direct"
    params: dict[str, Any] = field(default_factory=dict)
    evidence_id: str | None = None
    parts: tuple[Want, ...] = ()

    def __post_init__(self) -> None:
        _text(self.goal_id, "goal_id")
        if not isinstance(self.params, Mapping):
            raise ReasonerError("wrong_type", "params must be an object")
        if self.rule == COMPOSITE:
            if not self.parts or self.evidence_id is None:
                raise ReasonerError("invalid_goal", "composite needs parts and evidence_id")
            if self.entity or self.attribute or self.unit is not None or self.params:
                raise ReasonerError("invalid_goal", "composite carries no entity or params")
            _text(self.evidence_id, "evidence_id")
            if any(part.rule == COMPOSITE for part in self.parts):
                raise ReasonerError("nested_composite", "composites cannot be nested")
            return
        if self.rule not in LEAF_RULES:
            raise ReasonerError("unknown_rule", f"rule must be one of {LEAF_RULES}")
        _text(self.entity, "entity")
        _text(self.attribute, "attribute")
        if self.parts or self.evidence_id is not None:
            raise ReasonerError("invalid_goal", "only a composite has parts or evidence_id")
        if self.unit is not None and self.unit != "" and not _UNIT.match(self.unit):
            raise ReasonerError("invalid_unit", f"unit {self.unit!r} is not letters")
        _check_params(self.rule, dict(self.params))


def want_from_dict(data: object) -> Want:
    """Parse one goal object (the operation's JSON form). Unknown keys are refused."""
    if not isinstance(data, Mapping):
        raise ReasonerError("wrong_type", "a goal must be an object")
    unknown = set(data) - _WANT_KEYS
    if unknown:
        raise ReasonerError("unknown_key", f"goal has unknown keys {sorted(map(str, unknown))}")
    parts = data.get("parts", [])
    if not isinstance(parts, (list, tuple)):
        raise ReasonerError("wrong_type", "parts must be an array")
    return Want(goal_id=data.get("goal_id"), entity=data.get("entity", ""),
                attribute=data.get("attribute", ""), unit=data.get("unit"),
                rule=data.get("rule", "direct"), params=data.get("params", {}),
                evidence_id=data.get("evidence_id"),
                parts=tuple(want_from_dict(p) for p in parts))


def _text(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise ReasonerError("wrong_type", f"{name} must be text")
    if not value.strip():
        raise ReasonerError("empty_value", f"{name} must be non-empty")


def _scalar(value: object) -> bool:
    return (isinstance(value, (str, bool)) or (isinstance(value, (int, float))
                                               and math.isfinite(value)))


def _check_params(rule: str, params: dict[str, Any]) -> None:
    required, optional = _PARAM_SPEC[rule]
    unknown = set(params) - set(required) - set(optional)
    if unknown:
        raise ReasonerError("unknown_param", f"{rule}: unknown params {sorted(map(str, unknown))}")
    missing = set(required) - set(params)
    if missing:
        raise ReasonerError("missing_param", f"{rule}: missing params {sorted(missing)}")
    if rule == "compare":
        for side in ("a", "b"):
            ref = params[side]
            if not isinstance(ref, Mapping) or set(ref) != {"entity", "attribute"}:
                raise ReasonerError("invalid_param", "compare sides need entity and attribute")
            _text(ref["entity"], "a.entity" if side == "a" else "b.entity")
            _text(ref["attribute"], "a.attribute" if side == "a" else "b.attribute")
        if params["op"] not in COMPARE_OPS:
            raise ReasonerError("invalid_param", f"op must be one of {COMPARE_OPS}")
    elif rule == "count":
        if "value" in params and not _scalar(params["value"]):
            raise ReasonerError("invalid_param", "count value must be a scalar")
        if "complete" in params:
            _check_complete(params)
    elif rule == "transitive":
        _text(params["relation"], "relation")
        _check_complete(params)
    elif rule == "arithmetic":
        _text(params["expression"], "expression")
        operands = params["operands"]
        if not isinstance(operands, Mapping) or not operands:
            raise ReasonerError("invalid_param", "operands must be a non-empty object")
        for name, attribute in operands.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ReasonerError("invalid_param", f"operand name {name!r} is not an identifier")
            _text(attribute, f"operand {name}")
    elif rule == "date_diff":
        _text(params["start"], "start")
        _text(params["end"], "end")
    elif rule == "join":
        _text(params["link"], "link")
    elif rule == "age" and "birth" in params:
        _text(params["birth"], "birth")


def _check_complete(params: dict[str, Any]) -> None:
    if not isinstance(params["complete"], bool):
        raise ReasonerError("invalid_param", "complete must be true or false")
    if "basis" not in params and not params["complete"]:
        return
    if "basis" not in params:
        raise ReasonerError("missing_param", "complete goals need a basis evidence id")
    _text(params["basis"], "basis")


# -- facts and the per-round index ---------------------------------------------

@dataclass(frozen=True)
class Fact:
    id: str
    entity: str
    attribute: str
    value: Any
    vtype: str
    unit: str
    rule: str
    precision: str = "day"


def _date(value: object) -> datetime.date | None:
    if not isinstance(value, str) or not _ISO.match(value):
        return None
    try:
        return datetime.date.fromisoformat(value)
    except ValueError:
        return None


def _date_value(value: object, precision: str) -> Any:
    """The ordered key of a date at its precision, or None when the text does not match it.

    day -> datetime.date; month -> (year, month); year -> year number.
    """
    if not isinstance(value, str):
        return None
    if precision == "day":
        return _date(value)
    if precision == "month":
        if not _MONTH_RE.match(value):
            return None
        year, month = int(value[:4]), int(value[5:])
        return (year, month) if 1 <= month <= 12 else None
    if precision == "year":
        return int(value) if _YEAR_RE.match(value) else None
    return None


def _infer_precision(value: object) -> str | None:
    """The precision a date text is written at, by its format alone; None if no format fits."""
    if not isinstance(value, str):
        return None
    for name in ("day", "month", "year"):
        if _date_value(value, name) is not None:
            return name
    return None


def _value_ok(value: object, vtype: str, precision: str = "day") -> bool:
    if vtype == "number":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))
    if vtype == "date":
        return _date_value(value, precision) is not None
    if vtype == "bool":
        return isinstance(value, bool)
    return isinstance(value, str)


def _as_fact(item: Mapping[str, Any]) -> Fact | None:
    value = item["value"]
    if not isinstance(value, dict) or not _FACT_KEYS <= value.keys():
        return None
    where = item["id"]
    entity, attribute, vtype = value["entity"], value["attribute"], value["vtype"]
    unit = value.get("unit", "")
    if not _text_ok(entity) or not _text_ok(attribute):
        raise ReasonerError("malformed_fact", f"{where}: entity and attribute must be text")
    if vtype not in VTYPES or not isinstance(unit, str):
        raise ReasonerError("malformed_fact", f"{where}: unknown vtype or unit")
    if unit and (vtype != "number" or not _UNIT.match(unit)):
        raise ReasonerError("malformed_fact", f"{where}: only numbers carry a unit")
    precision = "day"
    if vtype == "date":
        precision = value.get("precision") or _infer_precision(value["value"])
        if precision not in PRECISIONS:
            raise ReasonerError("malformed_fact", f"{where}: date text matches no precision")
    if not _value_ok(value["value"], vtype, precision):
        raise ReasonerError("malformed_fact", f"{where}: value does not match {vtype} "
                                              f"at {precision} precision")
    return Fact(where, entity, attribute, value["value"], vtype, unit,
                value.get("rule", "direct"), precision)


def _text_ok(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _frac(value: Any) -> Fraction:
    return Fraction(repr(value)) if isinstance(value, float) else Fraction(value)


def _exact(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _json_num(value: Fraction) -> int | float:
    if value.denominator == 1:
        return int(value.numerator)
    try:
        return float(value)
    except OverflowError as exc:
        raise _Refused("result_out_of_range") from exc


def _canon(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _same(a: Any, b: Any) -> bool:
    return _canon(a) == _canon(b)


def _signature(fact: Fact) -> tuple:
    """Two facts agree when they state the same value; units of one dimension compare exactly."""
    if fact.vtype == "number" and fact.unit in _UNITS:
        dimension, factor = _UNITS[fact.unit]
        return ("number", dimension, _exact(_frac(fact.value) * factor))
    return (fact.vtype, fact.unit, _canon(fact.value), fact.precision)


@dataclass(frozen=True)
class _Index:
    by_id: dict[str, Fact]
    groups: dict[tuple[str, str], list[Fact]]
    conflicts: dict[tuple[str, str], list[str]]


def _index(items: Sequence[Mapping[str, Any]]) -> _Index:
    by_id: dict[str, Fact] = {}
    groups: dict[tuple[str, str], list[Fact]] = {}
    contested: dict[tuple[str, str], list[str]] = {}
    position: dict[str, int] = {}
    for n, item in enumerate(items):
        position[item["id"]] = n
        fact = _as_fact(item)
        if fact is None:
            continue
        key = (fact.entity, fact.attribute)
        by_id[fact.id] = fact
        if item["status"] == "contested":
            contested.setdefault(key, []).append(fact.id)
        else:
            groups.setdefault(key, []).append(fact)
    conflicts: dict[tuple[str, str], list[str]] = {}
    for key in dict.fromkeys([*groups, *contested]):
        facts = groups.get(key, [])
        if key in contested or len({_signature(f) for f in facts}) > 1:
            ids = [f.id for f in facts] + contested.get(key, [])
            conflicts[key] = sorted(ids, key=lambda i: position[i])
    return _Index(by_id, groups, conflicts)


def _facts_for(index: _Index, entity: str, attribute: str) -> list[Fact]:
    key = (entity, attribute)
    if key in index.conflicts:
        raise _Blocked(key)
    return index.groups.get(key, [])


def _blocked_attribute(index: _Index, attribute: str) -> None:
    for key in index.conflicts:
        if key[1] == attribute:
            raise _Blocked(key)


def _matching(index: _Index, attribute: str, value: Any) -> list[Fact]:
    return [facts[0] for key, facts in index.groups.items()
            if key[1] == attribute and key not in index.conflicts
            and _same(facts[0].value, value)]


def _by(index: _Index, evidence_id: str) -> Fact:
    fact = index.by_id.get(evidence_id)
    if fact is None:
        raise _Refused("stale_candidate")
    return fact


def _operand(name: str, fact: Fact) -> dict[str, Any]:
    return {"name": name, "kind": "date" if fact.vtype == "date" else "number",
            "value": fact.value, "unit": fact.unit, "source": fact.id}


def _from_compute(result: OrganResult, inputs: tuple[str, ...]) -> _Made:
    if result.status != "done":
        raise _Refused(result.reason)
    value = result.value
    if value["kind"] == "date":
        return _Made(value["value"], "date", "", inputs, {})
    return _Made(value["value"], "number", value["unit"], inputs, {"exact": value["exact"]})


def _exists(store: EvidenceStore, evidence_id: str) -> bool:
    try:
        store.get(evidence_id)
    except StoreError:
        return False
    return True


def _clock_id(store: EvidenceStore, today: datetime.date) -> str:
    value = {"entity": CLOCK_ENTITY, "attribute": "today", "value": today.isoformat(),
             "vtype": "date", "unit": ""}
    for item in store.items():
        if item["produced_by"] == CLOCK_PRODUCER and item["value"] == value:
            return item["id"]
    return store.add("record", value, CLOCK_PRODUCER)


# -- steps ---------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """One step the code could try now. Identity is (goal, rule, inputs)."""

    goal_id: str
    rule: str
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class _Made:
    value: Any
    vtype: str | None
    unit: str | None
    parents: tuple[str, ...]
    extra: dict[str, Any]


@dataclass(frozen=True)
class _Env:
    store: EvidenceStore
    today: datetime.date | None


def _need(entity: str, attribute: str, vtype: str | None, why: str,
          unit: str | None = None) -> dict[str, Any]:
    return {"entity": entity, "attribute": attribute, "vtype": vtype, "unit": unit, "why": why}


def _no_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    return []


def _no_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    raise _Refused("no_step")


def _direct_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    return [_need(goal.entity, goal.attribute, None, "a stated value for this goal", goal.unit)]


def _compare_sides(goal: Want) -> list[dict[str, str]]:
    return [goal.params["a"], goal.params["b"]]


def _compare_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    found = []
    for side in _compare_sides(goal):
        facts = _facts_for(index, side["entity"], side["attribute"])
        if not facts:
            return []
        found.append(facts[0].id)
    return [tuple(found)]


def _compare_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    return [_need(side["entity"], side["attribute"], None, "operand of a comparison")
            for side in _compare_sides(goal)
            if not _facts_for(index, side["entity"], side["attribute"])]


def _compare_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    a, b = _by(index, inputs[0]), _by(index, inputs[1])
    if a.vtype != b.vtype or a.vtype not in ("number", "date"):
        raise _Refused("type_mismatch")
    if a.unit != b.unit:
        raise _Refused("unit_mismatch")
    if a.vtype == "number":
        left, right = _frac(a.value), _frac(b.value)
    else:
        if a.precision != b.precision:
            raise _Refused("precision_mismatch")
        left, right = _date_value(a.value, a.precision), _date_value(b.value, b.precision)
        if left is None or right is None:
            raise _Refused("malformed_date")
    op = goal.params["op"]
    holds = {"gt": left > right, "lt": left < right, "eq": left == right}[op]
    return _Made(holds, "bool", "", (a.id, b.id), {"op": op})


def _count_members(index: _Index, goal: Want) -> list[Fact]:
    """The stored fact items the count is over: the goal's attribute, for its entity (or for
    every entity when the entity is COUNT_ANY), optionally restricted to params.value."""
    attribute = goal.attribute
    if goal.entity == COUNT_ANY:
        _blocked_attribute(index, attribute)
        pool = [f for key, facts in index.groups.items() if key[1] == attribute for f in facts]
    else:
        pool = list(_facts_for(index, goal.entity, attribute))
    if "value" in goal.params:
        pool = [f for f in pool if _same(f.value, goal.params["value"])]
    return pool


def _count_basis(goal: Want) -> str | None:
    """The basis of a complete count or chain; None when no completeness is claimed."""
    return goal.params["basis"] if goal.params.get("complete") is True else None


def _count_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    basis = _count_basis(goal)
    if goal.params.get("complete") is True and not _exists(env.store, basis):
        return []
    members = _count_members(index, goal)
    if not members and basis is None:
        # a derived item needs parents: a zero count is derivable only from a complete listing
        return []
    return [((basis,) if basis else ()) + tuple(f.id for f in members)]


def _count_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    if goal.params.get("complete") is True and not _exists(env.store, _count_basis(goal)):
        return [_need(goal.entity, "listing_complete", "bool",
                      "a count is stated complete only over a listing stated complete; pass "
                      "that statement's id as params.basis")]
    if not _count_members(index, goal) and _count_basis(goal) is None:
        return [_need(goal.entity, goal.attribute, None,
                      "a stored fact for this count; none is stored, and a zero count can "
                      "only be stated against a listing that params.basis states is complete")]
    return []


def _count_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    basis = _count_basis(goal)
    ids = inputs[1:] if basis else inputs
    if basis and inputs[0] != basis:
        raise _Refused("stale_candidate")
    if set(ids) != {f.id for f in _count_members(index, goal)}:
        raise _Refused("stale_candidate")
    scope = "all entities" if goal.entity == COUNT_ANY else f"entity {goal.entity}"
    counted = {"scope": scope, "attribute": goal.attribute,
               "value": goal.params.get("value"), "fact_ids": list(ids),
               "statement": f"exact count of the {len(ids)} stored fact item(s) with "
                            f"attribute {goal.attribute!r} for {scope}"
                            + (f" and value {goal.params['value']!r}" if "value" in goal.params
                               else "")}
    if basis:
        claim = f"complete: the listing {basis} is stated complete"
    else:
        claim = ("not a completeness claim: the store may hold fewer such facts than exist, "
                 "so this is the count of what is stored")
    return _Made(len(ids), "number", "", tuple(inputs),
                 {"counted": counted, "complete": basis is not None, "basis": basis,
                  "claim": claim})


def _birth_attribute(goal: Want) -> str:
    return goal.params.get("birth", "birth_date")


def _age_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    facts = _facts_for(index, goal.entity, _birth_attribute(goal))
    if not facts or facts[0].vtype != "date" or facts[0].precision != "day" or env.today is None:
        return []
    return [(facts[0].id,)]


def _age_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    attribute = _birth_attribute(goal)
    facts = _facts_for(index, goal.entity, attribute)
    out = []
    if not facts:
        out.append(_need(goal.entity, attribute, "date", "exact age needs a birth date with the year"))
    elif facts[0].vtype != "date" or facts[0].precision != "day":
        out.append(_need(goal.entity, attribute, "date",
                         "a birth year or month alone gives only a range of ages; a full birth "
                         "date is needed"))
    if env.today is None:
        out.append(_need(CLOCK_ENTITY, "today", "date",
                         "age needs the current date, which the caller must inject"))
    return out


def _age_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    if env.today is None:
        raise _Refused("today_not_injected")
    if _by(index, inputs[0]).precision != "day":
        raise _Refused("birth_not_full_date")
    born = _date(_by(index, inputs[0]).value)
    today = env.today
    if born is None or born > today:
        raise _Refused("birth_after_today")
    years = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    return _Made(years, "number", "year", (inputs[0], _clock_id(env.store, today)), {})


def _diff_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    ids: list[str] = []
    for name in ("start", "end"):
        ref = goal.params[name]
        if ref == TODAY_REF:
            if env.today is None:
                return []
            continue
        facts = _facts_for(index, goal.entity, ref)
        if not facts or facts[0].vtype != "date":
            return []
        ids.append(facts[0].id)
    return [tuple(ids)]


def _diff_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    out = []
    for name in ("start", "end"):
        ref = goal.params[name]
        if ref == TODAY_REF:
            if env.today is None:
                out.append(_need(CLOCK_ENTITY, "today", "date",
                                 "since or until needs the current date, which the caller must "
                                 "inject"))
            continue
        facts = _facts_for(index, goal.entity, ref)
        if not facts or facts[0].vtype != "date":
            out.append(_need(goal.entity, ref, "date", f"the {name} date of the difference"))
    return out


def _period(value: str, target: str) -> int:
    """Index of the period containing a date value, at the target precision."""
    year = int(value[:4])
    if target == "year":
        return year
    return year * 12 + int(value[5:7]) - 1


def _diff_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    ids = list(inputs)
    sides: dict[str, tuple[str, str, str]] = {}
    for name in ("start", "end"):
        ref = goal.params[name]
        if ref == TODAY_REF:
            if env.today is None:
                raise _Refused("today_not_injected")
            sides[name] = (env.today.isoformat(), "day", _clock_id(env.store, env.today))
        else:
            fact = _by(index, ids.pop(0))
            if fact.entity != goal.entity or fact.attribute != ref or fact.vtype != "date":
                raise _Refused("bad_input")
            sides[name] = (fact.value, fact.precision, fact.id)
    parents = (sides["start"][2], sides["end"][2])
    precision = max((sides["start"][1], sides["end"][1]), key=_PRECISION_ORDER.__getitem__)
    if precision == "day":
        operands = [_operand("start", _side_fact(sides["start"])),
                    _operand("end", _side_fact(sides["end"]))]
        return _from_compute(compute.evaluate("end - start", operands), parents)
    target = precision
    n = _period(sides["end"][0], target) - _period(sides["start"][0], target)
    unit = "month" if target == "month" else "year"
    return _Made(n, "number", unit, parents, {"precision": target})


def _side_fact(side: tuple[str, str, str]) -> Fact:
    value, precision, where = side
    return Fact(where, "", "", value, "date", "", "direct", precision)


def _arith_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    chosen = []
    for name in sorted(goal.params["operands"]):
        facts = _facts_for(index, goal.entity, goal.params["operands"][name])
        if not facts:
            return []
        chosen.append(facts[0].id)
    return [tuple(chosen)]


def _arith_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    return [_need(goal.entity, attribute, None, f"operand {name} of the arithmetic")
            for name, attribute in sorted(goal.params["operands"].items())
            if not _facts_for(index, goal.entity, attribute)]


def _arith_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    names = sorted(goal.params["operands"])
    operands = [_operand(n, _by(index, i)) for n, i in zip(names, inputs)]
    return _from_compute(compute.evaluate(goal.params["expression"], operands), inputs)


def _join_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    link = _facts_for(index, goal.entity, goal.params["link"])
    if not link or link[0].vtype != "text":
        return []
    target = _facts_for(index, link[0].value, goal.attribute)
    if not target:
        return []
    return [(link[0].id, target[0].id)]


def _join_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    link_attribute = goal.params["link"]
    link = _facts_for(index, goal.entity, link_attribute)
    if not link or link[0].vtype != "text":
        return [_need(goal.entity, link_attribute, "text",
                      "the name of the entity that holds this attribute")]
    return [_need(link[0].value, goal.attribute, None, "attribute reached through the link",
                  goal.unit)]


def _join_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    link, target = _by(index, inputs[0]), _by(index, inputs[1])
    if (link.entity != goal.entity or link.attribute != goal.params["link"]
            or target.entity != link.value or target.attribute != goal.attribute):
        raise _Refused("bad_join")
    return _Made(target.value, target.vtype, target.unit, inputs,
                 {"via": goal.params["link"]})


def _walk(index: _Index, goal: Want, relation: str) -> list[Fact] | None:
    """Follow `relation` from the goal's entity. None when a link is not text."""
    edges: list[Fact] = []
    node, seen = goal.entity, {goal.entity}
    while True:
        facts = _facts_for(index, node, relation)
        if not facts:
            return edges
        edge = facts[0]
        if edge.vtype != "text":
            return None
        edges.append(edge)
        if edge.value in seen:
            return edges
        seen.add(edge.value)
        node = edge.value


def _chain_candidates(goal: Want, index: _Index, env: _Env) -> list[tuple[str, ...]]:
    p = goal.params
    if p["complete"] is not True or not _exists(env.store, p["basis"]):
        return []
    edges = _walk(index, goal, p["relation"])
    if not edges:
        return []
    return [(p["basis"], *[e.id for e in edges])]


def _chain_needs(goal: Want, index: _Index, env: _Env) -> list[dict[str, Any]]:
    p = goal.params
    out = []
    if p["complete"] is not True or not _exists(env.store, p["basis"]):
        out.append(_need(goal.entity, "listing_complete", "bool",
                         "a chain is exact only when its links are stated complete; pass that "
                         "statement's id as params.basis"))
    if not _facts_for(index, goal.entity, p["relation"]):
        out.append(_need(goal.entity, p["relation"], "text", "first link of the chain"))
    return out


def _chain_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    relation = goal.params["relation"]
    edges = [_by(index, i) for i in inputs[1:]]
    if not edges:
        raise _Refused("empty_chain")
    node, seen = goal.entity, {goal.entity}
    for edge in edges:
        if edge.entity != node or edge.attribute != relation or edge.vtype != "text":
            raise _Refused("bad_chain")
        if edge.value in seen:
            raise _Refused("cycle")
        seen.add(edge.value)
        node = edge.value
    return _Made(node, "text", "", inputs, {"relation": relation, "steps": len(edges)})


def _unit_candidates(goal: Want, facts: list[Fact]) -> list[tuple[str, ...]]:
    if goal.unit is None or goal.unit not in _UNITS:
        return []
    dimension = _UNITS[goal.unit][0]
    return [(f.id,) for f in facts
            if f.vtype == "number" and f.unit != goal.unit and f.unit in _UNITS
            and _UNITS[f.unit][0] == dimension]


def _unit_apply(goal: Want, inputs: tuple[str, ...], index: _Index, env: _Env) -> _Made:
    source = _by(index, inputs[0])
    if source.unit not in _UNITS or goal.unit not in _UNITS:
        raise _Refused("not_convertible")
    (src_dim, src_factor), (dst_dim, dst_factor) = _UNITS[source.unit], _UNITS[goal.unit]
    if src_dim != dst_dim:
        raise _Refused("not_convertible")
    value = _frac(source.value) * src_factor / dst_factor
    return _Made(_json_num(value), "number", goal.unit, inputs,
                 {"exact": _exact(value), "converted_from": source.unit})


@dataclass(frozen=True)
class _Rule:
    candidates: Callable[[Want, _Index, _Env], list[tuple[str, ...]]]
    needs: Callable[[Want, _Index, _Env], list[dict[str, Any]]]
    apply: Callable[[Want, tuple[str, ...], _Index, _Env], _Made]


_RULES: dict[str, _Rule] = {
    "direct": _Rule(_no_candidates, _direct_needs, _no_apply),
    "compare": _Rule(_compare_candidates, _compare_needs, _compare_apply),
    "count": _Rule(_count_candidates, _count_needs, _count_apply),
    "age": _Rule(_age_candidates, _age_needs, _age_apply),
    "date_diff": _Rule(_diff_candidates, _diff_needs, _diff_apply),
    "arithmetic": _Rule(_arith_candidates, _arith_needs, _arith_apply),
    "join": _Rule(_join_candidates, _join_needs, _join_apply),
    "transitive": _Rule(_chain_candidates, _chain_needs, _chain_apply),
}


@dataclass(frozen=True)
class _Examined:
    fact: Fact | None = None
    candidates: tuple[Candidate, ...] = ()
    needs: tuple[dict[str, Any], ...] = ()
    blocked: tuple[str, str] | None = None


def _answer_attribute(goal: Want, index: _Index, env: _Env) -> str:
    """The attribute under which this goal's answer is stored.

    Direct, join and unit goals answer under their own attribute. A derived quantity answers
    under a name that carries every input it depends on: the injected today for age and
    since/until, and for a count the basis and the exact stored facts counted. A changed input
    therefore gets a new answer; an old derived answer is never reused as if it were current.
    """
    if goal.rule == "count":
        members = _count_members(index, goal)
        fingerprint = "|".join([_count_basis(goal) or "-"] + sorted(f.id for f in members))
        digest = hashlib.sha1(fingerprint.encode()).hexdigest()[:12]
        return f"count of {goal.attribute} [{digest}]"
    if goal.rule == "age":
        when = f" on {env.today.isoformat()}" if env.today is not None else ""
        return f"age from {_birth_attribute(goal)}{when}"
    if goal.rule == "date_diff":
        uses_today = TODAY_REF in (goal.params["start"], goal.params["end"])
        when = f" on {env.today.isoformat()}" if uses_today and env.today is not None else ""
        return f"elapsed from {goal.params['start']} to {goal.params['end']}{when}"
    if goal.rule == "compare":
        a, b = goal.params["a"], goal.params["b"]
        return (f"{goal.params['op']} of {a['entity']}.{a['attribute']} and "
                f"{b['entity']}.{b['attribute']}")
    if goal.rule == "arithmetic":
        names = ", ".join(f"{n}={a}" for n, a in sorted(goal.params["operands"].items()))
        return f"{goal.attribute} = {goal.params['expression']} ({names})"
    if goal.rule == "transitive":
        edges = _walk(index, goal, goal.params["relation"]) or []
        fingerprint = "|".join([_count_basis(goal) or "-"] + [e.id for e in edges])
        digest = hashlib.sha1(fingerprint.encode()).hexdigest()[:12]
        return f"top of {goal.params['relation']} from {goal.entity} [{digest}]"
    return goal.attribute


def _examine(goal: Want, index: _Index, env: _Env) -> _Examined:
    """What the store says about one leaf goal now: satisfied, blocked, candidates or needs."""
    try:
        slot = _answer_attribute(goal, index, env)
        facts = _facts_for(index, goal.entity, slot)
        match = [f for f in facts if goal.unit is None or f.unit == goal.unit]
        if match:
            return _Examined(fact=match[0])
        rule = _RULES[goal.rule]
        found = [Candidate(goal.goal_id, goal.rule, i) for i in rule.candidates(goal, index, env)]
        found += [Candidate(goal.goal_id, "unit", i) for i in _unit_candidates(goal, facts)]
        needs: list[dict[str, Any]] = []
        if not found:
            needs = rule.needs(goal, index, env)
            if goal.unit is not None and facts:
                needs.append(_need(goal.entity, slot, "number",
                                   f"{slot} in unit {goal.unit}", goal.unit))
            if not needs:
                needs = [_need(goal.entity, slot, None,
                               "no rule input is available for this goal")]
        return _Examined(candidates=tuple(found), needs=tuple(needs))
    except _Blocked as exc:
        return _Examined(blocked=exc.key)


def _split_done(store: EvidenceStore) -> set[str]:
    done: set[str] = set()
    for item in store.items():
        value = item["value"]
        if (item["produced_by"] == PRODUCER and isinstance(value, dict)
                and isinstance(value.get("split"), str)):
            done.add(value["split"])
    return done


def _emit(env: _Env, goal: Want, rule: str, made: _Made, slot: str) -> tuple[str, Any]:
    if made.vtype is None:
        value: Any = made.value
    else:
        value = {"entity": goal.entity, "attribute": slot,
                 "value": made.value,
                 "vtype": made.vtype, "unit": made.unit, "rule": rule,
                 "goal_id": goal.goal_id, **made.extra}
    item_id = env.store.add("derived", value, PRODUCER, None,
                            parents=tuple(made.parents), status="derived")
    return item_id, value


def _apply_step(choice: Candidate, goals: dict[str, Want], index: _Index, env: _Env,
                seq: int) -> dict[str, Any]:
    goal = goals[choice.goal_id]
    entry: dict[str, Any] = {"step": seq, "goal_id": goal.goal_id, "rule": choice.rule,
                             "inputs": list(choice.inputs), "status": "refused", "reason": "",
                             "derived_id": None, "parents": [], "value": None}
    try:
        slot = _answer_attribute(goal, index, env)
        if choice.rule == "split":
            made = _Made({"split": goal.goal_id, "parts": [p.goal_id for p in goal.parts]},
                         None, None, choice.inputs, {})
        elif choice.rule == "unit":
            made = _unit_apply(goal, choice.inputs, index, env)
        else:
            made = _RULES[choice.rule].apply(goal, choice.inputs, index, env)
    except _Refused as exc:
        entry["reason"] = exc.reason
        return entry
    except _Blocked:
        entry["reason"] = "conflicting_evidence"
        return entry
    item_id, value = _emit(env, goal, choice.rule, made, slot)
    entry.update(status="applied", derived_id=item_id, parents=list(made.parents), value=value)
    return entry


# -- driver --------------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """What a chooser may see: a copy of every fact, the open goals and the budget."""

    facts: tuple[dict[str, Any], ...]
    open_goals: tuple[str, ...]
    steps_used: int
    max_steps: int


Chooser = Callable[[View, tuple[Candidate, ...]], Candidate | None]


def exhaustive_chooser(view: View, candidates: Sequence[Candidate]) -> Candidate | None:
    """Bounded exhaustive choice for tests: the first untried candidate, in generation order.

    The driver regenerates candidates after every step and never repeats one, so calling this
    until it returns None visits every reachable candidate within the step budget.
    """
    del view
    return candidates[0] if candidates else None


@dataclass(frozen=True)
class Report:
    stopped: str
    steps: int
    goals: dict[str, str]
    satisfied: list[dict[str, Any]]
    missing: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    refused: list[dict[str, Any]]
    pending: list[str]
    chain: list[dict[str, Any]]
    derived: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"stopped": self.stopped, "steps": self.steps, "goals": dict(self.goals),
                "satisfied": copy.deepcopy(self.satisfied), "missing": copy.deepcopy(self.missing),
                "conflicts": copy.deepcopy(self.conflicts),
                "refused": copy.deepcopy(self.refused), "pending": list(self.pending),
                "chain": copy.deepcopy(self.chain), "derived": list(self.derived)}


def _check_budget(max_steps: object) -> None:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ReasonerError("invalid_budget", "max_steps must be a non-negative integer")


def _check_today(today: object) -> None:
    if today is None:
        return
    if not isinstance(today, datetime.date) or isinstance(today, datetime.datetime):
        raise ReasonerError("wrong_type", "today must be a date")


def _check_evidence(store: EvidenceStore, evidence_id: str | None) -> None:
    if evidence_id is None or not _exists(store, evidence_id):
        raise ReasonerError("unknown_evidence", f"evidence {evidence_id!r} is not in the store")


def _flatten(goals: Sequence[Want], store: EvidenceStore
             ) -> tuple[list[Want], list[Want], dict[str, str | None]]:
    leaves: list[Want] = []
    composites: list[Want] = []
    parents: dict[str, str | None] = {}

    def register(goal_id: str, owner: str | None) -> None:
        if goal_id in parents:
            raise ReasonerError("duplicate_goal", f"goal {goal_id!r} is listed twice")
        parents[goal_id] = owner

    for goal in goals:
        if not isinstance(goal, Want):
            raise ReasonerError("wrong_type", "goals must be Want objects")
        if goal.rule == COMPOSITE:
            _check_evidence(store, goal.evidence_id)
            composites.append(goal)
            register(goal.goal_id, None)
            for part in goal.parts:
                register(part.goal_id, goal.goal_id)
                leaves.append(part)
        else:
            register(goal.goal_id, None)
            leaves.append(goal)
    return leaves, composites, parents


def _plan(store: EvidenceStore, env: _Env, leaves: list[Want], composites: list[Want],
          parents: dict[str, str | None], tried: set[Candidate]
          ) -> tuple[_Index, dict[str, _Examined], set[str], list[Candidate]]:
    index = _index(store.items())
    split_done = _split_done(store)
    examined = {g.goal_id: _examine(g, index, env) for g in leaves}
    candidates: list[Candidate] = []
    for comp in composites:
        if comp.goal_id not in split_done:
            candidates.append(Candidate(comp.goal_id, "split", (comp.evidence_id or "",)))
    for goal in leaves:
        owner = parents[goal.goal_id]
        if owner is None or owner in split_done:
            candidates.extend(examined[goal.goal_id].candidates)
    return index, examined, split_done, [c for c in candidates if c not in tried]


def _view(index: _Index, leaves: list[Want], examined: dict[str, _Examined], steps: int,
          max_steps: int) -> View:
    facts = tuple({"id": f.id, "entity": f.entity, "attribute": f.attribute,
                   "value": copy.deepcopy(f.value), "vtype": f.vtype, "unit": f.unit}
                  for f in index.by_id.values())
    open_goals = tuple(g.goal_id for g in leaves if examined[g.goal_id].fact is None)
    return View(facts=facts, open_goals=open_goals, steps_used=steps, max_steps=max_steps)


def reason(store: EvidenceStore, goals: Sequence[Want], *, today: datetime.date | None = None,
           chooser: Chooser | None = None, max_steps: int = DEFAULT_MAX_STEPS) -> Report:
    """Derive what the goals need from the store. Derived items are appended to `store`.

    The chooser picks one candidate per round, or returns None to stop. A candidate is never
    tried twice. `max_steps` bounds every applied step, refused ones included.
    """
    _check_budget(max_steps)
    _check_today(today)
    leaves, composites, parents = _flatten(goals, store)
    goal_map = {g.goal_id: g for g in (*leaves, *composites)}
    env = _Env(store, today)
    pick = exhaustive_chooser if chooser is None else chooser
    tried: set[Candidate] = set()
    chain: list[dict[str, Any]] = []
    steps = 0
    while True:
        index, examined, split_done, candidates = _plan(store, env, leaves, composites,
                                                        parents, tried)
        if not candidates:
            stopped = "exhausted"
            break
        if steps >= max_steps:
            stopped = "budget_exhausted"
            break
        choice = pick(_view(index, leaves, examined, steps, max_steps), tuple(candidates))
        if choice is None:
            stopped = "chooser_stopped"
            break
        if not isinstance(choice, Candidate) or choice not in candidates:
            raise ReasonerError("chooser_invalid",
                                "the chooser must return one untried candidate or None")
        tried.add(choice)
        steps += 1
        chain.append(_apply_step(choice, goal_map, index, env, len(chain) + 1))
    return _report(stopped, steps, leaves, composites, parents, index, examined, split_done,
                   tried, chain)


def _leaf_status(ex: _Examined, active: bool, has_untried: bool, was_refused: bool) -> str:
    if ex.fact is not None:
        return "satisfied"
    if ex.blocked is not None:
        return "conflicted"
    if not active or has_untried:
        return "pending"
    return "refused" if was_refused else "missing"


def _composite_status(comp: Want, split_done: set[str], statuses: dict[str, str]) -> str:
    part_statuses = [statuses[p.goal_id] for p in comp.parts]
    if comp.goal_id not in split_done:
        return "pending"
    if all(s == "satisfied" for s in part_statuses):
        return "satisfied"
    if "conflicted" in part_statuses:
        return "conflicted"
    if "pending" in part_statuses:
        return "pending"
    return "refused" if "refused" in part_statuses else "missing"


def _report(stopped: str, steps: int, leaves: list[Want], composites: list[Want],
            parents: dict[str, str | None], index: _Index, examined: dict[str, _Examined],
            split_done: set[str], tried: set[Candidate], chain: list[dict[str, Any]]) -> Report:
    refused_goals = {e["goal_id"] for e in chain if e["status"] == "refused"}
    statuses: dict[str, str] = {}
    satisfied: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    pending: list[str] = []
    blocked_by: dict[str, tuple[str, str]] = {}
    for goal in leaves:
        ex = examined[goal.goal_id]
        owner = parents[goal.goal_id]
        active = owner is None or owner in split_done
        untried = [c for c in ex.candidates if c not in tried]
        status = _leaf_status(ex, active, bool(untried), goal.goal_id in refused_goals)
        statuses[goal.goal_id] = status
        if ex.blocked is not None:
            blocked_by[goal.goal_id] = ex.blocked
        if status == "satisfied" and ex.fact is not None:
            satisfied.append({"goal_id": goal.goal_id, "evidence_ids": [ex.fact.id],
                              "rule": ex.fact.rule})
        elif status == "missing":
            missing.append({"goal_id": goal.goal_id, "needs": list(ex.needs)})
        elif status == "pending":
            pending.append(goal.goal_id)
    for comp in composites:
        status = _composite_status(comp, split_done, statuses)
        statuses[comp.goal_id] = status
        part_ids = [p.goal_id for p in comp.parts]
        if status == "satisfied":
            satisfied.append({"goal_id": comp.goal_id, "parts": part_ids})
        elif status == "missing":
            missing.append({"goal_id": comp.goal_id,
                            "parts": [p for p in part_ids if statuses[p] == "missing"]})
        elif status == "pending":
            pending.append(comp.goal_id)
    refused = [{"goal_id": e["goal_id"], "step": e["step"], "rule": e["rule"],
                "reason": e["reason"]} for e in chain if e["status"] == "refused"]
    return Report(stopped=stopped, steps=steps, goals=statuses, satisfied=satisfied,
                  missing=missing, conflicts=_conflict_rows(index, blocked_by),
                  refused=refused, pending=pending, chain=chain,
                  derived=[e["derived_id"] for e in chain if e["derived_id"]])


def _conflict_rows(index: _Index, blocked_by: dict[str, tuple[str, str]]
                   ) -> list[dict[str, Any]]:
    rows = []
    for key, ids in index.conflicts.items():
        rows.append({
            "entity": key[0], "attribute": key[1], "evidence_ids": list(ids),
            "values": [{"evidence_id": i, "value": index.by_id[i].value,
                        "unit": index.by_id[i].unit} for i in ids if i in index.by_id],
            "goal_ids": sorted(g for g, k in blocked_by.items() if k == key),
        })
    return rows


# -- executor operation --------------------------------------------------------

_GOAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goal_id": {"type": "string"},
        "entity": {"type": "string"},
        "attribute": {"type": "string"},
        "unit": {"type": "string", "description": "Exact unit; '' means dimensionless."},
        "rule": {"type": "string", "enum": [*LEAF_RULES, COMPOSITE]},
        "params": {"type": "object", "description": "Parameters of the rule."},
        "evidence_id": {"type": "string", "description": "Composite only: the question text."},
        "parts": {"type": "array", "items": {"type": "object"},
                  "description": "Composite only: its leaf goals."},
    },
    "required": ["goal_id"],
    "additionalProperties": False,
}

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goals": {"type": "array", "items": _GOAL_SCHEMA},
        "today": {"type": "string",
                  "description": "ISO date injected as the current date. Omit to keep age "
                                 "and other today-based goals missing."},
    },
    "required": ["goals"],
    "additionalProperties": False,
}


def _parse_today(value: object) -> datetime.date | None:
    if value is None:
        return None
    parsed = _date(value)
    if parsed is None:
        raise ReasonerError("invalid_today", "today must be an ISO date YYYY-MM-DD")
    return parsed


def _result(report: Report) -> OrganResult:
    value = report.to_dict()
    statuses = set(report.goals.values())
    if "conflicted" in statuses:
        return OrganResult(status="ambiguous", value=value, reason="conflicting_evidence")
    if "refused" in statuses:
        return OrganResult(status="failed", value=value, reason="step_refused")
    if "pending" in statuses:
        return OrganResult(status="blocked", value=value, reason=report.stopped)
    if "missing" in statuses:
        return OrganResult(status="missing", value=value, reason="missing_input")
    return OrganResult(status="done", value=value)


def reasoner_operations(store: EvidenceStore, *, chooser: Chooser | None = None,
                        max_steps: int = DEFAULT_MAX_STEPS) -> tuple[Operation, ...]:
    """The R1 operation for the executor catalogue.

    `store` must be the same EvidenceStore the executor writes to: derived items are appended
    to it directly, because organ results may not carry `derived` evidence.
    """

    def _invoke(args: dict[str, Any]) -> OrganResult:
        try:
            validate(args, PARAMETERS)
        except SchemaError as exc:
            return OrganResult(status="failed", reason=exc.reason)
        try:
            goals = [want_from_dict(g) for g in args["goals"]]
            report = reason(store, goals, today=_parse_today(args.get("today")),
                            chooser=chooser, max_steps=max_steps)
        except GraphError as exc:
            return OrganResult(status="failed", reason=exc.reason)
        return _result(report)

    return (Operation(name=OPERATION, parameters=PARAMETERS, access="read", invoke=_invoke,
                      producer=PRODUCER),)
