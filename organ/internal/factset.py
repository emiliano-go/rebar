"""Typed facts and the FactSet view over an EvidenceStore.

One fact format serves every source (saved statements, record rows, table rows, tool results).
A fact is an evidence item of kind "record" whose value is a payload with `"factset": 1`; its
single parent is the raw item it was read from, and `source` names that item. FactSet only reads
the store and never writes to it. It is a snapshot: build a new FactSet after new evidence.

Value types: text, number (exact rational with a unit; "" is dimensionless), bool, date (ISO text
at day, month or year precision) and entity (a reference to another entity id).

Valid time is an optional inclusive window of ISO dates; an absent bound is open. `complete` is a
declaration by the source: it enumerated every fact it covers for that attribute. Nothing else
claims completeness, and a key with no facts is never complete.

Conflicts stay visible. `lookup` returns status "conflict" when a key holds distinct values (or
contested evidence) that the query cannot separate. It never picks one of them.
"""

from __future__ import annotations

import calendar
import datetime
import json
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.store import EvidenceStore

FORMAT = 1
VTYPES = ("text", "number", "bool", "date", "entity")
PRECISIONS = ("day", "month", "year")
_ORDER = {"day": 0, "month": 1, "year": 2}
ATTRIBUTE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
UNIT_RE = re.compile(r"^[A-Za-z]{1,16}$")
_DECIMAL_RE = re.compile(r"^-?\d+(\.\d+)?$")
_RATIO_RE = re.compile(r"^-?\d+/[1-9]\d*$")
_DAY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_YEAR_RE = re.compile(r"^(\d{4})$")
_SEPARATORS_RE = re.compile(r"[\s\-]+")


class FactError(GraphError):
    """A fact, value or date is malformed. `reason` is a snake_case code."""


def normalize_attribute(name: object) -> str:
    """Lowercase, spaces and hyphens to underscores. Refuses anything that is not a name."""
    if not isinstance(name, str):
        raise FactError("wrong_type", "attribute must be text")
    norm = _SEPARATORS_RE.sub("_", name.strip().lower())
    if not ATTRIBUTE_RE.match(norm):
        raise FactError("invalid_attribute", f"attribute {name!r} is not a name")
    return norm


def parse_date(text: object) -> tuple[datetime.date, datetime.date, str]:
    """Return (first day, last day, precision) of an ISO date at day, month or year precision."""
    if not isinstance(text, str):
        raise FactError("wrong_type", "date must be text")
    try:
        match = _DAY_RE.match(text)
        if match:
            day = datetime.date(*map(int, match.groups()))
            return day, day, "day"
        match = _MONTH_RE.match(text)
        if match:
            year, month = map(int, match.groups())
            last = calendar.monthrange(year, month)[1]
            return datetime.date(year, month, 1), datetime.date(year, month, last), "month"
        match = _YEAR_RE.match(text)
        if match:
            year = int(match.group(1))
            return datetime.date(year, 1, 1), datetime.date(year, 12, 31), "year"
    except ValueError as exc:
        raise FactError("invalid_date", f"{text!r} is not a calendar date") from exc
    raise FactError("invalid_date", f"{text!r} is not an ISO date (YYYY, YYYY-MM or YYYY-MM-DD)")


def _number(value: object) -> Fraction:
    """Exact number from int, finite float, decimal text or 'p/q' text."""
    if isinstance(value, bool):
        raise FactError("wrong_type", "number must not be a bool")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FactError("invalid_number", "number must be finite")
        return Fraction(repr(value))
    if isinstance(value, str) and (_DECIMAL_RE.match(value) or _RATIO_RE.match(value)):
        return Fraction(value)
    raise FactError("invalid_number", f"{value!r} is not a number")


@dataclass(frozen=True)
class Value:
    """A typed value. `value` is Fraction (number), str (text, date, entity) or bool."""

    vtype: str
    value: Any
    unit: str = ""
    precision: str = ""

    def __post_init__(self) -> None:
        if self.vtype not in VTYPES:
            raise FactError("unknown_vtype", f"vtype must be one of {VTYPES}")
        if self.vtype != "number" and self.unit != "":
            raise FactError("unit_on_non_number", "only numbers carry a unit")
        if self.unit != "" and not UNIT_RE.match(self.unit):
            raise FactError("invalid_unit", f"unit {self.unit!r} is not letters")
        if self.vtype == "number":
            if not isinstance(self.value, Fraction):
                raise FactError("wrong_type", "number value must be a Fraction")
            if self.precision:
                raise FactError("precision_on_non_date", "only dates carry a precision")
        elif self.vtype == "date":
            _, _, precision = parse_date(self.value)
            if self.precision not in ("", precision):
                raise FactError("precision_mismatch", "precision does not match the date text")
            object.__setattr__(self, "precision", precision)
        elif self.vtype == "bool":
            if not isinstance(self.value, bool):
                raise FactError("wrong_type", "bool value must be a bool")
        else:
            if not isinstance(self.value, str) or (self.vtype == "entity" and not self.value):
                raise FactError("wrong_type", f"{self.vtype} value must be non-empty text")
            if self.precision:
                raise FactError("precision_on_non_date", "only dates carry a precision")

    @staticmethod
    def number(value: object, unit: str = "") -> Value:
        return Value("number", _number(value), unit)

    @staticmethod
    def date(text: str) -> Value:
        return Value("date", text)

    def to_json(self) -> dict[str, Any]:
        """JSON form. Non-integer numbers are kept exact as 'p/q' when a float would round."""
        out: dict[str, Any] = {"vtype": self.vtype}
        if self.vtype == "number":
            if self.value.denominator == 1:
                out["value"] = self.value.numerator
            elif float(self.value) == self.value:
                out["value"] = float(self.value)
            else:
                out["value"] = f"{self.value.numerator}/{self.value.denominator}"
            out["unit"] = self.unit
        else:
            out["value"] = self.value
            if self.vtype == "date":
                out["precision"] = self.precision
        return out

    @staticmethod
    def from_json(data: object) -> Value:
        if not isinstance(data, dict) or not {"vtype", "value"} <= set(data):
            raise FactError("invalid_value", "a value needs vtype and value")
        extra = set(data) - {"vtype", "value", "unit", "precision"}
        if extra:
            raise FactError("invalid_value", f"unknown value keys {sorted(extra)}")
        vtype = data["vtype"]
        if vtype == "number":
            return Value("number", _number(data["value"]), data.get("unit", ""))
        if vtype == "date":
            return Value("date", data["value"], "", data.get("precision", ""))
        return Value(vtype, data["value"], data.get("unit", ""))


def canon_value(value: Value) -> str:
    """Canonical text of a value, equal for equal values."""
    return json.dumps({"v": value.to_json(), "p": value.precision}, sort_keys=True,
                      separators=(",", ":"))


@dataclass(frozen=True)
class Fact:
    """One fact: entity.attribute = value, valid over an optional window, from one source."""

    entity: str
    attribute: str
    value: Value
    source: str
    confidence: float = 1.0
    valid_from: str | None = None
    valid_to: str | None = None
    complete: bool = False
    fact_id: str = ""
    contested: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not self.entity.strip():
            raise FactError("empty_value", "entity must be non-empty text")
        if normalize_attribute(self.attribute) != self.attribute:
            raise FactError("invalid_attribute", "attribute must already be normalized")
        if not isinstance(self.value, Value):
            raise FactError("wrong_type", "value must be a Value")
        if not isinstance(self.source, str) or not self.source:
            raise FactError("empty_value", "source must name an evidence id")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) \
                or not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise FactError("invalid_confidence", "confidence must be within [0, 1]")
        if not isinstance(self.complete, bool) or not isinstance(self.contested, bool):
            raise FactError("wrong_type", "complete and contested must be bool")
        start = _window(self.valid_from, "valid_from", first=True)
        end = _window(self.valid_to, "valid_to", first=False)
        if start is not None and end is not None and start > end:
            raise FactError("invalid_window", "valid_from is after valid_to")

    def covers(self, day: datetime.date) -> bool:
        """True when `day` lies inside the valid window (an absent bound is open)."""
        start = _window(self.valid_from, "valid_from", first=True)
        end = _window(self.valid_to, "valid_to", first=False)
        return (start is None or start <= day) and (end is None or day <= end)

    def payload(self) -> dict[str, Any]:
        return {"factset": FORMAT, "entity": self.entity, "attribute": self.attribute,
                "value": self.value.to_json(), "source": self.source,
                "confidence": self.confidence, "valid_from": self.valid_from,
                "valid_to": self.valid_to, "complete": self.complete}

    @staticmethod
    def from_payload(payload: dict[str, Any], *, fact_id: str, contested: bool) -> Fact:
        keys = {"factset", "entity", "attribute", "value", "source", "confidence", "valid_from",
                "valid_to", "complete"}
        if set(payload) != keys:
            raise FactError("invalid_payload", "fact payload has the wrong keys")
        if payload["factset"] != FORMAT or type(payload["factset"]) is not int:
            raise FactError("unsupported_format", "fact payload format is not supported")
        return Fact(entity=payload["entity"], attribute=payload["attribute"],
                    value=Value.from_json(payload["value"]), source=payload["source"],
                    confidence=payload["confidence"], valid_from=payload["valid_from"],
                    valid_to=payload["valid_to"], complete=payload["complete"],
                    fact_id=fact_id, contested=contested)


def _window(text: str | None, name: str, *, first: bool) -> datetime.date | None:
    if text is None:
        return None
    start, end, _ = parse_date(text)
    return start if first else end


@dataclass(frozen=True)
class Lookup:
    """Result of looking up one key. `value` is set only when status is "found"."""

    status: str
    entity: str
    attribute: str
    facts: tuple[Fact, ...] = ()
    value: Value | None = None

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(f.fact_id for f in self.facts)


class FactSet:
    """Snapshot view of the fact items in an evidence store."""

    def __init__(self, store: EvidenceStore) -> None:
        self._facts: list[Fact] = []
        for item in store.items():
            payload = item["value"]
            if not isinstance(payload, dict) or type(payload.get("factset")) is not int:
                continue
            fact = Fact.from_payload(payload, fact_id=item["id"],
                                     contested=item["status"] == "contested")
            if fact.source not in item["parents"]:
                raise FactError("source_not_parent",
                                f"fact {item['id']} names a source that is not its parent")
            self._facts.append(fact)

    def __len__(self) -> int:
        return len(self._facts)

    def all(self) -> tuple[Fact, ...]:
        return tuple(self._facts)

    def find(self, attribute: str, entity: str | None = None) -> tuple[Fact, ...]:
        """Every fact for `attribute` (and `entity` when given), in store order."""
        attribute = normalize_attribute(attribute)
        return tuple(f for f in self._facts if f.attribute == attribute
                     and (entity is None or f.entity == entity))

    def covered(self, attribute: str, entity: str | None = None) -> bool:
        """True only when facts exist and every one of them comes from a complete source."""
        matches = self.find(attribute, entity)
        return bool(matches) and all(f.complete for f in matches)

    def lookup(self, entity: str, attribute: str, as_of: datetime.date | None = None) -> Lookup:
        """Value of (entity, attribute), optionally at a day. Distinct values conflict."""
        matches = self.find(attribute, entity)
        if as_of is not None:
            matches = tuple(f for f in matches if f.covers(as_of))
        if not matches:
            return Lookup("missing", entity, attribute)
        keys = {canon_value(f.value) for f in matches}
        if len(keys) > 1 or any(f.contested for f in matches):
            return Lookup("conflict", entity, attribute, facts=matches)
        return Lookup("found", entity, attribute, facts=matches, value=matches[0].value)
