"""Checked answer segments: the composer may emit these and nothing else.

A segment names where its text comes from. `render` recomputes every piece from
the evidence store and raises on anything it cannot prove. There is no free-text
segment. Traceable to evidence does not mean true.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.spatial import SPATIAL, holds
from organ.graph.store import EvidenceStore

#: Claim-free openings and punctuation. Nothing here asserts a relation.
CONNECTIVES = {"also": "Also,", "summary": "In short:", "period": ".",
               "comma": ",", "colon": ":"}
AGGREGATES = ("sum", "count", "difference", "max", "min")
RELATIONS = ("gt", "lt", "eq", "label") + SPATIAL
_SLOT = re.compile(r"\{([a-z_]+)\}")


class SegmentError(GraphError):
    """A segment the checker cannot prove."""


@dataclass(frozen=True)
class Span:
    evidence_id: str
    start: int
    end: int


@dataclass(frozen=True)
class Field:
    evidence_id: str
    path: tuple[str, ...]


@dataclass(frozen=True)
class Aggregate:
    op: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class Connective:
    name: str


@dataclass(frozen=True)
class Frame:
    frame_id: str
    slots: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class FrameSpec:
    """A reviewed sentence frame and the relation it asserts between `a` and `b`."""

    text: str
    relation: str

    def __post_init__(self) -> None:
        if self.relation not in RELATIONS:
            raise SegmentError("unknown_relation", self.relation)
        if self.relation != "label" and sorted(_SLOT.findall(self.text)) != ["a", "b"]:
            raise SegmentError("bad_frame", "comparison frames need slots {a} and {b}")


def _item(store: EvidenceStore, evidence_id: str) -> dict[str, Any]:
    item = store.get(evidence_id)
    if item["status"] == "contested":
        raise SegmentError("contested_evidence", evidence_id)
    return item


def _number(value: Any) -> tuple[float, str]:
    unit = ""
    if isinstance(value, dict):
        unit, value = str(value.get("unit", "")), value.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SegmentError("not_a_number", repr(value))
    return value, unit


def _format(value: Any) -> str:
    if isinstance(value, dict) and set(value) <= {"value", "unit"}:
        number, unit = _number(value)
        return f"{_format(number)} {unit}".strip()
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise SegmentError("not_scalar", type(value).__name__)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _value(segment: Any, store: EvidenceStore) -> Any:
    """The proven value behind a data segment."""
    if isinstance(segment, Span):
        text = _item(store, segment.evidence_id)["value"]
        if not isinstance(text, str) or not 0 <= segment.start < segment.end <= len(text):
            raise SegmentError("bad_span", segment.evidence_id)
        return text[segment.start:segment.end]
    if isinstance(segment, Field):
        node = _item(store, segment.evidence_id)["value"]
        for key in segment.path:
            if isinstance(node, dict) and key in node:
                node = node[key]
            elif isinstance(node, list) and key.isdigit() and int(key) < len(node):
                node = node[int(key)]
            else:
                raise SegmentError("missing_path", ".".join(segment.path))
        return node
    if isinstance(segment, Aggregate):
        return _aggregate(segment, store)
    raise SegmentError("unknown_segment", type(segment).__name__)


def _aggregate(segment: Aggregate, store: EvidenceStore) -> Any:
    if segment.op not in AGGREGATES:
        raise SegmentError("unknown_aggregate", segment.op)
    if not segment.evidence_ids:
        raise SegmentError("empty_aggregate", segment.op)
    if len(set(segment.evidence_ids)) != len(segment.evidence_ids):
        raise SegmentError("duplicate_operand", segment.op)
    items = [_item(store, i) for i in segment.evidence_ids]
    if segment.op == "count":
        return len(items)
    pairs = [_number(i["value"]) for i in items]
    units = {unit for _, unit in pairs}
    if len(units) != 1:
        raise SegmentError("mixed_units", ", ".join(sorted(units)))
    numbers = [n for n, _ in pairs]
    if segment.op == "difference":
        if len(numbers) != 2:
            raise SegmentError("bad_arity", "difference takes two operands")
        result = numbers[0] - numbers[1]
    else:
        result = {"sum": sum, "max": max, "min": min}[segment.op](numbers)
    unit = units.pop()
    return {"value": result, "unit": unit} if unit else result


def _frame(segment: Frame, store: EvidenceStore, frames: dict[str, FrameSpec]) -> str:
    spec = frames.get(segment.frame_id)
    if spec is None:
        raise SegmentError("unknown_frame", segment.frame_id)
    slots = dict(segment.slots)
    if sorted(slots) != sorted(_SLOT.findall(spec.text)):
        raise SegmentError("slot_mismatch", segment.frame_id)
    values = {name: _value(seg, store) for name, seg in slots.items()}
    if spec.relation in SPATIAL:
        _check_spatial(segment.frame_id, spec.relation, slots, store)
    elif spec.relation != "label":
        (a, unit_a), (b, unit_b) = _number(values["a"]), _number(values["b"])
        true = {"gt": a > b, "lt": a < b, "eq": a == b}[spec.relation]
        if unit_a != unit_b or not true:
            raise SegmentError("relation_not_proven", segment.frame_id)
    return _SLOT.sub(lambda m: _format(values[m.group(1)]), spec.text)


def _check_spatial(frame_id: str, relation: str, slots: dict[str, Any],
                   store: EvidenceStore) -> None:
    """Both slots must name located evidence whose boxes satisfy the relation."""
    boxes = []
    for name in ("a", "b"):
        segment = slots[name]
        if not isinstance(segment, Field):
            raise SegmentError("unlocated_operand", frame_id)
        source = _item(store, segment.evidence_id)["source"] or {}
        if "box" not in source:
            raise SegmentError("unlocated_operand", frame_id)
        boxes.append((source.get("uri"), source.get("page"), source["box"]))
    (uri_a, page_a, a), (uri_b, page_b, b) = boxes
    if (uri_a, page_a) != (uri_b, page_b) or not holds(relation, a, b):
        raise SegmentError("relation_not_proven", frame_id)


def render(segments: list[Any], store: EvidenceStore,
           frames: dict[str, FrameSpec] | None = None) -> str:
    """Render segments to text, or raise. Never drops or repairs a segment."""
    parts: list[str] = []
    for segment in segments:
        if isinstance(segment, Connective):
            if segment.name not in CONNECTIVES:
                raise SegmentError("unknown_connective", segment.name)
            text = CONNECTIVES[segment.name]
        elif isinstance(segment, Frame):
            text = _frame(segment, store, frames or {})
        else:
            text = _format(_value(segment, store))
        glue = "" if not parts or text in (".", ",", ":") else " "
        parts.append(glue + text)
    return "".join(parts)
