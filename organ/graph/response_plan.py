"""O1: legal answer shapes, built by code from the evidence store.

Code lists every shape the evidence allows (direct, support, comparison, derivation,
caveats, missing). An injected arranger may only choose among those and order them. It
cannot add a shape or name an evidence id that was not offered. With no arranger the order
is the fixed default in ORDER.

Shape rules (all skip contested items):
- direct: a text, number or record item whose value is a scalar or {value, unit}.
- support: an item that shares a source uri with another non-contested item.
- comparison: two numeric items with the same unit (gt/lt/eq), or two items with boxes on
  the same uri and page (each SPATIAL relation that holds).
- derivation: a derived item whose parents are all non-contested, or an aggregate over
  non-contested numbers of one unit (sum, max, min, count).
- caveats: a text item produced by CAVEAT_PRODUCER.
- missing: a goal whose description item is non-contested.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Any, Callable, Sequence

from organ.graph.errors import GraphError
from organ.graph.spatial import SPATIAL, holds
from organ.graph.store import EvidenceStore

SHAPES = ("direct", "support", "comparison", "derivation", "caveats", "missing")
ORDER = {name: i for i, name in enumerate(SHAPES)}
CAVEAT_PRODUCER = "caveat"
DIRECT_KINDS = ("text", "number", "record")
AGGREGATES = ("sum", "max", "min", "count")


class PlanError(GraphError):
    """The arranger returned something outside the offered shapes."""


@dataclass(frozen=True)
class Goal:
    """An unresolved goal. `evidence_id` is a text item that describes it."""

    goal_id: str
    evidence_id: str


@dataclass(frozen=True)
class Shape:
    shape_id: str
    kind: str
    evidence_ids: tuple[str, ...]
    relation: str | None = None
    aggregate: str | None = None
    goal_id: str | None = None


Arranger = Callable[[tuple[Shape, ...]], Sequence[str]]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _renderable(value: Any) -> bool:
    """True when segments._format accepts the value as one scalar."""
    if isinstance(value, dict):
        return set(value) <= {"value", "unit"} and _is_number(value.get("value"))
    return isinstance(value, str) or _is_number(value)


def _numeric(value: Any) -> tuple[float, str] | None:
    if isinstance(value, dict) and set(value) <= {"value", "unit"}:
        if not _is_number(value.get("value")):
            return None
        return value["value"], str(value.get("unit", ""))
    if _is_number(value):
        return value, ""
    return None


def _shape(kind: str, ids: tuple[str, ...], **extra: Any) -> Shape:
    parts = [kind, "+".join(ids)]
    for name in ("relation", "aggregate", "goal_id"):
        if extra.get(name):
            parts.append(extra[name])
    return Shape(":".join(parts), kind, ids, **extra)


def legal_shapes(store: EvidenceStore, goals: Sequence[Goal] = ()) -> tuple[Shape, ...]:
    """Every shape the evidence allows, in store order. Built by code only."""
    items = [i for i in store.items() if i["status"] != "contested"]
    live = {i["id"] for i in items}
    shapes: list[Shape] = []

    for item in items:
        eid, kind, value = item["id"], item["kind"], item["value"]
        if kind in DIRECT_KINDS and _renderable(value):
            shapes.append(_shape("direct", (eid,)))
        if kind == "derived" and _renderable(value) and set(item["parents"]) <= live:
            shapes.append(_shape("derivation", (eid,)))
        if kind == "text" and item["produced_by"] == CAVEAT_PRODUCER and isinstance(value, str):
            shapes.append(_shape("caveats", (eid,)))
        source = item["source"] or {}
        if kind in DIRECT_KINDS and source.get("uri") is not None and any(
                other["id"] != eid and (other["source"] or {}).get("uri") == source.get("uri")
                for other in items):
            shapes.append(_shape("support", (eid,)))

    shapes.extend(_numeric_shapes(items))
    shapes.extend(_spatial_shapes(items))
    for goal in goals:
        described = store.get(goal.evidence_id)
        if described["status"] != "contested":
            shapes.append(_shape("missing", (goal.evidence_id,), goal_id=goal.goal_id))

    seen: set[str] = set()
    for shape in shapes:
        if shape.shape_id in seen:
            raise PlanError("duplicate_shape", shape.shape_id)
        seen.add(shape.shape_id)
    return tuple(shapes)


def _numeric_shapes(items: list[dict[str, Any]]) -> list[Shape]:
    by_unit: dict[str, list[tuple[str, float]]] = {}
    for item in items:
        pair = _numeric(item["value"]) if item["kind"] == "number" else None
        if pair is not None:
            by_unit.setdefault(pair[1], []).append((item["id"], pair[0]))
    out: list[Shape] = []
    for unit, group in by_unit.items():
        if len(group) >= 2:
            ids = tuple(eid for eid, _ in group)
            for op in AGGREGATES:
                out.append(_shape("derivation", ids, aggregate=op))
        for (xa, va), (xb, vb) in combinations(group, 2):
            rel = "gt" if va > vb else "lt" if va < vb else "eq"
            out.append(_shape("comparison", (xa, xb), relation=rel))
    return out


def _spatial_shapes(items: list[dict[str, Any]]) -> list[Shape]:
    boxed = []
    for item in items:
        source = item["source"] or {}
        if "box" in source and item["kind"] in DIRECT_KINDS:
            boxed.append((item["id"], (source.get("uri"), source.get("page")), source["box"]))
    out: list[Shape] = []
    for (xa, place_a, box_a), (xb, place_b, box_b) in permutations(boxed, 2):
        if place_a != place_b:
            continue
        for rel in SPATIAL:
            try:
                true = holds(rel, box_a, box_b)
            except ValueError as exc:
                raise PlanError("bad_box", f"{xa} or {xb}") from exc
            if true:
                out.append(_shape("comparison", (xa, xb), relation=rel))
    return out


def arrange(candidates: tuple[Shape, ...], arranger: Arranger | None = None) -> tuple[Shape, ...]:
    """Order the offered shapes. The arranger may choose and order; it may not add."""
    if arranger is None:
        return tuple(sorted(candidates, key=lambda s: (ORDER[s.kind], s.shape_id)))
    chosen = arranger(candidates)
    if not isinstance(chosen, (list, tuple)) or not all(isinstance(c, str) for c in chosen):
        raise PlanError("arranger_rejected", "must return a list of shape ids")
    if len(set(chosen)) != len(chosen):
        raise PlanError("arranger_rejected", "duplicate shape id")
    by_id = {s.shape_id: s for s in candidates}
    unknown = [c for c in chosen if c not in by_id]
    if unknown:
        raise PlanError("arranger_rejected", f"shapes not offered: {unknown}")
    return tuple(by_id[c] for c in chosen)
