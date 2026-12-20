#!/usr/bin/env python3
"""ASC prototype: aspect/shape-preserving consolidation.

The information contract from the super-memory findings (README 3.2):

    leaf event     value, aspect, interval, source, entity
    internal node  span, n_events, entities, change_points, counts_by_value,
                   children - never a generated value string
    folds          fold_interval, fold_count, fold_order, fold_changes
    audit          children ordered by event time; every change point appears
                   in a child; no aspect promotion (fail closed)
    policies       flat: latest value per entity, no aspect/interval/order
                   asc:  leaves plus structural summaries

Nothing here reads the LongMemEval answer, the answer session ids or the
``has_answer`` turn flags: an event log is built from dated text, and the
gold for a synthetic operator query is computed from the full log, not from
the benchmark label.

Deterministic, stdlib only.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field

ASPECTS = ("standing", "ongoing", "completed", "unknown")
TEMPORARY = ("ongoing", "completed")


# ---------------------------------------------------------------------------
# time: integer day numbers, so interval arithmetic is exact
# ---------------------------------------------------------------------------

def day(iso_date):
    """'2023-04-10' -> day number. Raises ValueError on a bad date."""
    return float(_dt.date.fromisoformat(str(iso_date)[:10]).toordinal())


def iso(daynum):
    return _dt.date.fromordinal(int(round(float(daynum)))).isoformat()


# ---------------------------------------------------------------------------
# aspect: a deterministic reading of the assertion's tense
# ---------------------------------------------------------------------------

_ONGOING = re.compile(
    r"\b(?:currently|still|right now|at the moment|these days|so far|"
    r"ongoing|in progress)\b|"
    r"\b(?:am|is|are|was|were)\s+\w+ing\b", re.I)
_COMPLETED = re.compile(
    r"\b(?:was|were|had|used to|finished|completed|ended|stopped|left|"
    r"sold|bought|moved|started|got|went|did|made|took|gave|told|wrote|"
    r"ran|paid|booked|ordered|received|arrived|canceled|cancelled|"
    r"switched|changed|upgraded|downgraded|quit|joined|visited|attended|"
    r"returned|replaced|fixed|broke)\b", re.I)


def infer_aspect(text):
    """standing | ongoing | completed | unknown, from the sentence alone."""
    body = str(text or "")
    if not body.strip():
        return "unknown"
    if _ONGOING.search(body):
        return "ongoing"
    if _COMPLETED.search(body):
        return "completed"
    return "standing"


# ---------------------------------------------------------------------------
# leaf events
# ---------------------------------------------------------------------------

def _norm(text):
    return " ".join(str(text or "").lower().split())


@dataclass(frozen=True)
class Event:
    """One assertion: a value for an entity, at a time, with an aspect."""

    seq: int
    entity: str
    value: str
    aspect: str
    start: float
    source: str = ""

    def __post_init__(self):
        if self.aspect not in ASPECTS:
            raise ValueError("bad aspect %r" % (self.aspect,))

    @property
    def id(self):
        return "e%d" % self.seq


@dataclass
class Interval:
    event: Event
    end: float


def resolve_intervals(events, horizon):
    """Each event's interval end.

    An assertion holds until the same entity is asserted again; an ongoing
    assertion is open to the horizon; a completed one with no successor is a
    point. Standing assertions have no end because they are not intervals of
    change (they are excluded from duration by :func:`fold_interval`).
    """
    grouped = {}
    for e in sorted(events, key=lambda e: (e.start, e.seq)):
        grouped.setdefault(e.entity, []).append(e)
    out = []
    for _entity, rows in grouped.items():
        for i, e in enumerate(rows):
            nxt = rows[i + 1].start if i + 1 < len(rows) else None
            if nxt is None:
                end = horizon if e.aspect == "ongoing" else e.start
            else:
                end = nxt
            out.append(Interval(e, min(end, horizon)))
    return out


# ---------------------------------------------------------------------------
# folds: what a summary node may compute
# ---------------------------------------------------------------------------

def fold_interval(events, horizon):
    rows = resolve_intervals(events, horizon)
    duration = sum(max(0.0, r.end - r.event.start)
                   for r in rows if r.event.aspect in TEMPORARY)
    starts = [e.start for e in events]
    return {"start": min(starts) if starts else 0.0,
            "end": max(starts) if starts else 0.0,
            "duration": duration, "n": len(events)}


def fold_count(events):
    return len({_norm(e.value) for e in events})


def fold_order(events):
    return sorted(events, key=lambda e: (e.start, e.seq))


def fold_changes(events):
    """Points where an entity's value changes: pointers, never values."""
    out = []
    last = {}
    for e in fold_order(events):
        old = last.get(e.entity)
        if old is not None and _norm(old.value) != _norm(e.value):
            out.append({"entity": e.entity, "at": e.start,
                        "from": old.seq, "to": e.seq})
        last[e.entity] = e
    return out


# ---------------------------------------------------------------------------
# tree: leaves plus structural summaries
# ---------------------------------------------------------------------------

@dataclass
class Node:
    node_id: str
    start: float = 0.0
    end: float = 0.0
    children: list = field(default_factory=list)
    n_events: int = 0
    entities: tuple = ()
    change_points: tuple = ()
    counts_by_value: dict = field(default_factory=dict)

    @property
    def is_leaf(self):
        return not self.children


def _summary(node_id, events):
    ordered = fold_order(events)
    counts = {}
    for e in ordered:
        counts[e.value] = counts.get(e.value, 0) + 1
    span = fold_interval(ordered, ordered[-1].start if ordered else 0.0)
    return Node(node_id=node_id, start=span["start"], end=span["end"],
                children=list(ordered), n_events=len(ordered),
                entities=tuple(sorted({e.entity for e in ordered})),
                change_points=tuple(c["to"] for c in fold_changes(ordered)),
                counts_by_value=counts)


def build_tree(events):
    """root -> one summary per entity -> event leaves."""
    ordered = fold_order(events)
    grouped = {}
    for e in ordered:
        grouped.setdefault(e.entity, []).append(e)
    children = [_summary("ent:" + ent, rows)
                for ent, rows in grouped.items()]
    # a node's children are ordered by event time: here by the span each
    # entity summary starts at, so the root is a time-ordered index too
    children.sort(key=lambda n: (n.start, n.node_id))
    counts = {}
    for e in ordered:
        counts[e.value] = counts.get(e.value, 0) + 1
    span = fold_interval(ordered, ordered[-1].start if ordered else 0.0)
    return Node(node_id="root", start=span["start"], end=span["end"],
                children=children, n_events=len(ordered),
                entities=tuple(sorted(grouped)),
                change_points=tuple(c["to"] for c in fold_changes(ordered)),
                counts_by_value=counts)


def _leaves(node):
    out = []
    for child in node.children:
        if isinstance(child, Event):
            out.append(child)
        else:
            out.extend(_leaves(child))
    return out


def _descendant_ids(node):
    return {e.seq for e in _leaves(node)}


def audit(root):
    """The three invariants; returns a list of (kind, node, detail) problems.

    Fail closed: a caller refuses a consolidation whose audit is non-empty.
    """
    problems = []

    def walk(node):
        leaves = _leaves(node)
        order = [(c.start, 0 if isinstance(c, Event) else 1,
                  c.seq if isinstance(c, Event) else c.node_id)
                 for c in node.children]
        if order != sorted(order):
            problems.append(("order", node.node_id, None))
        have = _descendant_ids(node)
        for point in node.change_points:
            if point not in have:
                problems.append(("change_point_missing", node.node_id, point))
        if node.n_events != len(have):
            problems.append(("n_events", node.node_id, None))
        # a summary is a fold of its children, so the audit recomputes every
        # fold: a count table, span or change point that the children do not
        # support is a shape violation, whichever way it was produced
        expected_counts = {}
        for e in leaves:
            expected_counts[e.value] = expected_counts.get(e.value, 0) + 1
        if node.counts_by_value != expected_counts:
            problems.append(("counts_mismatch", node.node_id, None))
        expected_changes = tuple(c["to"] for c in fold_changes(leaves))
        if node.change_points != expected_changes:
            problems.append(("change_points_mismatch", node.node_id, None))
        if leaves:
            span = fold_interval(leaves, max(e.start for e in leaves))
            if (node.start, node.end) != (span["start"], span["end"]):
                problems.append(("span_mismatch", node.node_id, None))
        # no aspect promotion: a summary states no aspect of its own
        if hasattr(node, "aspect"):
            problems.append(("aspect_promoted", node.node_id, None))
        for child in node.children:
            if isinstance(child, Node):
                walk(child)

    walk(root)
    return problems


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------

@dataclass
class FlatMemory:
    """What the current consolidation keeps: one active value per entity."""

    entries: list = field(default_factory=list)
    kept: tuple = ()

    def answers(self, op, entity, horizon):
        rows = [e for e in self.entries
                if e.entity == entity and e.seq in self.kept]
        if not rows:
            return None
        latest = max(rows, key=lambda e: (e.start, e.seq))
        if op in ("current", "single", "first", "order"):
            return latest.value
        if op == "count":
            return 1
        if op == "duration":
            return 0.0
        return None


@dataclass
class AscMemory:
    """Leaves plus summaries, and what a token budget actually kept.

    Aggregates read the entity summary when it survived the budget: that is
    the compression ASC pays for, and the leaves are then only the citations.
    When the summary is gone the reader falls back to the kept leaves, which
    is the same information a flat memory has.
    """

    root: Node
    leaves: list = field(default_factory=list)
    kept: tuple = ()
    kept_summaries: tuple = ()

    def summary(self, entity):
        for child in self.root.children:
            if isinstance(child, Node) and child.node_id == "ent:" + entity \
                    and entity in self.kept_summaries:
                return child
        return None

    def answers(self, op, entity, horizon):
        rows = [e for e in self.leaves
                if e.seq in self.kept and e.entity == entity
                and e.start <= horizon]
        node = self.summary(entity) if op in ("count", "duration") else None
        if node is not None:
            past = [e for e in node.children if e.start <= horizon]
            if op == "count":
                return fold_count(past)
            return fold_interval(past, horizon)["duration"]
        return structured_answer(rows, op, horizon)


def flat_consolidate(events):
    """The engine's policy, kept faithfully: newest assertion wins per key.

    Supersession compares event time (the engine's ``ts``), so the surviving
    value is the latest by event time; arrival order breaks ties. Aspect,
    interval and every older value are gone.
    """
    active = {}
    for e in sorted(events, key=lambda e: e.seq):
        cur = active.get(e.entity)
        if cur is None or (e.start, e.seq) >= (cur.start, cur.seq):
            active[e.entity] = e
    entries = list(active.values())
    return FlatMemory(entries=entries, kept=tuple(e.seq for e in entries))


def asc_consolidate(events):
    """Leaves plus summaries; refuses (None) when the shape audit fails."""
    root = build_tree(events)
    if audit(root):
        return None
    return AscMemory(root=root, leaves=list(fold_order(events)),
                     kept=tuple(e.seq for e in events),
                     kept_summaries=tuple(n.node_id[4:] for n in root.children
                                          if isinstance(n, Node)))


def structured_answer(events, op, horizon):
    """The operator reader over an event set that kept aspect and time."""
    if not events:
        return None
    if op == "current":
        active = [e for e in events if e.aspect in ("standing", "ongoing")]
        pool = active or events
        return max(pool, key=lambda e: (e.start, e.seq)).value
    if op == "count":
        return fold_count(events)
    if op == "duration":
        return fold_interval(events, horizon)["duration"]
    if op in ("single", "order"):
        return max(events, key=lambda e: (e.start, e.seq)).value
    if op == "first":
        return min(events, key=lambda e: (e.start, e.seq)).value
    return None


def gold_answer(events, op, entity, horizon):
    rows = [e for e in events if e.entity == entity and e.start <= horizon]
    return structured_answer(rows, op, horizon)


# ---------------------------------------------------------------------------
# rendering under a matched token budget (whitespace words)
# ---------------------------------------------------------------------------

def n_tokens(text):
    return len(str(text).split())


def _clip(text, words):
    parts = str(text).split()
    return " ".join(parts[:words])


def flat_lines(memory):
    return ["%s: %s" % (e.entity, e.value)
            for e in sorted(memory.entries, key=lambda e: (e.start, e.seq),
                            reverse=True)]


def asc_lines(memory, horizon, leaf_share=0.5):
    """Summary lines first, then leaves newest first, under one budget.

    The summary layer gets ``leaf_share`` of the budget at most for leaves:
    summaries are the compression that makes the leaves affordable, so they
    are paid for first, but a policy that spends everything on summaries has
    no evidence left to cite.
    """
    lines = []
    for child in sorted((c for c in memory.root.children if isinstance(c, Node)),
                        key=lambda n: (-n.n_events, n.node_id)):
        changes = []
        for point in child.change_points:
            hit = [e for e in child.children if e.seq == point]
            if hit:
                changes.append(iso(hit[0].start))
        line = ("%s: n=%d span=%s..%s changes=%s values=%s" % (
            child.node_id[4:], child.n_events, iso(child.start),
            iso(child.end), ",".join(changes) or "-",
            ",".join("%s:%d" % (v, c) for v, c in sorted(
                child.counts_by_value.items())[:4])))
        lines.append((child.node_id[4:], line))
    return lines


def budget(memory, horizon, limit, leaf_share=0.5):
    """Render one policy under ``limit`` words.

    Returns (lines, kept leaf ids, kept summary entities). What is not kept is
    not available to the reader, so truncation is real, not cosmetic.
    """
    if isinstance(memory, FlatMemory):
        out, used = [], 0
        kept = []
        ordered = sorted(memory.entries, key=lambda e: (e.start, e.seq),
                         reverse=True)
        for e, line in zip(ordered, flat_lines(memory)):
            cost = n_tokens(line)
            if used + cost > limit:
                break
            out.append(line)
            used += cost
            kept.append(e.seq)
        return out, tuple(kept), ()

    summary_budget = max(1, int(limit * (1.0 - leaf_share)))
    out, used = [], 0
    kept_summaries = []
    for entity, line in asc_lines(memory, horizon):
        cost = n_tokens(line)
        if used + cost > summary_budget:
            break
        out.append(line)
        used += cost
        kept_summaries.append(entity)
    kept = []
    for e in reversed(fold_order(memory.leaves)):
        if e.start > horizon:
            continue
        line = "%s: %s [%s] %s" % (e.entity, e.value, e.aspect, iso(e.start))
        cost = n_tokens(line)
        if used + cost > limit:
            continue
        out.append(line)
        used += cost
        kept.append(e.seq)
    return out, tuple(kept), tuple(kept_summaries)


def with_budget(memory, horizon, limit, leaf_share=0.5):
    """The memory as the reader sees it after truncation."""
    lines, kept, summaries = budget(memory, horizon, limit, leaf_share)
    if isinstance(memory, FlatMemory):
        return FlatMemory(entries=list(memory.entries), kept=kept), lines
    return AscMemory(root=memory.root, leaves=list(memory.leaves),
                     kept=kept, kept_summaries=summaries), lines
