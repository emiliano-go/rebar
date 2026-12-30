"""Interfaces for the four heads, and the checks code applies to their output.

Heads propose. These types are all a head can say, so anything outside them is
rejected here rather than interpreted. No head in this module is trained.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from organ.graph.contracts import PlanDelta
from organ.graph.errors import GraphError
from organ.graph.store import EvidenceStore

ACTIONS = ("call", "continue", "repair", "clarify", "abstain", "finish")
MAX_LOOPS = 4
PERCEPT_KINDS = ("text", "record", "number")


class HeadError(GraphError):
    """A head said something it is not allowed to say."""


@dataclass(frozen=True)
class GraphView:
    """Bounded projection of one turn, the planner's only input."""

    turn_id: str
    request: str
    step: int = 0
    observations: tuple[dict[str, Any], ...] = ()
    steps_left: int = 8
    reads_left: int = 16
    open: tuple[str, ...] = ()      # the request in hand, while nothing supports it
    passes: int = 1                 # how deep this review is
    before: tuple[str, ...] = ()    # what this chat has done so far, earlier turns and this one, as steps
    waiting: str = ""               # the last turn's request, when nothing came of it


@dataclass(frozen=True)
class Decision:
    action: str
    loops: int = 1
    reason: str = ""

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise HeadError("unknown_action", self.action)
        if not 1 <= self.loops <= MAX_LOOPS:
            raise HeadError("bad_loop_depth", str(self.loops))


class InputHead(Protocol):
    def plan(self, view: GraphView, tools: Sequence[dict[str, Any]],
             loops: int) -> PlanDelta: ...


class DecisionHead(Protocol):
    def decide(self, view: GraphView) -> Decision: ...


class OutputHead(Protocol):
    def compose(self, question: str, store: EvidenceStore) -> list[Any]:
        """Return checked segments (see segments.py), never text."""
        ...


class VisualHead(Protocol):
    def perceive(self, image: bytes) -> list["Percept"]: ...


def check_decision(decision: Decision, view: GraphView) -> Decision:
    """Code keeps the limits: no spending what is not left, no finishing with nothing behind it."""
    if decision.action == "finish" and view.open:
        raise HeadError("unfinished", ", ".join(view.open))
    if decision.action in ("call", "continue", "repair"):
        if view.steps_left <= 0 or view.reads_left <= 0:
            raise HeadError("budget_exhausted", decision.action)
    return decision


def check_plan(delta: PlanDelta, view: GraphView,
               tools: Sequence[dict[str, Any]]) -> PlanDelta:
    """Reject a plan for the wrong turn or one naming a tool that was not offered."""
    if delta.turn_id != view.turn_id:
        raise HeadError("wrong_turn", delta.turn_id)
    offered = {t["name"] for t in tools}
    for node in delta.add_nodes:
        if node.operation not in offered:
            raise HeadError("unoffered_tool", node.operation)
    return delta


@dataclass(frozen=True)
class Percept:
    """One thing the visual head read, with where it read it."""

    kind: str
    value: Any
    page: int
    box: tuple[int, int, int, int]
    confidence: float

    def __post_init__(self) -> None:
        if self.kind not in PERCEPT_KINDS:
            raise HeadError("unknown_percept", self.kind)
        if not 0.0 <= self.confidence <= 1.0:
            raise HeadError("bad_confidence", str(self.confidence))


def percepts_to_evidence(percepts: Sequence[Percept], store: EvidenceStore,
                         uri: str, min_confidence: float
                         ) -> tuple[list[str], list[Percept]]:
    """Store confident percepts; return (ids, rejected) so nothing vanishes."""
    ids: list[str] = []
    rejected: list[Percept] = []
    for p in percepts:
        if p.confidence < min_confidence:
            rejected.append(p)
            continue
        source = {"uri": uri, "page": p.page, "box": list(p.box),
                  "confidence": p.confidence}
        ids.append(store.add(p.kind, p.value, "visual_head", source=source,
                             status="extracted"))
    return ids, rejected


def percepts_from_ocr(ocr: dict[str, Any], page: int = 0) -> list[Percept]:
    """Adapt the existing OCR payload (line confidence 0-100) to percepts."""
    return [Percept("text", line["text"], page, tuple(line["bbox"]),
                    line["confidence"] / 100.0)
            for line in ocr["lines"] if line["text"].strip()]
