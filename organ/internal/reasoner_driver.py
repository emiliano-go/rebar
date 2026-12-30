"""Execution driver for organ.internal.reasoner.

Moved out of reasoner.py to keep that module under the 1,000-line cap. Public
names remain available from organ.internal.reasoner through lazy re-exports.
"""
from __future__ import annotations

import copy
import datetime
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from organ.graph.errors import GraphError, SchemaError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate
from organ.graph.store import EvidenceStore
from organ.internal.reasoner import (
    COMPOSITE,
    Candidate,
    DEFAULT_MAX_STEPS,
    LEAF_RULES,
    OPERATION,
    PRODUCER,
    ReasonerError,
    Want,
    _Env,
    _Examined,
    _Index,
    _apply_step,
    _date,
    _examine,
    _exists,
    _index,
    _split_done,
    want_from_dict,
)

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
