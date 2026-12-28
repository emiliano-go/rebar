"""Multi-turn graph routing: every tool call is a graph node, and the decision organ
decides after each pass whether something goes back into the graph.

The planner (whatever produces calls) stays outside this module. It runs its calls
through `TurnLoop.call`; `TurnLoop.settle` then loops:

  repair    a call failed and the state has changed, or code can build a fix for it
  continue  a requested action has no successful call and code can build a verified one
  finish    nothing left that the evidence justifies

Code builds the candidates and checks them. The decision organ only chooses what kind
of step comes next; it never invents a call.
"""
from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import (Budgets, Catalogue, Executor, Operation,
                                  OrganResult)
from organ.graph.heads import MAX_LOOPS, Decision
from organ.graph.store import EvidenceStore
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.goals import asked_for

OP_CALL = "tool.call"
_PARAMS = {"type": "object",
           "properties": {"name": {"type": "string"}, "text": {"type": "string"},
                          "arguments": {"type": "object"}},
           "required": ["name", "text"]}
# Calls that only change what later calls are allowed to do or where they look.
# A failure line starts with the word error or traceback, not with "errors" or "error_count".
_ERROR_HEAD = re.compile(r"(error|traceback)(?=[\s:(\[]|$)")
_ENABLING = re.compile(r"(^|[._])(cd|mkdir)$|login|log_in|authenticate|sign_in")


def parse_call(text: str) -> tuple[str, dict[str, Any]]:
    """('name', kwargs) from 'name(a=1)'. Unreadable parts stay out of the arguments."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
        name = ast.unparse(node.func)
    except (SyntaxError, ValueError, AttributeError):
        return text.split("(", 1)[0].strip() or "unknown", {}
    args: dict[str, Any] = {}
    for kw in node.keywords:
        try:
            value = ast.literal_eval(kw.value)
            json.dumps(value, allow_nan=False)
        except (ValueError, TypeError, SyntaxError):
            value = ast.unparse(kw.value)
        if kw.arg:
            args[kw.arg] = value
    return name, args


def failure_of(result: Any) -> str:
    """The environment's error message, or '' for a successful result.

    Strict on purpose: a result that merely mentions the word "error" in its data
    must not trigger a repair.
    """
    value = result
    if isinstance(value, str):
        stripped = value.strip()
        if _ERROR_HEAD.match(stripped.lower()):
            return stripped
        try:
            value = json.loads(stripped)
        except ValueError:
            return ""
    if isinstance(value, dict) and value.get("error"):
        return str(value["error"])
    return ""


@dataclass
class Attempt:
    seq: int
    text: str
    name: str
    result: Any
    failure: str
    origin: str


@dataclass(frozen=True)
class Proposal:
    """What the decision organ wants run next, and why."""

    decision: Decision
    calls: tuple[str, ...] = ()
    reason: str = ""
    target: str = ""


class DecisionOrgan:
    """Rule-based choice of the next step from the turn's observations.

    `repair(text, result)` returns call texts that fix a failed call.
    `uncovered(request, attempts)` returns requested actions with no successful call.
    `candidates(clause)` returns call texts that already passed schema and dry-run checks.
    """

    def __init__(self, repair: Callable[[str, Any], Sequence[str]] | None = None,
                 uncovered: Callable[[str, list[Attempt]], Sequence[str]] | None = None,
                 candidates: Callable[[str], Sequence[str]] | None = None) -> None:
        self._repair = repair
        self._uncovered = uncovered
        self._candidates = candidates

    def decide(self, request: str, attempts: list[Attempt],
               handled: set[str]) -> Proposal:
        succeeded = {a.text for a in attempts if not a.failure}
        for failed in attempts:
            if not failed.failure or failed.text in succeeded or failed.text in handled:
                continue
            later_enabler = any(a.seq > failed.seq and not a.failure
                                and _ENABLING.search(a.name) for a in attempts)
            fixes: list[str] = []
            if not later_enabler and self._repair is not None:
                fixes = [c for c in self._repair(failed.text, failed.result)
                         if c not in succeeded]
            if later_enabler or fixes:
                calls = tuple(fixes) + (() if failed.text in fixes else (failed.text,))
                return Proposal(Decision("repair"), calls,
                                "state changed after the failure" if later_enabler
                                else "fix built from the error", failed.text)
        if self._uncovered is not None and self._candidates is not None:
            for clause in self._uncovered(request, attempts):
                if clause in handled:
                    continue
                calls = tuple(c for c in self._candidates(clause) if c not in succeeded)
                if calls:
                    return Proposal(Decision("continue"), calls,
                                    "requested action has no successful call", clause)
        return Proposal(Decision("finish" if attempts else "abstain"),
                        reason="nothing else is justified by the evidence")


class TurnLoop:
    """One user turn: executes calls as graph nodes and runs the decision loop."""

    def __init__(self, run: Callable[[str], Any], turn_id: str,
                 trace: TurnTrace | None = None, store: EvidenceStore | None = None,
                 max_loops: int = MAX_LOOPS) -> None:
        self._run = run
        self._turn_id = turn_id
        self._trace = trace or NULL_TURN
        self._max_loops = max_loops
        self._seq = 0
        self._origin = "planner"
        self._raw: tuple[bool, Any] = (False, None)
        self._raised: BaseException | None = None
        self.attempts: list[Attempt] = []
        self.executor = Executor(
            Catalogue([Operation(OP_CALL, _PARAMS, "write", self._invoke, "environment")]),
            store or EvidenceStore(),
            Budgets(max_planner_steps=256, max_fanout=1),
            confirmed=_AnyKey(), trace=self._trace)

    def _invoke(self, arguments: dict[str, Any]) -> OrganResult:
        try:
            result = self._run(arguments["text"])
        except BaseException as exc:
            self._raised = exc
            raise
        self._raw = (True, result)
        failure = failure_of(result)
        record = {"call": arguments["text"], "result": str(result)[:4000]}
        return OrganResult(status="failed" if failure else "done", value=record,
                           reason=failure[:300] if failure else "",
                           evidence=(("record", record, None),))

    def call(self, text: str) -> Any:
        """Run one call as a graph node and return the environment's raw result."""
        self._seq += 1
        name, args = parse_call(text)
        node = TaskNode(id=f"n{self._seq}", operation=OP_CALL,
                        arguments={"name": name, "text": text, "arguments": args},
                        access="write", idempotency_key=f"{self._turn_id}:{self._seq}")
        self._raw, self._raised = (False, None), None
        observation = self.executor.execute(PlanDelta(
            turn_id=self._turn_id, planner_step=self._seq - 1, add_nodes=(node,)))[0]
        if self._raised is not None:
            raise self._raised
        ran, result = self._raw
        if not ran:
            raise RuntimeError(f"graph did not run {text!r}: {observation.reason}")
        self.attempts.append(Attempt(self._seq, text, name, result, failure_of(result),
                                     self._origin))
        return result

    def settle(self, request: str, organ: DecisionOrgan) -> list[list[str]]:
        """Loop until the decision organ says finish. Returns the extra steps run."""
        handled: set[str] = set()
        steps: list[list[str]] = []
        for loop in range(self._max_loops):
            proposal = organ.decide(request, list(self.attempts), handled)
            self._trace.decision("decision", "next_step", proposal.decision.action,
                                 candidates=list(proposal.calls), reason=proposal.reason,
                                 scores={"loop": loop, "target": proposal.target})
            if proposal.decision.action not in ("repair", "continue"):
                break
            handled.add(proposal.target)
            self._origin = proposal.decision.action
            step = []
            for text in proposal.calls:
                # calls the organ adds itself must be ones the request allows
                if not asked_for(parse_call(text)[0], request):
                    self._trace.decision("decision", "blocked", text, reason="not asked for")
                    handled.add(text)
                    break
                result = self.call(text)
                step.append(text)
                if failure_of(result):
                    # a broken fix must not let the rest of the chain run
                    handled.add(text)
                    break
            self._origin = "planner"
            if step:
                steps.append(step)
        return steps


class _AnyKey(set):
    """The user asked for this turn's actions, so each planned write is confirmed.

    Duplicate writes are still blocked: every node carries its own key.
    """

    def __contains__(self, key: object) -> bool:
        return True
