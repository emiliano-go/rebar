"""Validates and runs plan deltas against organ operations. One Executor per user turn."""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from organ.graph.contracts import STATUSES, Observation, PlanDelta, TaskNode
from organ.graph.errors import (ContractError, GraphError, ReplayMiss, SchemaError,
                               StoreError)
from organ.graph.schema import check_schema, validate
from organ.graph.store import KINDS, EvidenceStore
from organ.graph.trace import NULL_TURN, TurnTrace

if TYPE_CHECKING:
    from organ.graph.journal import Journal

logger = logging.getLogger(__name__)

ACCESS_MODES = ("read", "write")


def canonical_json(value: Any) -> str:
    """Stable JSON text used for call identity. Raises TypeError/ValueError if not JSON."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def json_copy(value: Any) -> Any:
    """Return the JSON-native form of `value` (tuples become lists, keys become strings)."""
    return json.loads(canonical_json(value))


@dataclass(frozen=True)
class OrganResult:
    """What an organ returns for one call. evidence is a tuple of (kind, value, source)."""

    status: str
    value: Any = None
    reason: str = ""
    evidence: tuple = ()
    transient: bool = False


@dataclass(frozen=True)
class Operation:
    """A callable organ operation with its argument schema and access mode."""

    name: str
    parameters: dict[str, Any]
    access: str
    invoke: Callable[[dict[str, Any]], OrganResult]
    producer: str = ""


class Catalogue:
    """Named operations. Rejects duplicate names and unsupported parameter schemas."""

    def __init__(self, operations: Iterable[Operation]) -> None:
        self._ops: dict[str, Operation] = {}
        for op in operations:
            if not isinstance(op, Operation):
                raise ContractError("wrong_type", "catalogue entries must be Operation")
            if not isinstance(op.name, str) or not op.name.strip():
                raise ContractError("empty_value", "operation name must be non-empty")
            if op.name in self._ops:
                raise ContractError("duplicate_operation", f"operation {op.name!r} is duplicated")
            if op.access not in ACCESS_MODES:
                raise ContractError("invalid_access", f"access must be one of {ACCESS_MODES}")
            if not callable(op.invoke):
                raise ContractError("wrong_type", f"operation {op.name!r} invoke is not callable")
            check_schema(op.parameters)
            self._ops[op.name] = op

    def get(self, name: str) -> Operation | None:
        return self._ops.get(name)

    def operations(self) -> tuple[Operation, ...]:
        return tuple(self._ops.values())


@dataclass(frozen=True)
class Budgets:
    """Per-delta and per-turn limits checked before any node runs."""

    max_distinct_operations_per_delta: int = 3
    max_fanout: int = 16
    max_planner_steps: int = 8
    max_read_calls: int = 16


class _Halt(Exception):
    """Internal: ends one node early with a status and reason."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _dependency_order(nodes: tuple[TaskNode, ...]) -> list[TaskNode]:
    """Topological order, stable: the earliest delta node that is ready runs next."""
    ids = {n.id for n in nodes}
    done: set[str] = set()
    pending = list(nodes)
    ordered: list[TaskNode] = []
    while pending:
        for index, node in enumerate(pending):
            if all(dep in done or dep not in ids for dep in node.depends_on):
                ordered.append(node)
                done.add(node.id)
                del pending[index]
                break
        else:
            raise GraphError("dependency_cycle", "plan delta contains a dependency cycle")
    return ordered


def _follow(value: Any, path: tuple[str, ...]) -> tuple[bool, Any]:
    """Walk dict keys and list indices (digit strings). Returns (found, value)."""
    current = value
    for segment in path:
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        elif (isinstance(current, list) and segment.isascii() and segment.isdigit()
              and int(segment) < len(current)):
            current = current[int(segment)]
        else:
            return False, None
    return True, current


def _normalize_result(raw: object) -> OrganResult | None:
    """Return a JSON-normalized copy of a valid organ result, or None if it is invalid."""
    if not isinstance(raw, OrganResult):
        return None
    if not isinstance(raw.status, str) or raw.status not in STATUSES:
        return None
    if not isinstance(raw.reason, str):
        return None
    if raw.status == "done" and raw.reason != "":
        return None
    if raw.status != "done" and not raw.reason.strip():
        return None
    if not isinstance(raw.transient, bool) or not isinstance(raw.evidence, tuple):
        return None
    try:
        value = json_copy(raw.value)
        evidence = []
        for item in raw.evidence:
            if not isinstance(item, tuple) or len(item) != 3:
                return None
            kind, ev_value, source = item
            if kind not in KINDS or kind == "derived":
                return None
            if source is not None and not isinstance(source, Mapping):
                return None
            evidence.append((kind, json_copy(ev_value),
                             None if source is None else json_copy(dict(source))))
    except (TypeError, ValueError):
        return None
    return OrganResult(status=raw.status, value=value, reason=raw.reason,
                       evidence=tuple(evidence), transient=raw.transient)


def _serialize_result(result: OrganResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "value": result.value,
        "reason": result.reason,
        "evidence": [[kind, value, source] for kind, value, source in result.evidence],
        "transient": result.transient,
    }


class Executor:
    """Runs plan deltas. Validates a whole delta before running any of its nodes."""

    def __init__(self, catalogue: Catalogue, store: EvidenceStore, budgets: Budgets = Budgets(),
                 confirmed: set[str] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 journal: Journal | None = None, trace: TurnTrace | None = None) -> None:
        self._catalogue = catalogue
        self._trace = trace or NULL_TURN
        self._store = store
        self._budgets = budgets
        self._confirmed = confirmed if confirmed is not None else set()
        self._clock = clock
        self._journal = journal
        self._observations: dict[str, Observation] = {}
        self._known_ids: set[str] = set()
        self._executed_keys: set[str] = set()
        self._invoked_reads: set[tuple[str, str]] = set()
        self._planner_steps = 0
        self._planned_reads = 0
        self._call_seq = 0
        self.exception_count = 0

    @property
    def observations(self) -> dict[str, Observation]:
        """Copy of node_id -> Observation for every node run so far."""
        return dict(self._observations)

    def execute(self, delta: PlanDelta) -> list[Observation]:
        """Validate the whole delta, then run its nodes in dependency order."""
        try:
            order, reads = self._validate(delta)
        except GraphError as exc:
            self._trace.event("executor", "rejected", reason=exc.reason, message=exc.message,
                              nodes=[n.id for n in delta.add_nodes])
            raise
        self._trace.event("executor", "validated", nodes=[n.id for n in delta.add_nodes],
                          order=[n.id for n in order], reads=reads)
        self._planner_steps += 1
        self._planned_reads += reads
        self._known_ids.update(n.id for n in delta.add_nodes)
        calls: list[dict[str, Any]] = []
        produced: list[Observation] = []
        for node in order:
            op = self._catalogue.get(node.operation)
            if op is None:  # pragma: no cover - validated above
                raise GraphError("unknown_operation", f"unknown operation {node.operation!r}")
            obs = self._run_node(node, op, calls)
            self._observations[node.id] = obs
            produced.append(obs)
        if self._journal is not None:
            self._journal.record(delta.to_dict(), calls, [o.to_dict() for o in produced])
        if self._trace.enabled:
            evidence = [self._store.get(i) for o in produced for i in o.evidence_ids]
            self._trace.graph(delta.to_dict(), [o.to_dict() for o in produced], evidence)
        return produced

    def _validate(self, delta: PlanDelta) -> tuple[list[TaskNode], int]:
        budgets = self._budgets
        nodes = delta.add_nodes
        ids = {n.id for n in nodes}
        for node in nodes:
            op = self._catalogue.get(node.operation)
            if op is None:
                raise GraphError("unknown_operation",
                                 f"node {node.id}: unknown operation {node.operation!r}")
            if node.access != op.access:
                raise GraphError("access_mismatch",
                                 f"node {node.id}: access {node.access!r} but operation "
                                 f"{op.name!r} is {op.access!r}")
            if node.id in self._known_ids:
                raise GraphError("duplicate_node_id", f"node id {node.id!r} is already used")
        for node in nodes:
            for dep in node.depends_on:
                if dep not in ids and dep not in self._known_ids:
                    raise GraphError("unknown_dependency",
                                     f"node {node.id} depends on unknown node {dep!r}")
        order = _dependency_order(nodes)
        distinct = {n.operation for n in nodes}
        if len(distinct) > budgets.max_distinct_operations_per_delta:
            raise GraphError("too_many_operations",
                             f"delta uses {len(distinct)} operations; limit is "
                             f"{budgets.max_distinct_operations_per_delta}")
        fanout: dict[str, int] = {}
        writes: dict[str, int] = {}
        for node in nodes:
            fanout[node.operation] = fanout.get(node.operation, 0) + 1
            if node.access == "write":
                writes[node.operation] = writes.get(node.operation, 0) + 1
        for name, count in fanout.items():
            if count > budgets.max_fanout:
                raise GraphError("fanout_exceeded",
                                 f"{count} nodes of {name!r}; limit is {budgets.max_fanout}")
        for name, count in writes.items():
            if count > 1:
                raise GraphError("write_fanout", f"{count} write nodes of {name!r} in one delta")
        if self._planner_steps >= budgets.max_planner_steps:
            raise GraphError("planner_budget",
                             f"planner step limit {budgets.max_planner_steps} reached")
        reads = sum(1 for n in nodes if n.access == "read")
        if self._planned_reads + reads > budgets.max_read_calls:
            raise GraphError("read_budget",
                             f"read calls would exceed limit {budgets.max_read_calls}")
        return order, reads

    def _run_node(self, node: TaskNode, op: Operation, calls: list[dict[str, Any]]) -> Observation:
        self._call_seq += 1
        call_id = f"call_{self._call_seq}"
        started = self._clock()
        status, value, reason, evidence = self._decide(node, op, calls)
        ids: tuple[str, ...] = ()
        try:
            ids = tuple(self._store.add(kind, item, node.id, source)
                        for kind, item, source in evidence)
        except StoreError as exc:
            self._trace.event("executor", "store_rejected", node=node.id, reason=exc.reason)
            status, value, reason, ids = "failed", None, "invalid_result", ()
        latency = max(0, round((self._clock() - started) * 1000))
        self._trace.event("executor", "node", node=node.id, call_id=call_id,
                          operation=op.name, status=status, reason=reason,
                          evidence_ids=list(ids), latency_ms=latency)
        return Observation(node_id=node.id, call_id=call_id, status=status, value=value,
                           evidence_ids=ids, reason=reason, producer=op.producer,
                           latency_ms=latency)

    def _decide(self, node: TaskNode, op: Operation, calls: list[dict[str, Any]]
                ) -> tuple[str, Any, str, tuple]:
        """Return (status, value, reason, evidence) for one node."""
        try:
            for dep in node.depends_on:
                dep_obs = self._observations.get(dep)
                if dep_obs is None or dep_obs.status != "done":
                    raise _Halt("blocked", "dependency_not_done")
            args = self._resolve(node)
            try:
                validate(args, op.parameters)
            except SchemaError as exc:
                raise _Halt("failed", exc.reason) from exc
            if op.access == "write":
                key = node.idempotency_key
                if key is None or key not in self._confirmed:
                    raise _Halt("blocked", "needs_confirmation")
                if key in self._executed_keys:
                    raise _Halt("blocked", "duplicate_write")
                self._executed_keys.add(key)
            else:
                marker = (op.name, canonical_json(args))
                if marker in self._invoked_reads:
                    raise _Halt("blocked", "repeated_call")
                self._invoked_reads.add(marker)
            result = self._call(node, op, args, calls)
            if result.status == "failed" and result.transient and op.access == "read":
                self._trace.event("executor", "retry", node=node.id, operation=op.name)
                result = self._call(node, op, args, calls)
            return result.status, result.value, result.reason, result.evidence
        except _Halt as halt:
            self._trace.event("executor", "halt", node=node.id, operation=op.name,
                              status=halt.status, reason=halt.reason)
            return halt.status, None, halt.reason, ()

    def _resolve(self, node: TaskNode) -> dict[str, Any]:
        args = json_copy(node.arguments)
        for name, ref in node.inputs.items():
            if name in node.arguments:
                raise _Halt("failed", "argument_conflict")
            found, value = _follow(self._observations[ref.node_id].value, ref.path)
            if not found:
                raise _Halt("missing", "input_path_missing")
            args[name] = copy.deepcopy(value)
        return args

    def _call(self, node: TaskNode, op: Operation, args: dict[str, Any],
              calls: list[dict[str, Any]]) -> OrganResult:
        """Invoke the organ once. Only ReplayMiss propagates; other errors are recorded."""
        try:
            raw = op.invoke(copy.deepcopy(args))
        except ReplayMiss:
            raise
        except Exception:
            logger.exception("organ operation %s raised on node %s", op.name, node.id)
            self.exception_count += 1
            calls.append(_call_entry(node, op, args, "raised", None))
            self._trace.event("executor", "call", node=node.id, operation=op.name,
                              arguments=args, outcome="raised")
            raise _Halt("failed", "organ_exception") from None
        result = _normalize_result(raw)
        if result is None:
            calls.append(_call_entry(node, op, args, "invalid", None))
            self._trace.event("executor", "call", node=node.id, operation=op.name,
                              arguments=args, outcome="invalid")
            raise _Halt("failed", "invalid_result")
        calls.append(_call_entry(node, op, args, "result", _serialize_result(result)))
        self._trace.event("executor", "call", node=node.id, operation=op.name,
                          arguments=args, outcome="result", status=result.status,
                          reason=result.reason, evidence=len(result.evidence))
        return result


def _call_entry(node: TaskNode, op: Operation, args: dict[str, Any], outcome: str,
                result: dict[str, Any] | None) -> dict[str, Any]:
    return {"node_id": node.id, "operation": op.name, "arguments": args,
            "outcome": outcome, "result": result}
