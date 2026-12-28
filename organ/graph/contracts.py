"""Typed contracts for plan deltas, task nodes and observations."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from organ.graph.errors import ContractError

STATUSES = ("done", "missing", "ambiguous", "failed", "blocked")
OUTCOMES = ("continue", "complete", "partial", "clarify", "abstain")
ACCESS_MODES = ("read", "write")
PLAN_SCHEMA = "rebar-plan-delta-v1"


def _non_empty(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise ContractError("wrong_type", f"{name} must be a string")
    if not value.strip():
        raise ContractError("empty_value", f"{name} must be non-empty")


def _check_json(value: object, name: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError("not_json", f"{name} is not JSON-compatible") from exc


def _open(data: object, name: str, required: frozenset[str],
          optional: frozenset[str]) -> dict[str, Any]:
    """Check a mapping has exactly the expected keys and return a shallow copy."""
    if not isinstance(data, Mapping):
        raise ContractError("wrong_type", f"{name} must be an object")
    keys = set(data)
    unknown = keys - required - optional
    if unknown:
        raise ContractError("unknown_key",
                            f"{name} has unknown keys {sorted(map(str, unknown))}")
    missing = required - keys
    if missing:
        raise ContractError("missing_key", f"{name} is missing {sorted(missing)}")
    return dict(data)


def _str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ContractError("wrong_type", f"{name} must be a string")
    return value


def _opt_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _str(value, name)


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError("wrong_type", f"{name} must be an integer")
    return value


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError("wrong_type", f"{name} must be a boolean")
    return value


def _obj(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("wrong_type", f"{name} must be an object")
    return dict(value)


def _items(value: object, name: str) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ContractError("wrong_type", f"{name} must be an array")
    return list(value)


def _str_tuple(value: object, name: str) -> tuple[str, ...]:
    return tuple(_str(item, f"{name}[]") for item in _items(value, name))


@dataclass(frozen=True)
class ObservationRef:
    """Pointer to a value inside an earlier node's observation."""

    node_id: str
    path: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _non_empty(self.node_id, "node_id")
        if not isinstance(self.path, tuple) or not all(isinstance(p, str) for p in self.path):
            raise ContractError("wrong_type", "path must be a tuple of strings")

    def to_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "path": list(self.path)}

    @classmethod
    def from_dict(cls, data: object) -> ObservationRef:
        d = _open(data, "ObservationRef", frozenset({"node_id"}), frozenset({"path"}))
        return cls(node_id=_str(d["node_id"], "node_id"),
                   path=_str_tuple(d.get("path", []), "path"))


@dataclass(frozen=True)
class TaskNode:
    """One planned operation in the task graph."""

    id: str
    operation: str
    arguments: dict[str, Any]
    inputs: dict[str, ObservationRef] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    required: bool = True
    access: str = "read"
    idempotency_key: str | None = None

    def __post_init__(self) -> None:
        _non_empty(self.id, "id")
        _non_empty(self.operation, "operation")
        if not isinstance(self.arguments, dict):
            raise ContractError("wrong_type", "arguments must be an object")
        _check_json(self.arguments, "arguments")
        if not isinstance(self.inputs, dict) or not all(
            isinstance(k, str) and isinstance(v, ObservationRef) for k, v in self.inputs.items()
        ):
            raise ContractError("wrong_type", "inputs must map strings to ObservationRef")
        if not isinstance(self.depends_on, tuple):
            raise ContractError("wrong_type", "depends_on must be a tuple")
        for dep in self.depends_on:
            _non_empty(dep, "depends_on")
        _bool(self.required, "required")
        if self.access not in ACCESS_MODES:
            raise ContractError("invalid_access", f"access must be one of {ACCESS_MODES}")
        if self.idempotency_key is not None:
            _non_empty(self.idempotency_key, "idempotency_key")
        if self.id in self.depends_on:
            raise ContractError("self_dependency", f"node {self.id} depends on itself")
        for ref in self.inputs.values():
            if ref.node_id not in self.depends_on:
                raise ContractError(
                    "undeclared_input",
                    f"node {self.id} reads {ref.node_id} without depending on it")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "operation": self.operation,
            "arguments": copy.deepcopy(self.arguments),
            "inputs": {k: v.to_dict() for k, v in self.inputs.items()},
            "depends_on": list(self.depends_on),
            "required": self.required,
            "access": self.access,
            "idempotency_key": self.idempotency_key,
        }

    @classmethod
    def from_dict(cls, data: object) -> TaskNode:
        d = _open(data, "TaskNode", frozenset({"id", "operation", "arguments"}),
                  frozenset({"inputs", "depends_on", "required", "access", "idempotency_key"}))
        raw_inputs = _obj(d.get("inputs", {}), "inputs")
        inputs = {_str(k, "inputs key"): ObservationRef.from_dict(v)
                  for k, v in raw_inputs.items()}
        return cls(
            id=_str(d["id"], "id"),
            operation=_str(d["operation"], "operation"),
            arguments=_obj(d["arguments"], "arguments"),
            inputs=inputs,
            depends_on=_str_tuple(d.get("depends_on", []), "depends_on"),
            required=_bool(d.get("required", True), "required"),
            access=_str(d.get("access", "read"), "access"),
            idempotency_key=_opt_str(d.get("idempotency_key"), "idempotency_key"),
        )


@dataclass(frozen=True)
class PlanDelta:
    """One planner turn: new nodes plus an optional terminal outcome."""

    turn_id: str
    planner_step: int
    add_nodes: tuple[TaskNode, ...]
    terminal: bool = False
    terminal_node_ids: tuple[str, ...] = ()
    outcome: str = "continue"
    clarification: str | None = None
    schema: str = PLAN_SCHEMA

    def __post_init__(self) -> None:
        _non_empty(self.turn_id, "turn_id")
        _int(self.planner_step, "planner_step")
        if self.planner_step < 0:
            raise ContractError("negative_value", "planner_step must be >= 0")
        if not isinstance(self.add_nodes, tuple) or not all(
            isinstance(n, TaskNode) for n in self.add_nodes
        ):
            raise ContractError("wrong_type", "add_nodes must be a tuple of TaskNode")
        ids = [n.id for n in self.add_nodes]
        if len(set(ids)) != len(ids):
            raise ContractError("duplicate_node_id", "add_nodes contains duplicate ids")
        _bool(self.terminal, "terminal")
        if not isinstance(self.terminal_node_ids, tuple):
            raise ContractError("wrong_type", "terminal_node_ids must be a tuple")
        for node_id in self.terminal_node_ids:
            _non_empty(node_id, "terminal_node_ids")
        if self.terminal_node_ids and not self.terminal:
            raise ContractError("terminal_ids_without_terminal",
                                "terminal_node_ids requires terminal=True")
        if self.outcome not in OUTCOMES:
            raise ContractError("invalid_outcome", f"outcome must be one of {OUTCOMES}")
        if self.clarification is not None:
            _str(self.clarification, "clarification")
        if self.outcome == "clarify" and not (self.clarification or "").strip():
            raise ContractError("missing_clarification", "outcome clarify needs clarification")
        if self.schema != PLAN_SCHEMA:
            raise ContractError("invalid_schema", f"schema must be {PLAN_SCHEMA}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "planner_step": self.planner_step,
            "add_nodes": [n.to_dict() for n in self.add_nodes],
            "terminal": self.terminal,
            "terminal_node_ids": list(self.terminal_node_ids),
            "outcome": self.outcome,
            "clarification": self.clarification,
            "schema": self.schema,
        }

    @classmethod
    def from_dict(cls, data: object) -> PlanDelta:
        d = _open(data, "PlanDelta", frozenset({"turn_id", "planner_step", "add_nodes"}),
                  frozenset({"terminal", "terminal_node_ids", "outcome", "clarification",
                             "schema"}))
        return cls(
            turn_id=_str(d["turn_id"], "turn_id"),
            planner_step=_int(d["planner_step"], "planner_step"),
            add_nodes=tuple(TaskNode.from_dict(n) for n in _items(d["add_nodes"], "add_nodes")),
            terminal=_bool(d.get("terminal", False), "terminal"),
            terminal_node_ids=_str_tuple(d.get("terminal_node_ids", []), "terminal_node_ids"),
            outcome=_str(d.get("outcome", "continue"), "outcome"),
            clarification=_opt_str(d.get("clarification"), "clarification"),
            schema=_str(d.get("schema", PLAN_SCHEMA), "schema"),
        )


@dataclass(frozen=True)
class Observation:
    """Result of running one node."""

    node_id: str
    call_id: str
    status: str
    value: Any = None
    evidence_ids: tuple[str, ...] = ()
    reason: str = ""
    producer: str = ""
    latency_ms: int = 0

    def __post_init__(self) -> None:
        _non_empty(self.node_id, "node_id")
        _non_empty(self.call_id, "call_id")
        if self.status not in STATUSES:
            raise ContractError("invalid_status", f"status must be one of {STATUSES}")
        _check_json(self.value, "value")
        if not isinstance(self.evidence_ids, tuple) or not all(
            isinstance(e, str) for e in self.evidence_ids
        ):
            raise ContractError("wrong_type", "evidence_ids must be a tuple of strings")
        _str(self.reason, "reason")
        if self.status == "done" and self.reason != "":
            raise ContractError("reason_forbidden", "a done observation must have empty reason")
        if self.status != "done" and not self.reason.strip():
            raise ContractError("missing_reason", f"status {self.status} needs a reason")
        _str(self.producer, "producer")
        _int(self.latency_ms, "latency_ms")
        if self.latency_ms < 0:
            raise ContractError("negative_value", "latency_ms must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "call_id": self.call_id,
            "status": self.status,
            "value": copy.deepcopy(self.value),
            "evidence_ids": list(self.evidence_ids),
            "reason": self.reason,
            "producer": self.producer,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, data: object) -> Observation:
        d = _open(data, "Observation", frozenset({"node_id", "call_id", "status"}),
                  frozenset({"value", "evidence_ids", "reason", "producer", "latency_ms"}))
        return cls(
            node_id=_str(d["node_id"], "node_id"),
            call_id=_str(d["call_id"], "call_id"),
            status=_str(d["status"], "status"),
            value=d.get("value"),
            evidence_ids=_str_tuple(d.get("evidence_ids", []), "evidence_ids"),
            reason=_str(d.get("reason", ""), "reason"),
            producer=_str(d.get("producer", ""), "producer"),
            latency_ms=_int(d.get("latency_ms", 0), "latency_ms"),
        )
