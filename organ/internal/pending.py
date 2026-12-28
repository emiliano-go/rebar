"""Pending tool calls: operations whose required top-level arguments are not all known yet.

A pending call is opened with the operation's parameter schema and the arguments already
known. Missing required arguments are supplied one at a time, each validated against its
property schema. Once nothing is missing the full argument dict can be read with `ready`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.schema import check_schema, validate
from organ.internal.ledger import json_value


class PendingError(GraphError):
    """A pending-call operation was rejected. `reason` is a snake_case code."""


@dataclass
class _Call:
    operation: str
    parameters: dict[str, Any]
    arguments: dict[str, Any] = field(default_factory=dict)
    state: str = "open"


def _check_turn(turn: object, floor: int) -> None:
    if isinstance(turn, bool) or not isinstance(turn, int):
        raise PendingError("wrong_type", "turn must be an integer")
    if turn < floor:
        raise PendingError("turn_backwards", f"turn {turn} is before the latest turn {floor}")


def _object_schema(parameters: object) -> dict[str, Any]:
    """Check a parameter schema is a top-level object whose required names are typed."""
    check_schema(parameters)  # raises SchemaError for anything outside the supported subset
    assert isinstance(parameters, dict)
    if parameters.get("type") != "object":
        raise PendingError("invalid_schema", "parameters must be an object schema")
    props = parameters.get("properties", {})
    for name in parameters.get("required", []):
        if name not in props:
            raise PendingError("invalid_schema", f"required {name!r} is not a property")
        if "type" not in props[name]:
            raise PendingError("invalid_schema", f"required {name!r} has no type")
    return parameters


def _property(schema: dict[str, Any], name: object) -> dict[str, Any]:
    if not isinstance(name, str):
        raise PendingError("wrong_type", "argument name must be a string")
    props = schema.get("properties", {})
    if name not in props:
        raise PendingError("unknown_argument", f"{name!r} is not a parameter of this operation")
    return props[name]


def _missing(schema: dict[str, Any], arguments: dict[str, Any]) -> tuple[str, ...]:
    return tuple(name for name in schema.get("required", []) if name not in arguments)


def _checked_value(name: str, value: Any, prop: dict[str, Any]) -> Any:
    """JSON-normalize `value`, then validate it against `prop`. SchemaError propagates."""
    stored = json_value(value, name, PendingError)
    validate(stored, prop)
    return stored


class PendingCalls:
    """Tracks calls waiting on arguments. Turns never go backwards across the instance."""

    def __init__(self) -> None:
        self._calls: dict[str, _Call] = {}
        self._seq = 0
        self._turn = 0

    def open(self, operation: str, parameters: dict[str, Any], known_args: dict[str, Any],
             turn: int) -> str:
        """Open a pending call and return its id ("pend_1", ...).

        Raises PendingError("nothing_missing") if every required argument is already known.
        """
        if not isinstance(operation, str) or not operation.strip():
            raise PendingError("empty_value", "operation must be a non-empty string")
        _check_turn(turn, self._turn)
        schema = _object_schema(parameters)
        if not isinstance(known_args, dict):
            raise PendingError("wrong_type", "known_args must be an object")
        arguments: dict[str, Any] = {}
        for name, value in known_args.items():
            prop = _property(schema, name)
            arguments[name] = _checked_value(name, value, prop)
        if not _missing(schema, arguments):
            raise PendingError("nothing_missing", "no required argument is missing")
        self._seq += 1
        pid = f"pend_{self._seq}"
        self._calls[pid] = _Call(operation=operation, parameters=copy.deepcopy(schema),
                                 arguments=arguments)
        self._turn = turn
        return pid

    def missing(self, pid: str) -> tuple[tuple[str, str], ...]:
        """(name, schema type) for each required argument still unknown, in schema order."""
        call = self._open_call(pid)
        props = call.parameters.get("properties", {})
        return tuple((name, props[name]["type"]) for name in _missing(call.parameters,
                                                                     call.arguments))

    def supply(self, pid: str, name: str, value: Any, turn: int) -> None:
        """Fill one parameter. Nothing changes if the value is rejected.

        Raises SchemaError (from validation), or PendingError for unknown names, names that
        are already filled, backwards turns, and non-JSON values.
        """
        call = self._open_call(pid)
        prop = _property(call.parameters, name)
        if name in call.arguments:
            raise PendingError("already_filled", f"{name!r} is already filled")
        _check_turn(turn, self._turn)
        checked = _checked_value(name, value, prop)
        call.arguments[name] = checked
        self._turn = turn

    def ready(self, pid: str) -> dict[str, Any] | None:
        """Full argument dict if nothing is missing, else None."""
        call = self._open_call(pid)
        if _missing(call.parameters, call.arguments):
            return None
        return copy.deepcopy(call.arguments)

    def question(self, pid: str) -> dict[str, Any]:
        """Structured description of what is still missing. No prose beyond schema text."""
        call = self._open_call(pid)
        props = call.parameters.get("properties", {})
        return {
            "operation": call.operation,
            "missing": [
                {"name": name, "type": props[name]["type"],
                 "description": props[name].get("description", "")}
                for name in _missing(call.parameters, call.arguments)
            ],
        }

    def close(self, pid: str) -> None:
        """Mark the call as completed. Further use of `pid` raises."""
        self._open_call(pid).state = "closed"

    def cancel(self, pid: str) -> None:
        """Abandon the call. Further use of `pid` raises."""
        self._open_call(pid).state = "cancelled"

    def _open_call(self, pid: str) -> _Call:
        if pid not in self._calls:
            raise PendingError("unknown_pending", f"no pending call {pid!r}")
        call = self._calls[pid]
        if call.state != "open":
            raise PendingError("closed", f"pending call {pid!r} is {call.state}")
        return call
