"""Append-only world-state ledger for a multi-turn session.

Entries are never deleted. Invalidating an entity marks its tool-result entries stale and
keeps them in history. Turns never go backwards: every record and invalidation must carry a
turn at or after the latest turn already seen.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from typing import Any

from organ.graph.errors import GraphError

SOURCE_KINDS = ("user", "tool_result", "default")


class LedgerError(GraphError):
    """A ledger operation was rejected. `reason` is a snake_case code."""


def json_value(value: Any, name: str, error: type[GraphError] = LedgerError) -> Any:
    """Return a JSON-native deep copy of `value` (tuples become lists).

    Anything that is not JSON (sets, bytes, non-string keys, NaN, infinity) raises `error`.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise error("not_json", f"{name} contains a non-finite number")
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item, name, error) for item in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise error("not_json", f"{name} has a non-string key")
            out[key] = json_value(item, name, error)
        return out
    raise error("not_json", f"{name} holds a {type(value).__name__}, which is not JSON")


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _check_text(value: object, name: str, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise LedgerError("wrong_type", f"{name} must be a string")
    if not allow_empty and not value.strip():
        raise LedgerError("empty_value", f"{name} must be non-empty")


def _check_turn(turn: object, floor: int) -> None:
    if isinstance(turn, bool) or not isinstance(turn, int):
        raise LedgerError("wrong_type", "turn must be an integer")
    if turn < floor:
        raise LedgerError("turn_backwards",
                          f"turn {turn} is before the latest turn {floor}")


class Ledger:
    """Append-only record of session state. Every read returns deep copies."""

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []
        self._turn = 0

    def record(self, turn: int, key: str, value: Any, source_kind: str, source_ref: str,
               entity: str = "") -> str:
        """Append one entry and return its id ("led_1", "led_2", ...)."""
        _check_turn(turn, self._turn)
        _check_text(key, "key")
        _check_text(entity, "entity", allow_empty=True)
        _check_text(source_ref, "source_ref")
        if source_kind not in SOURCE_KINDS:
            raise LedgerError("unknown_source", f"source_kind must be one of {SOURCE_KINDS}")
        stored = json_value(value, "value")
        entry_id = f"led_{len(self._entries) + 1}"
        self._entries.append({
            "id": entry_id,
            "turn": turn,
            "key": key,
            "entity": entity,
            "value": stored,
            "source_kind": source_kind,
            "source_ref": source_ref,
            "stale": False,
            "stale_turn": None,
            "stale_reason": None,
        })
        self._turn = turn
        return entry_id

    def invalidate(self, entity: str, turn: int, reason: str) -> int:
        """Mark live tool-result entries of `entity` stale. Returns how many were marked."""
        _check_turn(turn, self._turn)
        _check_text(entity, "entity")
        _check_text(reason, "reason")
        marked = 0
        for entry in self._entries:
            if (entry["entity"] == entity and entry["source_kind"] == "tool_result"
                    and not entry["stale"]):
                entry["stale"] = True
                entry["stale_turn"] = turn
                entry["stale_reason"] = reason
                marked += 1
        self._turn = turn
        return marked

    def current(self, key: str, entity: str = "") -> dict[str, Any] | None:
        """Latest non-stale entry for (key, entity), or None.

        Raises LedgerError("conflict") if the (key, entity) pair is conflicted.
        """
        _check_text(key, "key")
        _check_text(entity, "entity", allow_empty=True)
        if self._conflicted(key, entity):
            raise LedgerError("conflict", f"{key!r} for {entity!r} has conflicting values")
        live = self._live(key, entity)
        return copy.deepcopy(live[-1]) if live else None

    def history(self, key: str, entity: str = "") -> list[dict[str, Any]]:
        """Every entry for (key, entity), stale ones included, oldest first."""
        _check_text(key, "key")
        _check_text(entity, "entity", allow_empty=True)
        return [copy.deepcopy(e) for e in self._entries
                if e["key"] == key and e["entity"] == entity]

    def conflicts(self) -> list[tuple[str, str]]:
        """Sorted (key, entity) pairs where the latest live turn disagrees with itself.

        Two entries conflict when they come from the same turn, hold different values, and
        come from different sources (different source_kind or source_ref).
        """
        pairs = {(e["key"], e["entity"]) for e in self._entries}
        return sorted(pair for pair in pairs if self._conflicted(*pair))

    def candidates(self, predicate: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
        """Live entries for which `predicate(copy)` is True, newest first."""
        found: list[dict[str, Any]] = []
        for entry in reversed(self._entries):
            if entry["stale"]:
                continue
            verdict = predicate(copy.deepcopy(entry))
            if not isinstance(verdict, bool):
                raise LedgerError("wrong_type", "predicate must return a bool")
            if verdict:
                found.append(copy.deepcopy(entry))
        return found

    def _live(self, key: str, entity: str) -> list[dict[str, Any]]:
        return [e for e in self._entries
                if e["key"] == key and e["entity"] == entity and not e["stale"]]

    def _conflicted(self, key: str, entity: str) -> bool:
        live = self._live(key, entity)
        # Only the latest turn can conflict: a newer observation settles an older dispute.
        live = [e for e in live if e["turn"] == live[-1]["turn"]]
        for i, first in enumerate(live):
            for second in live[i + 1:]:
                if ((first["source_kind"], first["source_ref"])
                        != (second["source_kind"], second["source_ref"])
                        and _canon(first["value"]) != _canon(second["value"])):
                    return True
        return False
