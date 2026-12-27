"""Records executor runs as JSONL and replays the recorded organ calls without invoking organs."""

from __future__ import annotations

import collections
import json
from collections.abc import Callable
from typing import Any

from organ.graph.errors import GraphError, ReplayMiss
from organ.graph.executor import Catalogue, Operation, OrganResult, canonical_json, json_copy
from organ.graph.trace import NULL_TURN, TurnTrace

CALL_OUTCOMES = ("result", "raised", "invalid")
RECORD_KEYS = frozenset({"delta", "calls", "observations"})


class _InvalidReplay:
    """Stands in for a recorded organ return that the executor rejects as invalid."""


class _ReplayedException(RuntimeError):
    """Stands in for a recorded organ exception."""


class Journal:
    """One record per execute call: the delta, every invoked organ call, and the observations."""

    def __init__(self, records: list[dict[str, Any]] | None = None, *,
                 trace: TurnTrace | None = None) -> None:
        self._records: list[dict[str, Any]] = list(records or [])
        self._trace = trace or NULL_TURN

    @property
    def records(self) -> list[dict[str, Any]]:
        return json_copy(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def record(self, delta: dict[str, Any], calls: list[dict[str, Any]],
               observations: list[dict[str, Any]]) -> None:
        """Append one execute call. Values are stored in JSON-native form."""
        self._records.append(json_copy({"delta": delta, "calls": calls,
                                        "observations": observations}))
        self._trace.event("journal", "record", calls=len(calls),
                          observations=len(observations), records=len(self._records))

    def to_jsonl(self) -> str:
        return "".join(canonical_json(record) + "\n" for record in self._records)

    @classmethod
    def from_jsonl(cls, text: str) -> Journal:
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GraphError("invalid_journal", f"line {lineno}: {exc.msg}") from exc
            if not isinstance(record, dict) or set(record) != RECORD_KEYS:
                raise GraphError("invalid_journal", f"line {lineno}: malformed record")
            for call in record["calls"]:
                if not isinstance(call, dict) or call.get("outcome") not in CALL_OUTCOMES:
                    raise GraphError("invalid_journal", f"line {lineno}: malformed call")
            records.append(record)
        return cls(records)


def _replayer(name: str, queues: dict[tuple[str, str], collections.deque[dict[str, Any]]],
              trace: TurnTrace = NULL_TURN) -> Callable[[dict[str, Any]], Any]:
    def invoke(arguments: dict[str, Any]) -> Any:
        queue = queues.get((name, canonical_json(arguments)))
        if not queue:
            trace.event("journal", "replay_miss", operation=name)
            raise ReplayMiss("replay_miss", f"no recorded call for operation {name!r} "
                                            f"with these arguments")
        call = queue.popleft()
        outcome = call["outcome"]
        if outcome == "raised":
            raise _ReplayedException(f"replayed exception from {name!r}")
        if outcome == "invalid":
            return _InvalidReplay()
        result = call["result"]
        return OrganResult(
            status=result["status"],
            value=result["value"],
            reason=result["reason"],
            evidence=tuple((kind, value, source) for kind, value, source in result["evidence"]),
            transient=result["transient"],
        )
    return invoke


def replay_catalogue(journal: Journal, catalogue: Catalogue) -> Catalogue:
    """Catalogue with the same operations, answering from the journal in recorded order.

    Each recorded call is consumed once, so the returned catalogue serves one replay.
    A call with no recorded answer raises GraphError("replay_miss").
    """
    queues: dict[tuple[str, str], collections.deque[dict[str, Any]]] = {}
    for record in journal.records:
        for call in record["calls"]:
            key = (call["operation"], canonical_json(call["arguments"]))
            queues.setdefault(key, collections.deque()).append(call)
    operations = [
        Operation(name=op.name, parameters=op.parameters, access=op.access,
                  invoke=_replayer(op.name, queues, journal._trace), producer=op.producer)
        for op in catalogue.operations()
    ]
    return Catalogue(operations)
