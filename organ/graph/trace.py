"""Append-only JSONL trace of graph turns: every decision, graph delta, event and outcome.

Enabled by REBAR_OBSERVE=info,graph=trace with REBAR_OBSERVE_DIR set (core_py.observe). One file per UTC day:
``<dir>/graph-trace-YYYY-MM-DD.jsonl``, one JSON object per line, flushed per record.

Record types (every record carries ``turn`` and ``ts``):
  turn_start  turn_id plus the caller's metadata
  decision    organ, what, chosen, candidates, reason, scores, ms
  graph       delta, observations, evidence
  event       organ, name, data
  turn_end    outcome, answer

Secrets are redacted with the shared credential patterns (core_py.shared). Strings are
truncated to MAX_STRING chars, containers to MAX_ITEMS entries and depth to MAX_DEPTH,
each marked in place. A write that fails raises: nothing is dropped silently.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core_py import observe
from core_py.scrub import MAX_DEPTH, MAX_ITEMS, MAX_RECORD, MAX_STRING, REDACTED
from core_py.scrub import scrub as _scrub

class TraceLog:
    """Writes trace records under ``directory``. ``directory=None`` disables tracing."""

    def __init__(self, directory: str | os.PathLike[str] | None,
                 clock: Callable[[], float] = time.time) -> None:
        self._dir = None if directory in (None, "") else Path(directory)
        self._clock = clock
        self._lock = threading.Lock()
        self._counter = 0

    @classmethod
    def from_env(cls) -> TraceLog:
        return cls(observe.directory() if observe.enabled("trace", "graph") else None)

    @property
    def enabled(self) -> bool:
        return self._dir is not None

    @property
    def directory(self) -> Path | None:
        return self._dir

    def turn(self, turn_id: str, **meta: Any) -> TurnTrace:
        """Open a turn. Writes a ``turn_start`` record when enabled."""
        turn = TurnTrace(self, str(turn_id))
        if self.enabled:
            from organ.graph import calltrace
            calltrace.set_turn(turn.turn_id)
            turn._write("turn_start", meta=_scrub(meta))
        return turn

    def _path_for(self, ts: float) -> Path:
        day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
        assert self._dir is not None
        return self._dir / f"graph-trace-{day}.jsonl"

    def _append(self, record: dict[str, Any]) -> None:
        """Write one line. Raises OSError on failure; never drops silently."""
        assert self._dir is not None
        ts = float(record["ts"])
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(line.encode("utf-8")) > MAX_RECORD:
            small = {k: record[k] for k in ("ts", "turn", "type") if k in record}
            small["truncated"] = f"record was {len(line)} chars; limit {MAX_RECORD}"
            small["preview"] = line[:MAX_RECORD // 4]
            line = json.dumps(small, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            with open(self._path_for(ts), "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()


class TurnTrace:
    """One turn's records. Methods are no-ops when the owning TraceLog is disabled."""

    def __init__(self, log: TraceLog, turn_id: str) -> None:
        self._log = log
        self.turn_id = turn_id
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self._log.enabled

    def _write(self, kind: str, **fields: Any) -> None:
        if not self._log.enabled:
            return
        if self._closed:
            raise RuntimeError(f"turn {self.turn_id!r} is closed; {kind} record rejected")
        record: dict[str, Any] = {"ts": self._log._clock(), "turn": self.turn_id, "type": kind}
        for key, value in fields.items():
            record[key] = _scrub(value)
        self._log._append(record)

    def decision(self, organ: str, what: str, chosen: Any, candidates: Any = None,
                 reason: str = "", scores: Any = None, ms: float | None = None) -> None:
        """Record one choice made by ``organ``: what was decided, what was chosen and why."""
        self._write("decision", organ=organ, what=what, chosen=chosen,
                    candidates=candidates, reason=reason, scores=scores,
                    ms=None if ms is None else round(float(ms), 3))

    def graph(self, delta: dict, observations: list[dict], evidence: list[dict]) -> None:
        """Record one executed plan delta with its observations and evidence."""
        self._write("graph", delta=delta, observations=observations, evidence=evidence)

    def event(self, organ: str, name: str, **data: Any) -> None:
        """Record a named occurrence (validation, rejection, block, call, result, route)."""
        self._write("event", organ=organ, name=name, data=data)

    def close(self, outcome: str, answer: str | None = None) -> None:
        """Record the turn's outcome. Closing twice is a no-op; later records raise."""
        if self._closed:
            return
        self._write("turn_end", outcome=outcome, answer=answer)
        self._closed = True


#: A disabled turn: every method is a no-op. Used when a caller passes no trace.
NULL_TURN = TraceLog(None).turn("")
