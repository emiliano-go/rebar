"""Record writes held back until the turn is over.

A Stage collects what a turn would have written. In the engine process the controller parks one and
puts it in place only for the calls the loop makes (RegistryApiMixin.staged_call), so other writes
are untouched. In the API process `staged()` holds the writes of organs that keep their own files.
A step that is rolled back drops its writes; commit() writes the rest.
"""
from __future__ import annotations

import contextlib
import copy
import threading

_LOCAL = threading.local()


class ChangedUnderneath(RuntimeError):
    """The records moved after a change was staged against them; nothing is written."""


class Stage:
    def __init__(self) -> None:
        self.rows: dict = {}        # tool -> {"version", "before", "rows"}
        self.journal: list = []     # arguments of _journal, written with the records
        self.other: list = []       # (store, key, before, after, commit, discard)
        self.points: list = []

    def save(self, tool: str, old: list, records: list, version) -> None:
        entry = self.rows.get(tool)
        if entry is None:
            entry = self.rows[tool] = {"version": version, "before": copy.deepcopy(old)}
        entry["rows"] = copy.deepcopy(records)

    def read(self, tool: str):
        entry = self.rows.get(tool)
        return None if entry is None else copy.deepcopy(entry["rows"])

    def defer(self, store: str, key: str, before, after, commit, discard) -> None:
        self.other.append((store, key, before, after, commit, discard))

    def savepoint(self) -> int:
        self.points.append((copy.deepcopy(self.rows), len(self.journal), len(self.other)))
        return len(self.points) - 1

    def rollback(self, point: int) -> None:
        rows, journal, other = self.points[point]
        self.rows = copy.deepcopy(rows)
        del self.journal[journal:]
        dropped, self.other = self.other[other:], self.other[:other]
        for entry in reversed(dropped):
            entry[5]()

    def changes(self, point: int) -> list[list]:
        """[store, key, before, after] for everything staged since the savepoint."""
        rows, _, other = self.points[point]
        out = []
        for tool, entry in self.rows.items():
            old = rows[tool]["rows"] if tool in rows else entry["before"]
            a = {str(r.get("id")): r for r in old}
            b = {str(r.get("id")): r for r in entry["rows"]}
            out += [[tool, rid, a.get(rid), b.get(rid)] for rid in sorted(set(a) | set(b))
                    if a.get(rid) != b.get(rid)]
        return out + [list(entry[:4]) for entry in self.other[other:]]

    def commit_other(self) -> None:
        for entry in self.other:
            entry[4]()
        self.other = []

    def discard(self) -> None:
        dropped, self.other = self.other, []
        for entry in reversed(dropped):
            entry[5]()
        self.rows, self.journal = {}, []


def on_commit(label: str, detail, run) -> None:
    """Background work a turn starts (indexing, mirroring): under a stage it starts only when the
    turn is committed, and is dropped with a rolled-back step. Without a stage it starts now."""
    stage = current()
    if stage is None:
        run()
    else:
        stage.defer("effect", label, None, detail, run, lambda: None)


def current() -> Stage | None:
    return getattr(_LOCAL, "stage", None)


@contextlib.contextmanager
def using(stage: Stage | None):
    """`stage` is the one `current()` answers with, for the calls made inside."""
    previous = current()
    _LOCAL.stage = stage
    try:
        yield stage
    finally:
        _LOCAL.stage = previous


@contextlib.contextmanager
def staged():
    previous, stage = current(), Stage()
    _LOCAL.stage = stage
    try:
        yield stage
    finally:
        _LOCAL.stage = previous
