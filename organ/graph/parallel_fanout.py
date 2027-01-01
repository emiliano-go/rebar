# Proven in proofs/RebarWriter.lean
"""Deterministic parallel fan-out for read-only organs into TurnGraph."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from typing import Any

from organ.graph.turn_graph import TurnGraph

logger = logging.getLogger(__name__)

_OK_STATUSES = frozenset({"ok", "done", "success", "evidence"})
_MISS_STATUSES = frozenset({"miss", "error", "failed", "fail"})


@dataclass(frozen=True)
class ReadOnlyOrganTask:
    """A single read-only organ invocation to run during parallel fan-out."""

    name: str
    fn: Callable[[], tuple[str, Any]]


@dataclass(frozen=True)
class _OrganOutcome:
    name: str
    kind: str
    data: dict[str, Any]
    reason: str = ""


def _normalize_payload(name: str, status: str, payload: Any) -> _OrganOutcome:
    status_norm = str(status).strip().lower()
    if status_norm in _MISS_STATUSES:
        kind = "miss"
        data_status = "miss"
    elif status_norm == "value":
        kind = "value"
        data_status = "done"
    elif status_norm in _OK_STATUSES:
        kind = "evidence"
        data_status = "done"
    else:
        kind = "evidence"
        data_status = status_norm or "done"

    if isinstance(payload, dict):
        data = dict(payload)
    else:
        data = {"value": payload}

    data.setdefault("organ", name)
    data.setdefault("status", data_status)
    return _OrganOutcome(name=name, kind=kind, data=data)


def _execute_task(task: ReadOnlyOrganTask) -> _OrganOutcome:
    try:
        status, payload = task.fn()
    except Exception as exc:
        logger.exception("Read-only organ %r failed during parallel fan-out", task.name)
        return _OrganOutcome(
            name=task.name,
            kind="miss",
            data={
                "organ": task.name,
                "status": "miss",
                "error": f"{type(exc).__name__}: {exc}",
            },
            reason=f"organ {task.name} raised {type(exc).__name__}",
        )
    return _normalize_payload(task.name, status, payload)


def run_parallel_readonly(
    tasks: Sequence[ReadOnlyOrganTask],
    graph: TurnGraph,
    *,
    max_workers: int = 4,
    for_: str = "",
    move: str = "parallel_fanout",
) -> list[str]:
    """Run read-only organ tasks concurrently and commit results in input order.

    All callables execute concurrently on a ThreadPoolExecutor, while commits to
    ``graph`` happen on the caller thread in exact input declaration order so
    TurnGraph's append-only commit log is deterministic regardless of thread
    completion order. Exceptions from any organ are logged and committed as
    ``miss`` nodes without blocking healthy organs.
    """
    task_list = list(tasks)
    if not task_list:
        return []

    worker_count = max(1, min(int(max_workers), len(task_list)))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_execute_task, task) for task in task_list]
        outcomes = [future.result() for future in futures]

    node_ids: list[str] = []
    for outcome in outcomes:
        node_id = graph.add(
            outcome.kind,
            outcome.data,
            move,
            for_=for_,
            reason=outcome.reason,
        )
        node_ids.append(node_id)
    return node_ids
