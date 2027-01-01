"""Tests for deterministic parallel read-only organ fan-out."""
from __future__ import annotations

import logging
import threading
import time

from organ.graph.parallel_fanout import ReadOnlyOrganTask, run_parallel_readonly
from organ.graph.turn_graph import TurnGraph


def test_parallel_fanout_wall_clock_is_max_not_sum() -> None:
    graph = TurnGraph()
    req_id = graph.request("check four read-only organs")

    def make_slow_organ(idx: int):
        def _run() -> tuple[str, dict]:
            time.sleep(0.05)
            return ("evidence", {"value": f"res-{idx}"})

        return _run

    tasks = [ReadOnlyOrganTask(name=f"organ_{i}", fn=make_slow_organ(i)) for i in range(4)]

    start = time.perf_counter()
    node_ids = run_parallel_readonly(tasks, graph, max_workers=4, for_=req_id)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(node_ids) == 4
    assert elapsed_ms < 130.0, f"Expected parallel execution <130ms, took {elapsed_ms:.1f}ms"


def test_parallel_fanout_commit_order_is_deterministic() -> None:
    graph = TurnGraph()
    req_id = graph.request("deterministic ordering check")
    finish_order: list[str] = []
    lock = threading.Lock()

    delays = [("first", 0.06), ("second", 0.04), ("third", 0.02), ("fourth", 0.0)]

    def make_task(name: str, delay: float) -> ReadOnlyOrganTask:
        def _run() -> tuple[str, dict]:
            if delay > 0:
                time.sleep(delay)
            with lock:
                finish_order.append(name)
            return ("evidence", {"value": f"payload-{name}"})

        return ReadOnlyOrganTask(name=name, fn=_run)

    tasks = [make_task(name, delay) for name, delay in delays]
    node_ids = run_parallel_readonly(tasks, graph, max_workers=4, for_=req_id)

    # Later tasks finished before earlier ones.
    assert finish_order[0] == "fourth"
    assert finish_order[-1] == "first"

    # TurnGraph commits are strictly in input declaration order.
    nodes = graph.nodes()
    committed_organs = [nodes[nid]["data"]["organ"] for nid in node_ids]
    assert committed_organs == ["first", "second", "third", "fourth"]

    # Commit log order matches input declaration order as well.
    fanout_commits = [c for c in graph.commits if c["move"] == "parallel_fanout"]
    assert [c["ops"][0][1]["data"]["organ"] for c in fanout_commits] == [
        "first",
        "second",
        "third",
        "fourth",
    ]


def test_parallel_fanout_failing_organ_commits_miss_while_healthy_commit_evidence(caplog) -> None:
    graph = TurnGraph()
    req_id = graph.request("fault isolation check")

    def healthy_a() -> tuple[str, dict]:
        return ("evidence", {"value": "ok-a"})

    def failing_b() -> tuple[str, dict]:
        raise RuntimeError("boom-organ-b")

    def healthy_c() -> tuple[str, str]:
        return ("ok", "ok-c")

    tasks = [
        ReadOnlyOrganTask(name="organ_a", fn=healthy_a),
        ReadOnlyOrganTask(name="organ_b", fn=failing_b),
        ReadOnlyOrganTask(name="organ_c", fn=healthy_c),
    ]

    with caplog.at_level(logging.ERROR):
        node_ids = run_parallel_readonly(tasks, graph, max_workers=3, for_=req_id)

    nodes = graph.nodes()
    assert [nodes[nid]["data"]["organ"] for nid in node_ids] == ["organ_a", "organ_b", "organ_c"]
    assert [nodes[nid]["kind"] for nid in node_ids] == ["evidence", "miss", "evidence"]
    assert "RuntimeError: boom-organ-b" in nodes[node_ids[1]]["data"]["error"]
    assert any("organ_b" in rec.message for rec in caplog.records)
