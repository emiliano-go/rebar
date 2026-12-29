"""Tests for organ.graph.trace, the executor/turn instrumentation and scripts/trace_view.py.

Tracing is off unless a test builds an enabled TraceLog itself; nothing here reads
the environment except the explicit from_env checks.
"""

import importlib.util
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

from organ.graph import trace as trace_mod
from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.memory_turn import MemoryTurn
from organ.graph.store import EvidenceStore
from organ.graph.trace import MAX_ITEMS, MAX_STRING, NULL_TURN, TraceLog
from organ.internal.fact_recall import Reading, StatementStore

ROOT = Path(__file__).resolve().parent.parent


def _lines(directory: Path) -> list[dict]:
    out = []
    for path in sorted(directory.glob("graph-trace-*.jsonl")):
        out.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return out


def _clock(*times):
    values = list(times)

    def tick():
        return values.pop(0) if len(values) > 1 else values[0]
    return tick


def test_disabled_log_writes_nothing_and_turns_are_noops(tmp_path):
    log = TraceLog(None)
    assert not log.enabled
    turn = log.turn("t1", route="x")
    turn.decision("o", "what", 1, candidates=[1, 2], reason="r", scores={"a": 1}, ms=2.0)
    turn.graph({}, [], [])
    turn.event("o", "e", k=1)
    turn.close("done", "answer")
    turn.close("again")  # closing a disabled turn is still allowed
    assert not list(tmp_path.iterdir())
    assert not NULL_TURN.enabled
    NULL_TURN.decision("o", "w", None)


def test_from_env_needs_the_part_switched_on_and_a_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("REBAR_OBSERVE", raising=False)
    monkeypatch.setenv("REBAR_OBSERVE_DIR", str(tmp_path))
    assert not TraceLog.from_env().enabled          # info does not write the graph trace
    monkeypatch.setenv("REBAR_OBSERVE", "info,graph=trace")
    assert TraceLog.from_env().directory == tmp_path
    monkeypatch.delenv("REBAR_OBSERVE_DIR")
    assert not TraceLog.from_env().enabled


def test_each_record_type_is_one_json_line_with_turn_and_ts(tmp_path):
    log = TraceLog(tmp_path, clock=_clock(1_800_000_000.0))
    turn = log.turn("turn-a", route="memory")
    turn.decision("retriever", "select_tools", ["a"], candidates=["a", "b"], reason="top",
                  scores={"a": 0.5}, ms=1.23456)
    turn.graph({"id": "t1"}, [{"node_id": "n1", "status": "done"}],
               [{"id": "ev1", "value": "x"}])
    turn.event("executor", "halt", node="n1", reason="dependency_not_done")
    turn.close("answered", "ok")
    records = _lines(tmp_path)
    assert [r["type"] for r in records] == ["turn_start", "decision", "graph", "event",
                                            "turn_end"]
    assert all(r["turn"] == "turn-a" and isinstance(r["ts"], float) for r in records)
    assert records[0]["meta"] == {"route": "memory"}
    assert records[1]["ms"] == 1.235 and records[1]["scores"] == {"a": 0.5}
    assert records[2]["observations"][0]["status"] == "done"
    assert records[3]["data"] == {"node": "n1", "reason": "dependency_not_done"}
    assert records[4] == {"ts": records[4]["ts"], "turn": "turn-a", "type": "turn_end",
                          "outcome": "answered", "answer": "ok"}


def test_one_file_per_utc_day(tmp_path):
    day1 = datetime(2026, 12, 27, 23, 59, tzinfo=timezone.utc).timestamp()
    day2 = datetime(2026, 12, 28, 0, 1, tzinfo=timezone.utc).timestamp()
    log = TraceLog(tmp_path, clock=_clock(day1, day2))
    turn = log.turn("t")
    turn.close("x")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "graph-trace-2026-12-27.jsonl", "graph-trace-2026-12-28.jsonl"]


def test_secrets_are_redacted_by_shape_and_by_key(tmp_path):
    log = TraceLog(tmp_path)
    turn = log.turn("t", password="hunter22", note="my key is sk-abcdefghijklmnop123")
    turn.decision("o", "w", {"api_key": "plain", "nested": ["AKIA0123456789ABCDEF"]},
                  reason="Bearer abcdefghijklmnopqrstuvwx leaked")
    text = (tmp_path / next(p.name for p in tmp_path.iterdir())).read_text()
    for secret in ("hunter22", "sk-abcdefghijklmnop123", "AKIA0123456789ABCDEF",
                   "abcdefghijklmnopqrstuvwx", '"plain"'):
        assert secret not in text
    assert "[redacted]" in text


def test_long_strings_and_large_containers_are_truncated_and_marked(tmp_path):
    log = TraceLog(tmp_path)
    turn = log.turn("t")
    turn.event("o", "e", text="x" * (MAX_STRING + 50), items=list(range(MAX_ITEMS + 7)))
    data = _lines(tmp_path)[-1]["data"]
    assert data["text"].endswith("...[truncated 50 chars]")
    assert len(data["text"]) < MAX_STRING + 40
    assert data["items"][-1] == "[truncated 7 items]"
    assert len(data["items"]) == MAX_ITEMS + 1


def test_depth_is_bounded(tmp_path):
    nested: object = "leaf"
    for _ in range(trace_mod.MAX_DEPTH + 3):
        nested = {"k": nested}
    TraceLog(tmp_path).turn("t").event("o", "deep", value=nested)
    assert "max depth" in (tmp_path / next(p.name for p in tmp_path.iterdir())).read_text()


def test_oversized_record_is_replaced_by_a_marked_preview(tmp_path):
    TraceLog(tmp_path).turn("t").event("o", "big", blob=[["y" * 400] * 50] * 50)
    record = _lines(tmp_path)[-1]
    assert record["type"] == "event" and "truncated" in record and "preview" in record


def test_failing_write_raises_instead_of_dropping(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    with pytest.raises(OSError):  # the directory cannot be created under a plain file
        TraceLog(blocker).turn("t")


def test_closed_turn_rejects_records_and_second_close_is_harmless(tmp_path):
    turn = TraceLog(tmp_path).turn("t")
    turn.close("done")
    turn.close("done again")
    with pytest.raises(RuntimeError):
        turn.decision("o", "w", 1)
    assert [r["type"] for r in _lines(tmp_path)] == ["turn_start", "turn_end"]


def test_concurrent_writers_produce_whole_lines(tmp_path):
    turn = TraceLog(tmp_path).turn("t")

    def worker(n):
        for i in range(200):
            turn.event("o", "e", worker=n, i=i, pad="z" * 200)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    records = _lines(tmp_path)
    assert len([r for r in records if r["type"] == "event"]) == 8 * 200


def _lookup_catalogue(sink):
    def lookup(args):
        sink.append(args)
        return OrganResult("done", value={"x": 1},
                           evidence=(("text", "hello", {"uri": "u:1"}),))

    return Catalogue([Operation("lookup", {"type": "object", "properties": {}}, "read",
                                lookup, "test")])


def test_executor_records_validation_calls_results_and_graph(tmp_path):
    turn = TraceLog(tmp_path).turn("t")
    store = EvidenceStore()
    executor = Executor(_lookup_catalogue([]), store, trace=turn)
    node = TaskNode("n1", "lookup", {}, access="read")
    observations = executor.execute(PlanDelta("t1", 0, (node,)))
    assert observations[0].status == "done"
    types = [(r["type"], r.get("name") or r.get("organ")) for r in _lines(tmp_path)[1:]]
    assert ("event", "validated") in types and ("event", "call") in types
    assert ("event", "node") in types
    graph = [r for r in _lines(tmp_path) if r["type"] == "graph"][0]
    assert graph["observations"][0]["node_id"] == "n1"
    assert graph["evidence"][0]["value"] == "hello"


def test_executor_records_rejections_then_raises(tmp_path):
    turn = TraceLog(tmp_path).turn("t")
    executor = Executor(_lookup_catalogue([]), EvidenceStore(), trace=turn)
    bad = TaskNode("n1", "missing_op", {}, access="read")
    with pytest.raises(GraphError):
        executor.execute(PlanDelta("t1", 0, (bad,)))
    rejected = [r for r in _lines(tmp_path) if r.get("name") == "rejected"]
    assert rejected and rejected[0]["data"]["reason"] == "unknown_operation"


def test_executor_without_trace_is_unchanged(tmp_path):
    sink: list = []
    executor = Executor(_lookup_catalogue(sink), EvidenceStore())
    executor.execute(PlanDelta("t1", 0, (TaskNode("n1", "lookup", {}, access="read"),)))
    assert sink == [{}] and not list(tmp_path.iterdir())


def test_memory_turn_routes_are_recorded(tmp_path):
    def reader(table):
        def read(question, contexts):
            return [Reading(table[(question, c)], 9.0) if (question, c) in table else None
                    for c in contexts]
        return read

    table = {("whats my dogs name", "my dog is called Biscuit"): "Biscuit"}
    r = reader(table)
    memory = MemoryTurn(StatementStore(primary=r, secondary=r))
    log = TraceLog(tmp_path)
    turn = log.turn("m1")
    memory.handle("my dog is called Biscuit, remember that", trace=turn)
    memory.handle("whats my dogs name", trace=turn)
    memory.handle("hello there", trace=turn)
    turn.close("done")
    routes = [r for r in _lines(tmp_path)
              if r["type"] == "decision" and r["what"] == "route"]
    assert [r["chosen"] for r in routes] == ["save_statement", "ask_memory", "not_ours"]
    assert all(r["candidates"] == list(["resolve_correction", "propose_correction",
                                        "list_memory", "save_statement", "ask_memory",
                                        "not_ours"]) for r in routes)
    graphs = [r for r in _lines(tmp_path) if r["type"] == "graph"]
    assert [g["observations"][0]["status"] for g in graphs] == ["done", "done"]


def _load_trace_view():
    spec = importlib.util.spec_from_file_location("trace_view", ROOT / "scripts" / "trace_view.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trace_view_prints_tree_mermaid_and_counts(tmp_path, capsys):
    view = _load_trace_view()
    turn = TraceLog(tmp_path).turn("abc", path="/v1/chat/completions")
    turn.decision("api_dispatch", "engine", "class_path", candidates=["graph", "class_path"],
                  reason="plain chat")
    turn.graph({"add_nodes": [
        {"id": "n1", "operation": "memory_ask", "depends_on": [], "inputs": {}},
        {"id": "n2", "operation": "memory_list", "depends_on": ["n1"],
         "inputs": {"text": {"node_id": "n1", "path": ["value", "answer"]}}},
    ]}, [{"node_id": "n1", "status": "done", "reason": ""},
         {"node_id": "n2", "status": "blocked", "reason": "dependency_not_done"}], [])
    turn.close("fallthrough_class")
    assert view.main([str(tmp_path), "--turn", "abc", "--mermaid"]) == 0
    out = capsys.readouterr().out
    assert '[api_dispatch] engine -> "class_path"' in out
    assert "outcome=fallthrough_class" in out
    assert "flowchart TD" in out
    assert "n_n1 --> n_n2" in out
    assert 'n_n1 -. "text = value.answer" .-> n_n2' in out
    assert "dependency_not_done" in out
    assert view.main([str(tmp_path), "--counts"]) == 0
    counts = capsys.readouterr().out
    assert "total=1" in counts and "fallthrough_class=1" in counts


def test_trace_view_reports_unknown_turn(tmp_path, capsys):
    view = _load_trace_view()
    TraceLog(tmp_path).turn("abc").close("x")
    assert view.main([str(tmp_path), "--turn", "nope"]) == 1
    assert "no records" in capsys.readouterr().err


def test_serving_gates_record_skips_when_off(tmp_path, monkeypatch):
    from tool_system import api_graph_memory, api_graph_schedule

    monkeypatch.setenv("REBAR_GRAPH_MEMORY", "0")
    monkeypatch.setenv("REBAR_GRAPH_SCHEDULE", "0")
    turn = TraceLog(tmp_path).turn("gates")
    assert api_graph_memory.handle("my dog is Biscuit", str(tmp_path), "u", trace=turn) is None
    assert api_graph_schedule.handle("remind me at 5", None, "u", False, trace=turn) is None
    turn.close("fallthrough_class")
    gates = [r for r in _lines(tmp_path) if r.get("what") in (None, "gate")
             and r["type"] == "decision"]
    assert [(g["organ"], g["chosen"]) for g in gates] == [
        ("api_graph_memory", "skip"), ("api_graph_schedule", "skip")]
