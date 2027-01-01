"""Tests for organ.graph.bug_hunter."""
from __future__ import annotations

from pathlib import Path

from organ.graph.bug_hunter import StackFrame, localize_suspects, parse_stack_trace
from organ.graph.code_engram import CodeEngram
from organ.graph.turn_graph import TurnGraph


def test_parse_python_traceback() -> None:
    trace = """Traceback (most recent call last):
  File "app/main.py", line 12, in run_pipeline
    return compute_total(items)
  File "app/calc.py", line 42, in compute_total
    return divide(total, count)
ZeroDivisionError: division by zero
"""
    frames = parse_stack_trace(trace)
    assert frames == [
        StackFrame(language="python", file="app/main.py", lineno=12, symbol="run_pipeline"),
        StackFrame(language="python", file="app/calc.py", lineno=42, symbol="compute_total"),
    ]


def test_parse_rust_backtrace() -> None:
    trace = """thread 'main' panicked at 'index out of bounds'
stack backtrace:
   0: my_crate::engine::eval_step
             at src/lib.rs:42:9
   1: my_crate::main
             at src/main.rs:10:5
   2: at src/bare.rs:7:1
"""
    frames = parse_stack_trace(trace)
    assert frames == [
        StackFrame(language="rust", file="src/lib.rs", lineno=42, symbol="my_crate::engine::eval_step"),
        StackFrame(language="rust", file="src/main.rs", lineno=10, symbol="my_crate::main"),
        StackFrame(language="rust", file="src/bare.rs", lineno=7, symbol=""),
    ]


def test_parse_js_ts_stack_trace() -> None:
    trace = """TypeError: Cannot read properties of undefined
    at parsePayload (src/parser.ts:10:5)
    at async handleRequest (src/server.js:88:12)
    at src/entry.ts:3:1
"""
    frames = parse_stack_trace(trace)
    assert frames == [
        StackFrame(language="typescript", file="src/parser.ts", lineno=10, symbol="parsePayload"),
        StackFrame(language="javascript", file="src/server.js", lineno=88, symbol="handleRequest"),
        StackFrame(language="typescript", file="src/entry.ts", lineno=3, symbol=""),
    ]


def test_parse_go_panic() -> None:
    trace = """panic: runtime error: invalid memory address or nil pointer dereference
goroutine 1 [running]:
pkg.Fn(0x1, 0x2)
    /workspace/pkg/file.go:15 +0x39
main.main()
    /workspace/cmd/main.go:8 +0x20
"""
    frames = parse_stack_trace(trace)
    assert frames == [
        StackFrame(language="go", file="/workspace/pkg/file.go", lineno=15, symbol="pkg.Fn"),
        StackFrame(language="go", file="/workspace/cmd/main.go", lineno=8, symbol="main.main"),
    ]


def test_localize_suspects_ranks_and_commits_to_turn_graph(tmp_path: Path) -> None:
    src = tmp_path / "calc.py"
    src.write_text(
        """
def entry_point(x):
    return compute_total(x)

def compute_total(x):
    return helper_div(x)

def helper_div(x):
    return 1 / x

def unrelated():
    return 0
""".lstrip(),
        encoding="utf-8",
    )

    engram = CodeEngram()
    engram.index_directory(tmp_path)

    graph = TurnGraph()
    req_id = graph.request("debug ZeroDivisionError")

    trace = f"""Traceback (most recent call last):
  File "{src}", line 5, in compute_total
    return helper_div(x)
ZeroDivisionError: division by zero
"""
    suspects = localize_suspects(trace, engram, graph, hops=1, for_=req_id, move="bug_hunter")

    symbols = [s["symbol"] for s in suspects]
    assert symbols[0] == "compute_total"
    assert suspects[0]["relation"] == "crash_frame"
    assert suspects[0]["rank"] == 1
    assert suspects[0]["score"] == 1.0
    assert "helper_div" in symbols
    assert "entry_point" in symbols
    assert "unrelated" not in symbols

    # Direct crash frame must outrank 1-hop callees and callers
    crash_score = suspects[0]["score"]
    for s in suspects[1:]:
        assert s["score"] < crash_score
        assert s["relation"] in ("callee", "caller")

    # Verify TurnGraph evidence nodes
    nodes = graph.nodes()
    evidence_nodes = [
        n for n in nodes.values()
        if n["kind"] == "evidence" and n["data"].get("type") == "suspect_function"
    ]
    assert len(evidence_nodes) == len(suspects)
    assert all(n["for"] == req_id for n in evidence_nodes)
    assert evidence_nodes[0]["data"]["symbol"] == "compute_total"


def test_localize_suspects_empty_trace() -> None:
    engram = CodeEngram()
    graph = TurnGraph()
    assert localize_suspects("no stack frames here", engram, graph) == []
    assert graph.nodes() == {}
