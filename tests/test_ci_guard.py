"""Tests for organ.graph.ci_guard."""
from __future__ import annotations

from organ.graph.ci_guard import (
    parse_ci_failures,
    run_pre_push_guard,
    scan_for_secrets,
)
from organ.graph.turn_graph import TurnGraph


def test_scan_for_secrets_detects_machine_formats():
    sample = "\n".join(
        [
            "+OPENAI_KEY = 'sk-proj-abc1234567890xyzABCDEF'",
            "+GH_TOKEN = 'ghp_1234567890abcdefGHIJKL'",
            "+RUNPOD_KEY = 'rpa_ABCDEF1234567890abcdef'",
            "+AWS_KEY = 'AKIAIOSFODNN7EXAMPLE'",
            "+-----BEGIN PRIVATE KEY-----",
            "+-----BEGIN RSA PRIVATE KEY-----",
        ]
    )
    findings = scan_for_secrets(sample)
    kinds = [f["kind"] for f in findings]
    assert "openai_api_key" in kinds
    assert "github_token" in kinds
    assert "runpod_api_key" in kinds
    assert "aws_access_key" in kinds
    assert kinds.count("private_key") == 2
    for f in findings:
        assert "abc1234567890xyzABCDEF" not in f["redacted"]
        assert "1234567890abcdefGHIJKL" not in f["redacted"]


def test_scan_for_secrets_clean_diff():
    diff = "+def add(a: int, b: int) -> int:\n+    return a + b\n"
    assert scan_for_secrets(diff) == []


def test_parse_ci_failures_pytest_cargo_go():
    log = "\n".join(
        [
            "============================= short test summary info =============================",
            "FAILED tests/test_math.py::test_add - AssertionError: assert 3 == 4",
            "FAILED tests/test_math.py::test_add",
            "test engine::graph::test_cycle ... FAILED",
            "test engine::graph::test_ok ... ok",
            "--- FAIL: TestRouter (0.01s)",
            "--- PASS: TestHealth (0.00s)",
        ]
    )
    failures = parse_ci_failures(log)
    assert len(failures) == 3
    assert failures[0]["runner"] == "pytest"
    assert failures[0]["test"] == "tests/test_math.py::test_add"
    assert "AssertionError" in failures[0]["reason"]

    assert failures[1]["runner"] == "cargo"
    assert failures[1]["test"] == "engine::graph::test_cycle"

    assert failures[2]["runner"] == "go"
    assert failures[2]["test"] == "TestRouter"


def test_parse_ci_failures_clean_log():
    assert parse_ci_failures("12 passed in 0.42s\n") == []


def test_run_pre_push_guard_all_green_commits_evidence():
    graph = TurnGraph()
    ok, node_ids, summary = run_pre_push_guard(
        diff_text="+x = 42\n",
        ci_log="5 passed in 0.12s\n",
        graph=graph,
        compiler_output="",
    )
    assert ok is True
    assert summary["ok"] is True
    assert len(node_ids) == 1
    ev_nodes = [n for n in graph.nodes().values() if n["kind"] == "evidence"]
    miss_nodes = [n for n in graph.nodes().values() if n["kind"] == "miss"]
    assert len(ev_nodes) == 1
    assert ev_nodes[0]["data"]["status"] == "done"
    assert len(miss_nodes) == 0


def test_run_pre_push_guard_blocks_on_secret():
    graph = TurnGraph()
    ok, node_ids, summary = run_pre_push_guard(
        diff_text="+TOKEN = 'ghp_1234567890abcdefGHIJKL'\n",
        ci_log="5 passed in 0.12s\n",
        graph=graph,
    )
    assert ok is False
    assert len(summary["secrets"]) == 1
    assert len(node_ids) == 1
    assert all(n["kind"] == "miss" for n in graph.nodes().values())
    assert not any(n["kind"] == "evidence" for n in graph.nodes().values())


def test_run_pre_push_guard_blocks_on_ci_and_compiler_errors():
    graph = TurnGraph()
    compiler_out = "src/app.py:12:5: error: Incompatible types in assignment [assignment]\n"
    ok, node_ids, summary = run_pre_push_guard(
        diff_text="+x = 1\n",
        ci_log="FAILED tests/test_app.py::test_run\n",
        graph=graph,
        compiler_output=compiler_out,
    )
    assert ok is False
    assert len(summary["ci_failures"]) == 1
    assert summary["compiler_errors"] == 1
    assert len(node_ids) == 2
    assert all(n["kind"] == "miss" for n in graph.nodes().values())
    assert not any(n["kind"] == "evidence" for n in graph.nodes().values())
