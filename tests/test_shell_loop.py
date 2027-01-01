"""Tests for organ.graph.shell_loop."""
from __future__ import annotations

from organ.graph.shell_loop import (
    ShellState,
    commit_shell_state,
    diagnose_shell_exit,
    run_shell_with_repair,
)
from organ.graph.turn_graph import TurnGraph


def test_bash_syntax_pre_execution_rejection() -> None:
    graph = TurnGraph()
    req_id = graph.request("run shell command")
    state = ShellState(cwd="/workspace")
    called = False

    def exec_fn(cmd: str, st: ShellState) -> tuple[int, str, str, str]:
        nonlocal called
        called = True
        return 0, "ok", "", st.cwd

    res = run_shell_with_repair(
        "if true; then echo missing_fi",
        exec_fn,
        graph,
        state=state,
        for_=req_id,
    )
    assert res["ok"] is False
    assert res["status"] == "error"
    assert res["diagnosis"]["kind"] == "syntax_error"
    assert called is False
    misses = [n for n in graph.nodes(live_only=True).values() if n["kind"] == "miss"]
    assert len(misses) >= 1


def test_exit_127_repair_then_pass() -> None:
    graph = TurnGraph()
    req_id = graph.request("format json")
    state = ShellState(cwd="/workspace")
    calls: list[str] = []

    def exec_fn(cmd: str, st: ShellState) -> tuple[int, str, str, str]:
        calls.append(cmd)
        if cmd.startswith("jq "):
            return 127, "", "bash: jq: command not found", st.cwd
        return 0, '{"a": 1}\n', "", st.cwd

    def repair_fn(cmd: str, diag: dict) -> str:
        assert diag["kind"] == "missing_command"
        assert diag["binary"] == "jq"
        assert diag["suggestion"] == "toolchain_install"
        return "python3 -m json.tool data.json"

    res = run_shell_with_repair(
        "jq . data.json",
        exec_fn,
        graph,
        state=state,
        repair_fn=repair_fn,
        for_=req_id,
    )
    assert res["ok"] is True
    assert res["rounds"] == 2
    assert calls == ["jq . data.json", "python3 -m json.tool data.json"]
    misses = [n for n in graph.nodes(live_only=True).values() if n["kind"] == "miss"]
    assert any(m["data"].get("kind") == "missing_command" for m in misses)


def test_exit_2_usage_error_help_repair_then_pass() -> None:
    graph = TurnGraph()
    req_id = graph.request("grep pattern")
    state = ShellState(cwd="/workspace")

    def exec_fn(cmd: str, st: ShellState) -> tuple[int, str, str, str]:
        if "--bad-flag" in cmd:
            return 2, "", "grep: unrecognized option '--bad-flag'", st.cwd
        return 0, "match:1", "", st.cwd

    def repair_fn(cmd: str, diag: dict) -> str:
        assert diag["kind"] == "usage_error"
        assert diag["base_cmd"] == "grep"
        assert diag["suggestion"] == "grep --help"
        return "grep -n pattern file.txt"

    res = run_shell_with_repair(
        "grep --bad-flag pattern file.txt",
        exec_fn,
        graph,
        state=state,
        repair_fn=repair_fn,
        for_=req_id,
    )
    assert res["ok"] is True
    assert res["rounds"] == 2
    assert res["stdout"] == "match:1"


def test_exit_126_and_permission_denied() -> None:
    d126 = diagnose_shell_exit("./run.sh", 126, "bash: ./run.sh: Permission denied")
    assert d126["kind"] == "permission_denied"
    assert "chmod +x" in d126["suggestion"]

    d1_perm = diagnose_shell_exit("./script.sh", 1, "sh: 1: ./script.sh: Permission denied")
    assert d1_perm["kind"] == "permission_denied"
    assert "chmod +x" in d1_perm["suggestion"]

    d_runtime = diagnose_shell_exit("python3 app.py", 1, "ValueError: bad input")
    assert d_runtime["kind"] == "runtime_error"


def test_live_shell_state_cwd_tracking_across_turns() -> None:
    graph = TurnGraph()
    req_id = graph.request("navigate and check")
    state = ShellState(cwd="/workspace", env_delta={"FOO": "1"}, active_venv=".venv")
    n1 = commit_shell_state(state, graph, for_=req_id)

    def exec_cd(cmd: str, st: ShellState) -> tuple[int, str, str, str]:
        if "cd sub" in cmd:
            return 0, "", "", "/workspace/sub"
        return 0, st.cwd, "", st.cwd

    r1 = run_shell_with_repair(
        "cd sub",
        exec_cd,
        graph,
        state=state,
        for_=req_id,
        prev_state_node_id=n1,
    )
    assert r1["ok"] is True
    assert state.cwd == "/workspace/sub"
    n2 = r1["state_node_id"]
    assert n2 != n1

    r2 = run_shell_with_repair(
        "pwd",
        exec_cd,
        graph,
        state=state,
        for_=req_id,
        prev_state_node_id=n2,
    )
    assert r2["ok"] is True
    assert r2["stdout"] == "/workspace/sub"
    n3 = r2["state_node_id"]

    live_states = [
        (nid, n["data"])
        for nid, n in graph.nodes(live_only=True).items()
        if n["kind"] == "evidence" and n["data"].get("kind") == "shell_state"
    ]
    assert len(live_states) == 1
    assert live_states[0][0] == n3
    assert live_states[0][1]["cwd"] == "/workspace/sub"
    assert live_states[0][1]["env_delta"] == {"FOO": "1"}
    assert live_states[0][1]["active_venv"] == ".venv"
