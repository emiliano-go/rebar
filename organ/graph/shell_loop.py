# Proven in proofs/RebarWriter.lean
"""Stateful shell tracking and deterministic exit-code repair loop (Terminal-Bench v4.1)."""
from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from organ.graph.code_lint_gate import lint_code
from organ.graph.turn_graph import TurnGraph

_WRAPPER_CMDS = frozenset({"sudo", "env", "command", "nohup", "time"})


@dataclass
class ShellState:
    cwd: str
    env_delta: dict[str, str] = field(default_factory=dict)
    active_venv: str = ""
    last_exit_code: int = 0


def commit_shell_state(
    state: ShellState,
    graph: TurnGraph,
    *,
    prev_node_id: str | None = None,
    for_: str = "",
    move: str = "shell_loop",
) -> str:
    """Revert previous shell_state node (if live) and commit the new live shell_state evidence node."""
    if prev_node_id and prev_node_id in graph.nodes(live_only=True):
        graph.revert(prev_node_id, reason="shell_state_superseded", move=move)
    return graph.add(
        "evidence",
        {
            "kind": "shell_state",
            "status": "done",
            "cwd": state.cwd,
            "env_delta": dict(state.env_delta),
            "active_venv": state.active_venv,
            "last_exit_code": int(state.last_exit_code),
        },
        move=move,
        for_=for_,
    )


def _extract_base_cmd(cmd: str) -> str:
    stripped = cmd.strip()
    if not stripped:
        return ""
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()
    for tok in tokens:
        if "=" in tok and not tok.startswith("-") and tok.split("=", 1)[0].isidentifier():
            continue
        if tok in _WRAPPER_CMDS:
            continue
        return tok
    return tokens[0] if tokens else ""


def _extract_missing_binary(cmd: str, stderr: str) -> str:
    for line in stderr.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(":") if p.strip()]
        if len(parts) >= 2:
            candidate = parts[-2]
            if candidate and not candidate.isdigit() and not candidate.startswith("line "):
                return candidate
    return _extract_base_cmd(cmd)


def diagnose_shell_exit(cmd: str, exit_code: int, stderr: str) -> dict[str, Any]:
    """Deterministic exit-code classifier for shell command failures."""
    if exit_code == 127:
        binary = _extract_missing_binary(cmd, stderr)
        return {
            "kind": "missing_command",
            "exit_code": exit_code,
            "command": cmd,
            "binary": binary,
            "suggestion": "toolchain_install",
            "stderr": stderr,
        }
    if exit_code == 2:
        base_cmd = _extract_base_cmd(cmd)
        return {
            "kind": "usage_error",
            "exit_code": exit_code,
            "command": cmd,
            "base_cmd": base_cmd,
            "suggestion": f"{base_cmd} --help" if base_cmd else "--help",
            "stderr": stderr,
        }
    if exit_code == 126 or "permission denied" in stderr.lower():
        base_cmd = _extract_base_cmd(cmd)
        return {
            "kind": "permission_denied",
            "exit_code": exit_code,
            "command": cmd,
            "base_cmd": base_cmd,
            "suggestion": f"chmod +x {base_cmd}" if base_cmd else "chmod +x",
            "stderr": stderr,
        }
    return {
        "kind": "runtime_error",
        "exit_code": exit_code,
        "command": cmd,
        "base_cmd": _extract_base_cmd(cmd),
        "suggestion": "inspect_stderr",
        "stderr": stderr,
    }


def run_shell_with_repair(
    cmd: str,
    exec_fn: Callable[[str, ShellState], tuple[int, str, str, str]],
    graph: TurnGraph,
    *,
    state: ShellState,
    repair_fn: Callable[[str, dict[str, Any]], str | None] | None = None,
    max_rounds: int = 3,
    for_: str = "",
    move: str = "shell_loop",
    prev_state_node_id: str | None = None,
) -> dict[str, Any]:
    """Run bash syntax gate, execute command, track live ShellState, and repair on non-zero exit."""
    current_cmd = cmd
    state_node_id = prev_state_node_id
    history: list[dict[str, Any]] = []
    rounds = max(1, int(max_rounds))

    for round_num in range(1, rounds + 1):
        ok_lint, lint_nodes, lint_diags = lint_code(
            current_cmd,
            graph,
            language="bash",
            for_=for_,
            move=move,
        )
        if not ok_lint:
            err_msg = lint_diags[0].get("error", "bash_syntax_error") if lint_diags else "bash_syntax_error"
            diag: dict[str, Any] = {
                "kind": "syntax_error",
                "exit_code": 2,
                "command": current_cmd,
                "diagnostics": lint_diags,
                "suggestion": "fix_bash_syntax",
                "stderr": err_msg,
            }
            history.append({"round": round_num, "command": current_cmd, "lint_ok": False, "diagnosis": diag})
            if repair_fn is not None and round_num < rounds:
                repaired = repair_fn(current_cmd, diag)
                if repaired and repaired != current_cmd:
                    current_cmd = repaired
                    continue
            return {
                "status": "error",
                "ok": False,
                "exit_code": 2,
                "stdout": "",
                "stderr": err_msg,
                "command": current_cmd,
                "rounds": round_num,
                "state": state,
                "state_node_id": state_node_id,
                "node_id": lint_nodes[-1] if lint_nodes else "",
                "diagnosis": diag,
                "history": history,
            }

        exit_code, stdout, stderr, new_cwd = exec_fn(current_cmd, state)
        if new_cwd:
            state.cwd = new_cwd
        state.last_exit_code = int(exit_code)
        state_node_id = commit_shell_state(
            state,
            graph,
            prev_node_id=state_node_id,
            for_=for_,
            move=move,
        )

        if exit_code == 0:
            ev_id = graph.add(
                "evidence",
                {
                    "kind": "shell_exec",
                    "status": "done",
                    "command": current_cmd,
                    "exit_code": 0,
                    "stdout": stdout,
                    "stderr": stderr,
                    "cwd": state.cwd,
                    "round": round_num,
                },
                move=move,
                for_=for_,
            )
            history.append({"round": round_num, "command": current_cmd, "lint_ok": True, "exit_code": 0})
            return {
                "status": "done",
                "ok": True,
                "exit_code": 0,
                "stdout": stdout,
                "stderr": stderr,
                "command": current_cmd,
                "rounds": round_num,
                "state": state,
                "state_node_id": state_node_id,
                "node_id": ev_id,
                "diagnosis": None,
                "history": history,
            }

        diag = diagnose_shell_exit(current_cmd, exit_code, stderr)
        miss_id = graph.add(
            "miss",
            {**diag, "status": "error", "round": round_num, "cwd": state.cwd},
            move=move,
            for_=for_,
        )
        history.append(
            {
                "round": round_num,
                "command": current_cmd,
                "lint_ok": True,
                "exit_code": exit_code,
                "diagnosis": diag,
            }
        )
        if repair_fn is not None and round_num < rounds:
            repaired = repair_fn(current_cmd, diag)
            if repaired and repaired != current_cmd:
                current_cmd = repaired
                continue
        return {
            "status": "error",
            "ok": False,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "command": current_cmd,
            "rounds": round_num,
            "state": state,
            "state_node_id": state_node_id,
            "node_id": miss_id,
            "diagnosis": diag,
            "history": history,
        }

    return {
        "status": "error",
        "ok": False,
        "exit_code": state.last_exit_code,
        "stdout": "",
        "stderr": "",
        "command": current_cmd,
        "rounds": rounds,
        "state": state,
        "state_node_id": state_node_id,
        "node_id": "",
        "diagnosis": None,
        "history": history,
    }
