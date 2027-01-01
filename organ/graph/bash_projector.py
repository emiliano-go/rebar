"""Safe-Bash TurnGraph Projector: projects whitelisted bash commands, flags, and paths for BASH mode.

Aligned with the append-only commit and node-integrity model in `proofs/RebarWriter.lean`.
"""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from organ.graph.turn_graph import TurnGraph

SAFE_BASH_WHITELIST: frozenset[str] = frozenset({
    "ls", "cat", "head", "tail", "grep", "rg", "find",
    "wc", "pwd", "echo", "git", "python", "python3", "pytest",
})


def project_safe_bash(
    command: str,
    graph: TurnGraph,
    *,
    workspace: str | Path = ".",
    for_: str = "",
    move: str = "bash_projector",
    whitelist: frozenset[str] = SAFE_BASH_WHITELIST,
) -> tuple[str, dict[str, Any]]:
    """Parse `command`, verify it is whitelisted, and project command/flags/paths into `TurnGraph`."""
    tokens = shlex.split(command)
    if not tokens:
        err = {"status": "error", "mode": "BASH", "error": "empty_command"}
        return graph.add("miss", err, move=move, for_=for_), err

    cmd_name = Path(tokens[0]).name
    if cmd_name not in whitelist:
        err = {"status": "error", "mode": "BASH", "command": cmd_name, "error": "command_not_whitelisted"}
        return graph.add("miss", err, move=move, for_=for_), err

    flags: list[str] = []
    paths: list[str] = []
    args: list[str] = []
    ws_root = Path(workspace).resolve()

    for tok in tokens[1:]:
        if tok.startswith("-"):
            flags.append(tok)
        else:
            candidate = (ws_root / tok).resolve()
            if "/" in tok or "." in tok or candidate.exists():
                paths.append(tok)
            else:
                args.append(tok)

    data: dict[str, Any] = {
        "status": "done",
        "mode": "BASH",
        "command": cmd_name,
        "flags": flags,
        "paths": paths,
        "args": args,
        "raw": command,
    }
    node_id = graph.add("call", data, move=move, for_=for_)
    return node_id, data
