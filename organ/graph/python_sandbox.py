"""Python Sandbox Tool: no-network, time-capped subprocess execution committed to TurnGraph.

Aligned with the append-only commit and node-integrity model in `proofs/RebarWriter.lean`.
"""
from __future__ import annotations

import subprocess
import sys
from typing import Any

from organ.graph.turn_graph import TurnGraph

_NO_NET_PREAMBLE = (
    "import socket as _s\n"
    "def _blocked(*a, **kw): raise RuntimeError('network_disabled')\n"
    "_s.socket = _blocked\n"
    "_s.create_connection = _blocked\n"
    "_s.getaddrinfo = _blocked\n"
)


def run_python_sandbox(
    code: str,
    graph: TurnGraph,
    *,
    timeout: float = 2.0,
    for_: str = "",
    move: str = "python_sandbox",
    as_value: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Execute `code` in an isolated, no-network, time-capped subprocess and commit to `graph`."""
    wrapped = f"{_NO_NET_PREAMBLE}\n{code}"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", wrapped],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": ""},
        )
        if proc.returncode == 0:
            data: dict[str, Any] = {
                "status": "done",
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "returncode": 0,
            }
            kind = "value" if as_value else "evidence"
            node_id = graph.add(kind, data, move=move, for_=for_)
            return node_id, data

        err_data: dict[str, Any] = {
            "status": "error",
            "error": proc.stderr.strip() or f"exit_code_{proc.returncode}",
            "stdout": proc.stdout,
            "returncode": proc.returncode,
        }
        node_id = graph.add("miss", err_data, move=move, for_=for_)
        return node_id, err_data

    except subprocess.TimeoutExpired as exc:
        err_data = {
            "status": "error",
            "error": f"timeout_after_{timeout}s",
            "stdout": exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            "returncode": -1,
        }
        node_id = graph.add("miss", err_data, move=move, for_=for_)
        return node_id, err_data
