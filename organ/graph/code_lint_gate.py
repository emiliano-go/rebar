# Proven in proofs/RebarWriter.lean
"""Code Lint Gate: fast AST syntax + optional ruff check before Python sandbox execution."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
from typing import Any

from organ.graph.turn_graph import TurnGraph


def lint_python_code(
    code: str,
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "code_lint_gate",
    use_ruff: bool = True,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Run AST syntax check and optional `ruff` lint, committing diagnostics as `miss` nodes."""
    node_ids: list[str] = []
    diagnostics: list[dict[str, Any]] = []

    try:
        ast.parse(code)
    except SyntaxError as exc:
        diag: dict[str, Any] = {
            "status": "error",
            "tool": "ast",
            "lineno": exc.lineno or 0,
            "offset": exc.offset or 0,
            "error": exc.msg or str(exc),
        }
        diagnostics.append(diag)
        node_ids.append(graph.add("miss", diag, move=move, for_=for_))
        return False, node_ids, diagnostics

    ruff_bin = shutil.which("ruff") if use_ruff else None
    if ruff_bin:
        proc = subprocess.run(
            [ruff_bin, "check", "--stdin-filename", "<stdin>", "--output-format", "json", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode != 0 and proc.stdout.strip():
            try:
                issues = json.loads(proc.stdout)
            except json.JSONDecodeError:
                issues = [{"message": proc.stdout.strip(), "code": "RUFF"}]
            for issue in issues:
                loc = issue.get("location") or {}
                diag = {
                    "status": "error",
                    "tool": "ruff",
                    "code": issue.get("code", ""),
                    "lineno": loc.get("row", 0),
                    "offset": loc.get("column", 0),
                    "error": issue.get("message", "ruff_error"),
                }
                diagnostics.append(diag)
                node_ids.append(graph.add("miss", diag, move=move, for_=for_))
            if diagnostics:
                return False, node_ids, diagnostics

    clean_id = graph.add(
        "evidence",
        {"status": "done", "tool": "code_lint_gate", "diagnostics": []},
        move=move,
        for_=for_,
    )
    node_ids.append(clean_id)
    return True, node_ids, diagnostics
