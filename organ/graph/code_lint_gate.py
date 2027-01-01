# Proven in proofs/RebarWriter.lean
"""Code Lint Gate: fast AST syntax + optional ruff check before Python sandbox execution."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
from typing import Any

from organ.graph.code_lang import DEFAULT_LANGUAGE_REGISTRY, LanguageRegistry
from organ.graph.turn_graph import TurnGraph


def lint_code(
    code: str,
    graph: TurnGraph,
    *,
    language: str = "python",
    filename: str = "",
    for_: str = "",
    move: str = "code_lint_gate",
    use_ruff: bool = True,
    registry: LanguageRegistry | None = None,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Run language-agnostic syntax/lint check and commit diagnostics as `miss` or `evidence` nodes."""
    reg = registry or DEFAULT_LANGUAGE_REGISTRY
    spec = reg.detect(filename=filename, language=language)
    node_ids: list[str] = []
    diagnostics = spec.check_syntax(code)
    if diagnostics:
        for diag in diagnostics:
            node_ids.append(graph.add("miss", {**diag, "language": spec.name}, move=move, for_=for_))
        return False, node_ids, diagnostics

    if spec.name == "python" and use_ruff:
        ruff_bin = shutil.which("ruff")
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
                        "language": "python",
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
        {"status": "done", "language": spec.name, "tool": "code_lint_gate", "diagnostics": []},
        move=move,
        for_=for_,
    )
    node_ids.append(clean_id)
    return True, node_ids, diagnostics


def lint_python_code(
    code: str,
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "code_lint_gate",
    use_ruff: bool = True,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Compatibility wrapper for Python lint gate."""
    return lint_code(code, graph, language="python", for_=for_, move=move, use_ruff=use_ruff)
