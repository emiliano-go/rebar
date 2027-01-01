# Proven in proofs/RebarWriter.lean
# Proven in proofs/RebarSecretCall.lean
"""Deterministic pre-push CI & secret-leak guard over TurnGraph."""
from __future__ import annotations

import re
from typing import Any

from organ.graph.compiler_diagnostics import (
    CompilerDiagnostic,
    commit_diagnostics_to_graph,
    parse_compiler_diagnostics,
)
from organ.graph.turn_graph import TurnGraph

# Machine-format credential/secret patterns (explicitly permitted as regex in AGENTS.md).
_SECRET_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "private_key",
        "-----BEGIN PRIVATE KEY-----",
        re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
    ),
    (
        "aws_access_key",
        "AKIA",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    ),
    (
        "github_token",
        "ghp_",
        re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    ),
    (
        "runpod_api_key",
        "rpa_",
        re.compile(r"\brpa_[A-Za-z0-9_]{16,}\b"),
    ),
    (
        "openai_api_key",
        "sk-",
        re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b"),
    ),
    (
        "google_api_key",
        "AIza",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ),
    (
        "slack_token",
        "xox",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
)


def _redact_secret(token: str) -> str:
    if token.startswith("-----BEGIN "):
        return token
    if len(token) <= 8:
        return token[:3] + "****"
    return f"{token[:6]}...{token[-4:]}"


def scan_for_secrets(text: str) -> list[dict[str, Any]]:
    """Scan text/diff for deterministic machine-format secret or credential leaks."""
    findings: list[dict[str, Any]] = []
    if not text:
        return findings

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        for kind, prefix, pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(raw_line):
                matched = match.group(0)
                findings.append(
                    {
                        "kind": kind,
                        "prefix": prefix,
                        "line": lineno,
                        "redacted": _redact_secret(matched),
                    }
                )
    return findings


def parse_ci_failures(log_text: str) -> list[dict[str, Any]]:
    """Pure line/token parser extracting failing test names from pytest, cargo test, and go test."""
    failures: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    if not log_text:
        return failures

    for lineno, raw_line in enumerate(log_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        # pytest: `FAILED tests/test_foo.py::test_bar` or `FAILED tests/test_foo.py::test_bar - AssertionError: ...`
        if line.startswith("FAILED "):
            rest = line[len("FAILED ") :].strip()
            reason = ""
            if " - " in rest:
                test_part, reason = rest.split(" - ", 1)
                test_name = test_part.strip()
                reason = reason.strip()
            else:
                test_name = rest.split()[0] if rest.split() else ""
            if test_name and ("::" in test_name or "/" in test_name or test_name.endswith(".py")):
                key = ("pytest", test_name)
                if key not in seen:
                    seen.add(key)
                    failures.append(
                        {
                            "runner": "pytest",
                            "test": test_name,
                            "reason": reason,
                            "line": lineno,
                        }
                    )
            continue

        # cargo test: `test mod::foo ... FAILED`
        if line.startswith("test ") and line.endswith(" ... FAILED"):
            test_name = line[len("test ") : -len(" ... FAILED")].strip()
            if test_name and " " not in test_name:
                key = ("cargo", test_name)
                if key not in seen:
                    seen.add(key)
                    failures.append(
                        {
                            "runner": "cargo",
                            "test": test_name,
                            "reason": "",
                            "line": lineno,
                        }
                    )
            continue

        # go test: `--- FAIL: TestFoo (0.01s)`
        if line.startswith("--- FAIL: "):
            rest = line[len("--- FAIL: ") :].strip()
            parts = rest.split(None, 1)
            if parts:
                test_name = parts[0].strip()
                reason = parts[1].strip() if len(parts) > 1 else ""
                key = ("go", test_name)
                if key not in seen:
                    seen.add(key)
                    failures.append(
                        {
                            "runner": "go",
                            "test": test_name,
                            "reason": reason,
                            "line": lineno,
                        }
                    )
            continue

    return failures


def run_pre_push_guard(
    diff_text: str,
    ci_log: str,
    graph: TurnGraph,
    *,
    compiler_output: str = "",
    for_: str = "",
    move: str = "ci_guard",
) -> tuple[bool, list[str], dict[str, Any]]:
    """Run secret scan, CI failure parser, and optional compiler diagnostics over TurnGraph.

    Commits `miss` nodes on any secret leak, CI failure, or compiler error.
    Commits an `evidence` (`status="done"`) node only when all gates are green.
    """
    secrets = scan_for_secrets(diff_text)
    ci_failures = parse_ci_failures(ci_log)
    node_ids: list[str] = []

    comp_diags: list[CompilerDiagnostic] = []
    comp_errors = 0
    if compiler_output.strip():
        comp_diags = parse_compiler_diagnostics(compiler_output)
        comp_errors = sum(1 for d in comp_diags if d.severity == "error")
        if comp_errors > 0:
            _, diag_ids, comp_diags = commit_diagnostics_to_graph(
                compiler_output,
                graph,
                for_=for_,
                move=move,
            )
            node_ids.extend(diag_ids)

    for finding in secrets:
        node_ids.append(
            graph.add(
                "miss",
                {"gate": "secret_scan", "status": "error", **finding},
                move=move,
                for_=for_,
            )
        )

    for failure in ci_failures:
        node_ids.append(
            graph.add(
                "miss",
                {"gate": "ci_test", "status": "error", **failure},
                move=move,
                for_=for_,
            )
        )

    all_green = (not secrets) and (not ci_failures) and (comp_errors == 0)

    if all_green:
        ev_id = graph.add(
            "evidence",
            {
                "status": "done",
                "gate": "pre_push_guard",
                "secrets_count": 0,
                "ci_failures_count": 0,
                "compiler_errors_count": 0,
            },
            move=move,
            for_=for_,
        )
        node_ids.append(ev_id)

    summary: dict[str, Any] = {
        "ok": all_green,
        "secrets": secrets,
        "ci_failures": ci_failures,
        "compiler_diagnostics": [d.to_dict() for d in comp_diags],
        "compiler_errors": comp_errors,
    }
    return all_green, node_ids, summary
