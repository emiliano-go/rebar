# Proven in proofs/RebarWriter.lean
"""Unified language-agnostic coding loop over TurnGraph.

Combines test-first reproduction, structured compiler diagnostics,
adversarial perturbation gating, and minimal-diff candidate selection.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from organ.graph.compiler_diagnostics import commit_diagnostics_to_graph
from organ.graph.perturbation_gate import run_perturbation_gate
from organ.graph.turn_graph import TurnGraph


@dataclass(frozen=True)
class CandidateScore:
    """Evaluation summary for a single candidate patch."""

    index: int
    code: str
    tests_pass: bool
    compiler_clean: bool
    mutation_score: float
    diff_lines: int
    node_id: str = ""


def diff_line_count(original: str, patched: str) -> int:
    """Count added + removed lines via ``difflib.unified_diff`` (excluding headers)."""
    diff = difflib.unified_diff(
        original.splitlines(),
        patched.splitlines(),
        fromfile="a",
        tofile="b",
        lineterm="",
    )
    count = 0
    for line in diff:
        if line.startswith(("--- ", "+++ ", "@@")):
            continue
        if line.startswith(("+", "-")):
            count += 1
    return count


def run_test_first_repro(
    repro_test_fn: Callable[[], bool],
    graph: TurnGraph,
    *,
    description: str = "",
    for_: str = "",
    move: str = "coding_loop",
) -> tuple[bool, str]:
    """Run ``repro_test_fn()`` before any production edit.

    Returns ``(True, node_id)`` with an ``evidence`` node (``repro_confirmed``)
    when the repro fails as expected (``False``), or ``(False, node_id)`` with
    a ``miss`` node (``repro_did_not_fail``) when it unexpectedly passes.
    """
    passed = bool(repro_test_fn())
    if not passed:
        nid = graph.add(
            "evidence",
            {
                "subtype": "repro_confirmed",
                "status": "done",
                "description": description,
                "repro_failed_as_expected": True,
            },
            move=move,
            for_=for_,
        )
        return True, nid

    nid = graph.add(
        "miss",
        {
            "subtype": "repro_did_not_fail",
            "status": "error",
            "description": description,
            "repro_failed_as_expected": False,
        },
        move=move,
        for_=for_,
    )
    return False, nid


def select_minimal_diff_candidate(
    original: str,
    candidates: Sequence[str],
    *,
    test_fn: Callable[[str], bool],
    compiler_fn: Callable[[str], str] | None = None,
    perturb_fn: Callable[[str], Any] | None = None,
    language: str = "auto",
    graph: TurnGraph,
    for_: str = "",
    move: str = "coding_loop",
) -> tuple[CandidateScore | None, str]:
    """Evaluate candidates and select the highest-mutation-score, minimal-diff winner.

    For each candidate:
    1. Runs ``compiler_fn`` (if provided) and commits diagnostics via ``commit_diagnostics_to_graph``.
    2. Runs ``test_fn(candidate)``.
    3. Runs ``run_perturbation_gate`` (if ``perturb_fn`` is provided and candidate passes compiler + tests).
    4. Computes ``diff_line_count(original, candidate)``.

    Filters to ``tests_pass and compiler_clean`` and ranks by
    ``(-mutation_score, diff_lines, index)``.
    """
    scores: list[CandidateScore] = []

    for index, candidate in enumerate(candidates):
        compiler_clean = True
        node_id = ""
        if compiler_fn is not None:
            raw_diag = compiler_fn(candidate)
            compiler_clean, diag_nids, _ = commit_diagnostics_to_graph(
                raw_diag,
                graph,
                language=language,
                for_=for_,
                move=move,
            )
            if diag_nids:
                node_id = diag_nids[-1]

        tests_pass = bool(test_fn(candidate))
        mutation_score = 1.0 if (tests_pass and compiler_clean) else 0.0
        if perturb_fn is not None and tests_pass and compiler_clean:
            report = run_perturbation_gate(
                candidate,
                perturb_fn,
                test_fn,
                graph,
                domain="code",
                for_=for_,
                move=move,
            )
            mutation_score = report.mutation_score
            if report.node_ids:
                node_id = report.node_ids[-1]

        diff_lines = diff_line_count(original, candidate)
        scores.append(
            CandidateScore(
                index=index,
                code=candidate,
                tests_pass=tests_pass,
                compiler_clean=compiler_clean,
                mutation_score=mutation_score,
                diff_lines=diff_lines,
                node_id=node_id,
            )
        )

    passing = [s for s in scores if s.tests_pass and s.compiler_clean]
    if not passing:
        miss_nid = graph.add(
            "miss",
            {
                "subtype": "no_passing_candidate",
                "status": "error",
                "candidates_evaluated": len(scores),
                "candidates_passing": 0,
            },
            move=move,
            for_=for_,
        )
        return None, miss_nid

    winner = min(passing, key=lambda s: (-s.mutation_score, s.diff_lines, s.index))
    winner_nid = graph.add(
        "evidence",
        {
            "subtype": "minimal_diff_winner",
            "status": "done",
            "index": winner.index,
            "diff_lines": winner.diff_lines,
            "mutation_score": winner.mutation_score,
            "compiler_clean": winner.compiler_clean,
            "tests_pass": winner.tests_pass,
            "candidates_evaluated": len(scores),
            "candidates_passing": len(passing),
        },
        move=move,
        for_=for_,
    )
    winner_with_nid = CandidateScore(
        index=winner.index,
        code=winner.code,
        tests_pass=winner.tests_pass,
        compiler_clean=winner.compiler_clean,
        mutation_score=winner.mutation_score,
        diff_lines=winner.diff_lines,
        node_id=winner_nid,
    )
    return winner_with_nid, winner_nid
