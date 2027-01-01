# Proven in proofs/RebarWriter.lean
"""Symbolic math proof loop over TurnGraph.

Wires ``run_verifier_mcts`` (verifier-guided MCTS) with SymPy algebraic
rewrite tactics and ``run_perturbation_gate`` (``math_boundary_perturbations``)
to search for and verify symbolic equivalences, committing either a verified
proof trace (``evidence``, ``subtype="math_proof_verified"``) or a failure
(``miss``, ``subtype="math_proof_unproven"``) into ``TurnGraph``.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

import sympy

from organ.graph.mcts_search import run_verifier_mcts
from organ.graph.perturbation_gate import (
    math_boundary_perturbations,
    run_perturbation_gate,
)
from organ.graph.turn_graph import TurnGraph

_LOG = logging.getLogger("rebar.math_proof_loop")

_TACTICS: tuple[tuple[str, Callable[[sympy.Expr], sympy.Expr]], ...] = (
    ("expand", sympy.expand),
    ("factor", sympy.factor),
    ("simplify", sympy.simplify),
    ("cancel", sympy.cancel),
    ("trigsimp", sympy.trigsimp),
)


def _symbolic_equiv(lhs: sympy.Expr, rhs: sympy.Expr) -> bool:
    """Return True iff SymPy proves ``lhs - rhs == 0``."""
    try:
        return bool(sympy.simplify(lhs - rhs) == 0)
    except Exception as exc:
        _LOG.warning("math_proof_loop._symbolic_equiv failed: %s: %s", type(exc).__name__, exc)
        return False


def _make_numeric_verifier(
    start: sympy.Expr,
    goal: sympy.Expr,
    *,
    tol: float = 1e-6,
) -> Callable[[Any], bool]:
    """Build a numerical boundary-probe verifier for ``start == goal``."""
    symbols = sorted(start.free_symbols | goal.free_symbols, key=lambda s: s.name)

    def _verify_probe(probe_val: Any) -> bool:
        subs_map = {sym: probe_val for sym in symbols}
        lhs_val = complex(start.subs(subs_map).evalf())
        rhs_val = complex(goal.subs(subs_map).evalf())
        if not (
            math.isfinite(lhs_val.real)
            and math.isfinite(lhs_val.imag)
            and math.isfinite(rhs_val.real)
            and math.isfinite(rhs_val.imag)
        ):
            return False
        scale = max(1.0, abs(lhs_val), abs(rhs_val))
        return abs(lhs_val - rhs_val) <= tol * scale

    return _verify_probe


def prove_symbolic_goal(
    start_expr: str,
    goal_expr: str,
    graph: TurnGraph,
    *,
    max_iterations: int = 24,
    probes: Sequence[float] = (-2.0, -0.5, 0.5, 2.0, 3.0),
    for_: str = "",
    move: str = "math_proof_loop",
) -> dict[str, Any]:
    """Prove ``start_expr == goal_expr`` using MCTS + SymPy tactics + PerturbationGate.

    Commits an ``evidence`` node (``subtype="math_proof_verified"``) when both
    symbolic equivalence and numerical boundary probing pass, or a ``miss`` node
    (``subtype="math_proof_unproven"``) otherwise.
    """
    try:
        start = sympy.sympify(start_expr)
        goal = sympy.sympify(goal_expr)
    except Exception as exc:
        node_id = graph.add(
            "miss",
            {
                "status": "error",
                "subtype": "math_proof_unproven",
                "error": f"parse_error: {type(exc).__name__}: {exc}",
                "start_expr": start_expr,
                "goal_expr": goal_expr,
                "proof_trace": [],
            },
            move=move,
            for_=for_,
        )
        return {
            "node_id": node_id,
            "proved": False,
            "start_expr": start_expr,
            "goal_expr": goal_expr,
            "proof_trace": [],
            "final_expr": start_expr,
            "symbolic_verified": False,
            "perturbation_passed": False,
            "iterations": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    def _expand(state_str: str) -> list[tuple[str, str]]:
        cur = sympy.sympify(state_str)
        children: list[tuple[str, str]] = []
        seen: set[str] = {state_str}
        for tactic_name, tactic_fn in _TACTICS:
            try:
                nxt = tactic_fn(cur)
            except Exception as exc:
                _LOG.warning("math_proof_loop tactic %s failed: %s: %s", tactic_name, type(exc).__name__, exc)
                continue
            nxt_str = str(nxt)
            if nxt_str not in seen:
                seen.add(nxt_str)
                children.append((tactic_name, nxt_str))
        return children

    def _verify(state_str: str) -> float:
        cur = sympy.sympify(state_str)
        if cur == goal and _symbolic_equiv(cur, goal):
            return 1.0
        if _symbolic_equiv(cur, goal):
            # Equivalent expression not yet in exact goal form: give partial
            # shaping reward so MCTS continues searching for the target form.
            return 0.5
        return 0.0

    mcts_result = run_verifier_mcts(
        str(start),
        _expand,
        _verify,
        graph,
        max_iterations=max_iterations,
        max_depth=4,
        target_reward=1.0,
        for_=for_,
        move=f"{move}.mcts",
    )

    final_expr = sympy.sympify(mcts_result["state"])
    symbolic_verified = bool(
        mcts_result["solved"]
        and _symbolic_equiv(final_expr, goal)
        and _symbolic_equiv(start, goal)
    )

    perturbation_report = run_perturbation_gate(
        (str(start), str(goal)),
        math_boundary_perturbations(probes),
        _make_numeric_verifier(start, goal),
        graph,
        domain="math",
        for_=for_,
        move=f"{move}.perturbation_gate",
        expect_kill=False,
    )

    proved = symbolic_verified and perturbation_report.passed
    proof_trace: list[str] = list(mcts_result["path"])

    if proved:
        payload: dict[str, Any] = {
            "status": "done",
            "subtype": "math_proof_verified",
            "start_expr": str(start),
            "goal_expr": str(goal),
            "final_expr": str(final_expr),
            "proof_trace": proof_trace,
            "iterations": mcts_result["iterations"],
            "nodes_explored": mcts_result["nodes_explored"],
            "probes_passed": perturbation_report.killed,
            "probes_total": perturbation_report.total,
        }
        node_id = graph.add("evidence", payload, move=move, for_=for_)
    else:
        payload = {
            "status": "error",
            "subtype": "math_proof_unproven",
            "error": "symbolic_or_perturbation_verification_failed",
            "start_expr": str(start),
            "goal_expr": str(goal),
            "final_expr": str(final_expr),
            "proof_trace": proof_trace,
            "iterations": mcts_result["iterations"],
            "nodes_explored": mcts_result["nodes_explored"],
            "symbolic_verified": symbolic_verified,
            "perturbation_passed": perturbation_report.passed,
            "counterexamples": [p.perturbation_id for p in perturbation_report.survived],
        }
        node_id = graph.add("miss", payload, move=move, for_=for_)

    return {
        "node_id": node_id,
        "proved": proved,
        "start_expr": str(start),
        "goal_expr": str(goal),
        "final_expr": str(final_expr),
        "proof_trace": proof_trace,
        "symbolic_verified": symbolic_verified,
        "perturbation_passed": perturbation_report.passed,
        "iterations": mcts_result["iterations"],
        "nodes_explored": mcts_result["nodes_explored"],
        "mcts_node_id": mcts_result["node_id"],
        "perturbation_node_ids": perturbation_report.node_ids,
    }
