"""Tests for symbolic math proof loop over TurnGraph."""
from __future__ import annotations

from organ.graph.math_proof_loop import prove_symbolic_goal
from organ.graph.turn_graph import TurnGraph


def test_prove_algebraic_identity() -> None:
    """Multi-step algebraic identity (x + 1)**2 - (x - 1)**2 == 4*x is proved and verified."""
    graph = TurnGraph()
    req_id = graph.request("prove algebraic identity")

    result = prove_symbolic_goal(
        "(x + 1)**2 - (x - 1)**2",
        "4*x",
        graph,
        for_=req_id,
    )

    assert result["proved"] is True
    assert result["symbolic_verified"] is True
    assert result["perturbation_passed"] is True
    assert result["final_expr"] == "4*x"
    assert len(result["proof_trace"]) >= 1

    node = graph.nodes()[result["node_id"]]
    assert node["kind"] == "evidence"
    assert node["for"] == req_id
    assert node["data"]["subtype"] == "math_proof_verified"
    assert node["data"]["status"] == "done"
    assert node["data"]["proof_trace"] == result["proof_trace"]
    assert node["data"]["probes_passed"] == node["data"]["probes_total"] == 5


def test_prove_factored_rational_identity() -> None:
    """Factored rational identity (x**2 - 1)/(x - 1) == x + 1 is proved and passes probes."""
    graph = TurnGraph()
    req_id = graph.request("prove rational identity")

    result = prove_symbolic_goal(
        "(x**2 - 1) / (x - 1)",
        "x + 1",
        graph,
        for_=req_id,
    )

    assert result["proved"] is True
    assert result["symbolic_verified"] is True
    assert result["perturbation_passed"] is True
    assert result["final_expr"] == "x + 1"
    assert len(result["proof_trace"]) >= 1

    node = graph.nodes()[result["node_id"]]
    assert node["kind"] == "evidence"
    assert node["for"] == req_id
    assert node["data"]["subtype"] == "math_proof_verified"
    assert node["data"]["status"] == "done"


def test_reject_false_claim_with_miss() -> None:
    """False claim x**2 + 1 == x**2 + 2 is cleanly rejected with a TurnGraph miss node."""
    graph = TurnGraph()
    req_id = graph.request("check false identity")

    result = prove_symbolic_goal(
        "x**2 + 1",
        "x**2 + 2",
        graph,
        max_iterations=8,
        for_=req_id,
    )

    assert result["proved"] is False
    assert result["symbolic_verified"] is False
    assert result["perturbation_passed"] is False

    node = graph.nodes()[result["node_id"]]
    assert node["kind"] == "miss"
    assert node["for"] == req_id
    assert node["data"]["subtype"] == "math_proof_unproven"
    assert node["data"]["status"] == "error"
    assert len(node["data"]["counterexamples"]) == 5
