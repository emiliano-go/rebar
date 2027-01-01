# Proven in proofs/RebarWriter.lean
"""Unit tests for gap-closing organs: contract_planner and ambiguity_gate."""

from __future__ import annotations

import pathlib

import pytest

from organ.graph.ambiguity_gate import AmbiguityGate
from organ.graph.contract_planner import (
    ContractPlanner,
    ModuleContract,
    SignatureSpec,
)
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


def test_contract_planner_decomposes_and_orders_modules() -> None:
    spec = """# Storage Layer
module: storage
exports: save_book(book_id, title), load_book(book_id)

# API Routes
module: api_routes
depends: storage
exports: get_book_handler(book_id)
"""
    graph = TurnGraph()
    req_id = graph.request("Build a bookstore service")
    planner = ContractPlanner()
    plan = planner.plan_contracts(spec, graph, for_node=req_id)

    assert len(plan.contracts) == 2
    assert plan.execution_order == ("storage", "api_routes")
    assert len(plan.node_ids) == 2

    nodes = graph.nodes()
    contract_nodes = [
        nodes[nid]
        for nid in plan.node_ids
        if nodes[nid]["data"].get("kind") == "module_contract"
    ]
    assert len(contract_nodes) == 2
    assert contract_nodes[0]["data"]["module_name"] == "storage"
    assert contract_nodes[1]["data"]["dependencies"] == ["storage"]


def test_contract_planner_detects_dependency_cycle() -> None:
    graph = TurnGraph()
    planner = ContractPlanner()
    cyclic = (
        ModuleContract(module_name="mod_a", unit_id="u1", summary="A", dependencies=("mod_b",)),
        ModuleContract(module_name="mod_b", unit_id="u2", summary="B", dependencies=("mod_a",)),
    )
    with pytest.raises(ValueError, match="Circular"):
        planner.plan_contracts("", graph, explicit_contracts=cyclic)


def test_contract_planner_verifies_matching_and_violating_code() -> None:
    graph = TurnGraph()
    req_id = graph.request("Implement storage module")
    planner = ContractPlanner()
    contract = ModuleContract(
        module_name="storage",
        unit_id="spec_001",
        summary="Storage",
        exports=(
            SignatureSpec(name="save_book", params=("book_id", "title")),
            SignatureSpec(name="load_book", params=("book_id",)),
        ),
    )

    good_code = """
def save_book(book_id: str, title: str) -> None:
    pass

def load_book(book_id: str) -> dict:
    return {"id": book_id}
"""
    ok = planner.verify_module_code(contract, good_code, graph, for_node=req_id)
    assert ok.passed is True
    assert ok.violations == ()
    assert set(ok.matched_symbols) == {"save_book", "load_book"}
    assert graph.nodes()[ok.node_id]["kind"] == "evidence"
    assert graph.nodes()[ok.node_id]["data"]["kind"] == "contract_verified"

    bad_code = """
def save_book(book_id: str) -> None:
    pass
"""
    bad = planner.verify_module_code(contract, bad_code, graph, for_node=req_id)
    assert bad.passed is False
    reasons = {v.reason for v in bad.violations}
    assert "param_count_mismatch" in reasons
    assert "missing_symbol" in reasons
    assert graph.nodes()[bad.node_id]["kind"] == "miss"
    assert graph.nodes()[bad.node_id]["data"]["kind"] == "contract_violation"


def test_contract_planner_reports_syntax_error() -> None:
    graph = TurnGraph()
    planner = ContractPlanner()
    contract = ModuleContract(
        module_name="broken",
        unit_id="spec_001",
        summary="Broken",
        exports=(SignatureSpec(name="run", params=("x",)),),
    )
    res = planner.verify_module_code(contract, "def run(:\n    pass\n", graph)
    assert res.passed is False
    assert res.violations[0].reason == "syntax_error"


def test_ambiguity_gate_mcp_schema_and_profile_memory(tmp_path: pathlib.Path) -> None:
    profile_path = tmp_path / "profile.jsonl"
    profile = UserProfileStore(profile_path)
    gate = AmbiguityGate(profile)

    schema = {
        "type": "object",
        "required": ["repo", "branch"],
        "properties": {
            "repo": {"type": "string", "description": "Target repository"},
            "branch": {"type": "string", "enum": ["main", "develop"]},
        },
    }

    graph1 = TurnGraph()
    req1 = graph1.request("Deploy my repo")
    res1 = gate.check_mcp_schema("github.deploy", schema, {"repo": "rebar"}, graph1, for_=req1)
    assert res1.is_ambiguous is True
    assert res1.unresolved[0].key == "mcp:github.deploy:branch"
    assert "branch" in (res1.clarifying_question or "")

    # Answer once and persist to UserProfileStore
    gate.resolve_and_remember("mcp:github.deploy:branch", "main", graph1, for_=req1)

    # Next turn with reloaded profile resolves silently
    gate2 = AmbiguityGate(UserProfileStore(profile_path))
    graph2 = TurnGraph()
    res2 = gate2.check_mcp_schema("github.deploy", schema, {"repo": "rebar"}, graph2)
    assert res2.is_ambiguous is False
    assert res2.resolved_from_profile["branch"] == "main"


def test_ambiguity_gate_graph_collision_and_score_margin(tmp_path: pathlib.Path) -> None:
    profile = UserProfileStore(tmp_path / "profile.jsonl")
    gate = AmbiguityGate(profile)
    g = TurnGraph()

    # Competing live candidates in TurnGraph
    col = gate.check_graph_collision("contact:lau", ["laura@work.com", "lau@personal.com"], g)
    assert col.is_ambiguous is True
    assert col.unresolved[0].kind == "graph_collision"

    gate.resolve_and_remember(col.unresolved[0].key, "laura@work.com", g)
    col2 = gate.check_graph_collision("contact:lau", ["laura@work.com", "lau@personal.com"], g)
    assert col2.is_ambiguous is False
    assert col2.resolved_from_profile["contact:lau"] == "laura@work.com"

    # Near-tied JEPA move scores
    margin = gate.check_score_margin("next_move", {"web": 0.48, "docs": 0.45, "math": 0.07}, g, min_margin=0.15)
    assert margin.is_ambiguous is True
    assert margin.unresolved[0].kind == "low_score_margin"

    # Clear winner (margin >= 0.15) is not ambiguous
    clear = gate.check_score_margin("next_move", {"web": 0.85, "docs": 0.10}, g, min_margin=0.15)
    assert clear.is_ambiguous is False
