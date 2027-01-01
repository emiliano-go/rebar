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


def test_ambiguity_gate_asks_once_and_remembers_in_profile(tmp_path: pathlib.Path) -> None:
    profile_path = tmp_path / "profile.jsonl"
    profile = UserProfileStore(profile_path)
    gate = AmbiguityGate(profile)

    graph1 = TurnGraph()
    req1 = graph1.request("Build a backend API for orders")
    res1 = gate.check("Build a backend API for orders", graph1, for_node=req1)

    assert res1.unresolved_slot is not None
    assert res1.unresolved_slot.key == "framework"
    assert res1.clarifying_question is not None
    assert len(res1.node_ids) == 1
    amb_node = graph1.nodes()[res1.node_ids[0]]
    assert amb_node["kind"] == "miss"
    assert amb_node["data"]["kind"] == "ambiguity"
    assert amb_node["data"]["slot"] == "framework"

    # Answer once and persist to UserProfileStore.
    resolved_nid = gate.resolve_and_remember("framework", "fastapi", graph1, for_node=req1)
    assert graph1.nodes()[resolved_nid]["data"]["kind"] == "ambiguity_resolved"

    # Next turn with a reloaded profile resolves silently without asking.
    reloaded_profile = UserProfileStore(profile_path)
    gate2 = AmbiguityGate(reloaded_profile)
    graph2 = TurnGraph()
    req2 = graph2.request("Build a new backend service for inventory")
    res2 = gate2.check("Build a new backend service for inventory", graph2, for_node=req2)

    assert res2.unresolved_slot is None
    assert res2.clarifying_question is None
    assert res2.resolved["framework"] == "fastapi"
    assert res2.resolved_from_profile["framework"] == "fastapi"
    assert len(res2.node_ids) == 1
    ev_node = graph2.nodes()[res2.node_ids[0]]
    assert ev_node["kind"] == "evidence"
    assert ev_node["data"]["kind"] == "ambiguity_resolved_from_profile"


def test_ambiguity_gate_skips_when_specified_in_request(tmp_path: pathlib.Path) -> None:
    profile = UserProfileStore(tmp_path / "profile.jsonl")
    gate = AmbiguityGate(profile)
    graph = TurnGraph()

    res = gate.check("Create a FastAPI backend with Postgres database and USD billing", graph)
    assert res.unresolved_slot is None
    assert res.clarifying_question is None
    assert res.resolved["framework"] == "fastapi"
    assert res.resolved["database"] == "postgres"
    assert res.resolved["currency"] == "usd"
    assert res.resolved_from_profile == {}
