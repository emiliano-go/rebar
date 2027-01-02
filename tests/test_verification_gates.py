"""Tests for deterministic verification gates: report attestation, cross-organ contradictions, and regression gate."""
from __future__ import annotations

import pathlib

from organ.graph.regression_gate import run_regression_gate
from organ.graph.report_verifier import (
    detect_cross_organ_contradictions,
    extract_figures,
    make_sentence_nli_checker,
    verify_report_attestation,
)
from organ.graph.surgical_patch import PatchReceipt
from organ.graph.turn_graph import TurnGraph


def test_extract_figures_numbers_percentages_currency() -> None:
    figs = extract_figures("Revenue hit $1,250.50 (+12.5%) across 42 stores in Q3 (v2).")
    raws = [f["raw"] for f in figs]
    assert raws == ["$1,250.50", "+12.5%", "42"]
    assert [f["kind"] for f in figs] == ["currency", "percentage", "number"]


def test_verify_report_attestation_passes_when_100_percent_attested() -> None:
    graph = TurnGraph()
    req = graph.request("Summarize Q3 metrics")
    graph.add(
        "evidence",
        {"status": "done", "revenue": 1250.5, "growth_ratio": 0.125, "stores": 42},
        move="analyst",
        for_=req,
    )

    ok, node_ids, summary = verify_report_attestation(
        "Revenue reached $1,250.50 (12.5% growth) across 42 stores.",
        graph,
        for_=req,
    )
    assert ok is True
    assert len(node_ids) == 1
    assert summary["status"] == "attested"
    assert summary["unattested_count"] == 0
    assert summary["attested_count"] == 3

    node = graph.nodes()[node_ids[0]]
    assert node["kind"] == "evidence"
    assert node["data"]["status"] == "done"


def test_verify_report_attestation_blocks_unattested_and_ignores_reverted() -> None:
    graph = TurnGraph()
    req = graph.request("Summarize metrics")
    n1 = graph.add("value", {"status": "done", "revenue": 1000}, move="analyst", for_=req)
    n2 = graph.add("value", {"status": "done", "margin": 99.9}, move="analyst", for_=req)
    graph.revert(n2, reason="stale")

    ok, miss_ids, summary = verify_report_attestation(
        "Revenue was $1,000 with a 99.9% margin and 500 users.",
        graph,
        for_=req,
    )
    assert ok is False
    assert len(miss_ids) == 2
    assert summary["status"] == "blocked"
    assert summary["unattested_figures"] == ["99.9%", "500"]

    nodes = graph.nodes()
    for mid in miss_ids:
        assert nodes[mid]["kind"] == "miss"
        assert nodes[mid]["data"]["subtype"] == "unattested_figure"


def test_detect_cross_organ_contradictions_flags_conflict() -> None:
    graph = TurnGraph()
    req = graph.request("Check revenue")
    graph.add(
        "evidence",
        {"status": "done", "organ": "web_organ", "entity": "Acme", "attribute": "revenue", "value": 100},
        move="web",
        for_=req,
    )
    graph.add(
        "value",
        {"status": "done", "organ": "analyst_organ", "entity": "acme", "attribute": "Revenue", "value": 250},
        move="analyst",
        for_=req,
    )

    ok, miss_ids, conflicts = detect_cross_organ_contradictions(graph, for_=req)
    assert ok is False
    assert len(miss_ids) == 1
    assert len(conflicts) == 1
    assert conflicts[0]["entity"].lower() == "acme"
    assert conflicts[0]["attribute"].lower() == "revenue"

    miss_node = graph.nodes()[miss_ids[0]]
    assert miss_node["kind"] == "miss"
    assert miss_node["data"]["subtype"] == "cross_organ_contradiction"


def test_detect_cross_organ_contradictions_passes_when_consistent_or_reverted() -> None:
    graph = TurnGraph()
    req = graph.request("Check revenue")
    graph.add(
        "evidence",
        {"status": "done", "organ": "web_organ", "entity": "Acme", "attribute": "revenue", "value": 100},
        move="web",
        for_=req,
    )
    graph.add(
        "value",
        {"status": "done", "organ": "analyst_organ", "entity": "Acme", "attribute": "revenue", "value": "100.0"},
        move="analyst",
        for_=req,
    )
    stale = graph.add(
        "value",
        {"status": "done", "organ": "old_organ", "entity": "Acme", "attribute": "revenue", "value": 999},
        move="old",
        for_=req,
    )
    graph.revert(stale, reason="superseded")

    ok, miss_ids, conflicts = detect_cross_organ_contradictions(graph, for_=req)
    assert ok is True
    assert miss_ids == []
    assert conflicts == []


def test_regression_gate_passes_when_baseline_preserved(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "mod.py"
    original = "def add(a, b):\n    return a + b\n"
    patched = "def add(a, b):\n    return int(a) + int(b)\n"
    target.write_text(patched, encoding="utf-8")

    graph = TurnGraph()
    req = graph.request("Patch add")
    patch_node = graph.add("evidence", {"status": "done"}, move="surgical_patch", for_=req)
    receipt = PatchReceipt(
        file_path=target,
        symbol_name="add",
        original_text=original,
        patched_text=patched,
        lineno_start=1,
        lineno_end=2,
        node_id=patch_node,
    )

    ok, node_id, regressed = run_regression_gate(
        receipt,
        baseline_passing=["test_add_ints", "test_add_zero"],
        run_tests_fn=lambda: {"test_add_ints": True, "test_add_zero": True, "test_new": True},
        graph=graph,
        for_=req,
    )
    assert ok is True
    assert regressed == []
    assert target.read_text(encoding="utf-8") == patched

    node = graph.nodes()[node_id]
    assert node["kind"] == "evidence"
    assert node["data"]["status"] == "done"


def test_regression_gate_rolls_back_automatically_on_regression(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "mod.py"
    original = "def add(a, b):\n    return a + b\n"
    patched = "def add(a, b):\n    return a - b\n"
    target.write_text(patched, encoding="utf-8")

    graph = TurnGraph()
    req = graph.request("Patch add")
    patch_node = graph.add("evidence", {"status": "done"}, move="surgical_patch", for_=req)
    receipt = PatchReceipt(
        file_path=target,
        symbol_name="add",
        original_text=original,
        patched_text=patched,
        lineno_start=1,
        lineno_end=2,
        node_id=patch_node,
    )

    ok, node_id, regressed = run_regression_gate(
        receipt,
        baseline_passing=["test_add_ints", "test_add_zero"],
        run_tests_fn=lambda: {"test_add_ints": False, "test_add_zero": True},
        graph=graph,
        for_=req,
    )
    assert ok is False
    assert regressed == ["test_add_ints"]
    assert target.read_text(encoding="utf-8") == original

    node = graph.nodes()[node_id]
    assert node["kind"] == "miss"
    assert node["data"]["subtype"] == "regression_rolled_back"
    assert node["data"]["rolled_back"] is True


def test_make_sentence_nli_checker_allows_paraphrase_and_catches_contradiction() -> None:
    seen_premises: list[str] = []

    def score_fn(premise: str, claim: str) -> dict[str, float]:
        seen_premises.append(premise)
        if "decreased" in claim and "grew" in premise:
            return {"entailment": 0.05, "neutral": 0.10, "contradiction": 0.85}
        return {"entailment": 0.40, "neutral": 0.55, "contradiction": 0.05}

    checker = make_sentence_nli_checker(score_fn, max_contradiction=0.5)
    evidence = (
        "Unrelated weather note about sunny skies. "
        "Another filler sentence about office furniture. "
        "Acme revenue grew sharply in Q3 across EMEA. "
        "Operating margin expanded due to cloud demand. "
        "Headcount remained flat over the quarter."
    )

    assert checker("EMEA Q3 revenue for Acme rose strongly.", evidence) is True
    assert len(seen_premises) == 3
    assert "Acme revenue grew sharply in Q3 across EMEA." in seen_premises

    seen_premises.clear()
    assert checker("Acme revenue decreased in Q3 across EMEA.", evidence) is False
    assert len(seen_premises) == 3


def test_make_sentence_nli_checker_float_scorer_and_verify_integration() -> None:
    def float_score_fn(premise: str, claim: str) -> float:
        return 0.92 if "closed" in claim and "opened" in premise else 0.12

    checker = make_sentence_nli_checker(float_score_fn, max_contradiction=0.5)
    assert checker("The store closed.", "") is False

    graph = TurnGraph()
    req = graph.request("Verify narrative report")
    graph.add(
        "evidence",
        {"status": "done", "note": "The flagship store opened in Berlin with 42 staff."},
        move="analyst",
        for_=req,
    )

    ok_pass, _, summary_pass = verify_report_attestation(
        "Berlin flagship store opened with 42 staff.",
        graph,
        nli_fn=checker,
        for_=req,
    )
    assert ok_pass is True
    assert summary_pass["unattested_claims"] == []

    ok_fail, miss_ids, summary_fail = verify_report_attestation(
        "Berlin flagship store closed with 42 staff.",
        graph,
        nli_fn=checker,
        for_=req,
    )
    assert ok_fail is False
    assert len(miss_ids) == 1
    assert summary_fail["unattested_claims"] == ["Berlin flagship store closed with 42 staff."]
