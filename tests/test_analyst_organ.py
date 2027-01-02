"""Tests for organ/graph/analyst_organ.py (AA-AnalystAgent pass^5)."""
from __future__ import annotations

import json

import pytest

from organ.graph.analyst_organ import (
    FormulaConstraint,
    compose_constrained_formula,
    extract_grounded_span,
    normalize_column_name,
    reconcile_table_schemas,
    select_table_cells,
)
from organ.graph.turn_graph import TurnGraph


def test_reconcile_table_schemas_cross_file_match():
    graph = TurnGraph()
    req_id = graph.request("Reconcile FY26 revenue tables across CSV and PDF")

    left_cols = ["FY26_rev_usd", "FY26_opex_usd", "regionCode"]
    right_cols = ["2026 Revenue ($)", "2026 Opex ($)", "Region Code"]

    out = reconcile_table_schemas(left_cols, right_cols, graph, for_=req_id)

    assert out["alignments"] == {
        "FY26_rev_usd": "2026 Revenue ($)",
        "FY26_opex_usd": "2026 Opex ($)",
        "regionCode": "Region Code",
    }
    assert out["ambiguous"] == []
    assert out["unmatched"] == []
    assert len(out["node_ids"]) == 3

    nodes = graph.nodes()
    for nid in out["node_ids"]:
        assert nodes[nid]["kind"] == "evidence"
        assert nodes[nid]["data"]["subtype"] == "schema_alignment"
        assert nodes[nid]["for"] == req_id


def test_reconcile_table_schemas_detects_ambiguity():
    graph = TurnGraph()
    req_id = graph.request("Reconcile ambiguous revenue column")

    left_cols = ["FY26_rev_q1"]
    right_cols = ["2026 Revenue Q1 Gross", "2026 Revenue Q1 Net"]

    out = reconcile_table_schemas(left_cols, right_cols, graph, for_=req_id)

    assert out["alignments"] == {}
    assert len(out["ambiguous"]) == 1
    assert out["ambiguous"][0]["left_col"] == "FY26_rev_q1"
    assert out["ambiguous"][0]["margin"] < 0.10
    assert len(out["node_ids"]) == 1

    miss_node = graph.nodes()[out["node_ids"][0]]
    assert miss_node["kind"] == "miss"
    assert miss_node["data"]["subtype"] == "schema_join_ambiguity"
    assert miss_node["for"] == req_id


def test_compose_constrained_formula_footnote_exclusion_and_adjustments():
    graph = TurnGraph()
    req_id = graph.request("Compute adjusted FY26 quarterly revenue per PDF footnote")

    records = [
        {"quarter": "Q1", "line_item": "core_revenue", "revenue": 120.0},
        {"quarter": "Q1", "line_item": "one_time_charge", "revenue": 18.5},
        {"quarter": "Q2", "line_item": "core_revenue", "revenue": 135.0},
        {"quarter": "Q3", "line_item": "core_revenue", "revenue": 140.0},
        {"quarter": "Q4", "line_item": "core_revenue", "revenue": 155.0},
    ]
    constraints = [
        FormulaConstraint(
            constraint_id="fn_1",
            kind="exclude",
            target="line_item=one_time_charge",
            description="PDF Footnote 1: exclude Q1 one-time restructuring charge",
        ),
        FormulaConstraint(
            constraint_id="fn_2",
            kind="subtract",
            target="quarter=Q4",
            value=5.0,
            description="PDF Footnote 2: Q4 rebate accrual adjustment",
        ),
        FormulaConstraint(
            constraint_id="fn_3",
            kind="add",
            target="total",
            value=10.0,
            description="PDF Footnote 3: deferred revenue recognition",
        ),
    ]

    out = compose_constrained_formula(
        records,
        "revenue",
        constraints,
        graph,
        operation="sum",
        for_=req_id,
    )

    # 120 + 135 + 140 + (155 - 5) + 10 = 555.0
    assert out["result"] == pytest.approx(555.0)
    assert len(out["applied"]) == 3
    assert out["dropped"] == []
    assert len(out["node_ids"]) == 3

    nodes = graph.nodes()
    for nid in out["node_ids"]:
        assert nodes[nid]["kind"] == "evidence"
        assert nodes[nid]["data"]["subtype"] == "formula_constraint_applied"


def test_compose_constrained_formula_flags_dropped_constraints():
    graph = TurnGraph()
    records = [
        {"quarter": "Q1", "revenue": 100.0},
        {"quarter": "Q2", "revenue": 200.0},
    ]
    constraints = [
        FormulaConstraint(constraint_id="c_filter", kind="filter_eq", target="quarter", value="Q1"),
        FormulaConstraint(constraint_id="c_scale", kind="scale", target="quarter=Q1", value=1.1),
        FormulaConstraint(constraint_id="c_missing", kind="exclude", target="quarter=Q9"),
        FormulaConstraint(constraint_id="c_bad_kind", kind="unknown_op", target="quarter=Q1"),
    ]

    out = compose_constrained_formula(records, "revenue", constraints, graph, operation="mean")

    assert out["result"] == pytest.approx(110.0)
    assert [c["constraint_id"] for c in out["applied"]] == ["c_filter", "c_scale"]
    assert [c["constraint_id"] for c in out["dropped"]] == ["c_missing", "c_bad_kind"]

    nodes = graph.nodes()
    miss_nodes = [n for n in nodes.values() if n["kind"] == "miss"]
    assert len(miss_nodes) == 2
    assert all(n["data"]["subtype"] == "formula_constraint_dropped" for n in miss_nodes)


def test_pass_at_5_determinism():
    """Running the full analyst pipeline 5 independent times produces bit-for-bit identical output."""
    runs: list[str] = []
    for _ in range(5):
        graph = TurnGraph()
        req_id = graph.request("Full AA-AnalystAgent pass^5 pipeline")

        schema_res = reconcile_table_schemas(
            ["FY26_rev_usd", "FY26_rev_q1"],
            ["2026 Revenue ($)", "2026 Revenue Q1 Gross", "2026 Revenue Q1 Net"],
            graph,
            for_=req_id,
        )
        rev_col = schema_res["alignments"]["FY26_rev_usd"]
        records = [
            {"quarter": "Q1", "tag": "recurring", rev_col: 250.0},
            {"quarter": "Q1", "tag": "one_time_charge", rev_col: 25.0},
            {"quarter": "Q2", "tag": "recurring", rev_col: 275.0},
        ]
        constraints = [
            FormulaConstraint(
                constraint_id="fn_q1",
                kind="exclude",
                target="tag=one_time_charge",
                description="Exclude Q1 one-time charge",
            ),
            FormulaConstraint(
                constraint_id="fn_fx",
                kind="scale",
                target="total",
                value=1.05,
                description="Constant-currency FX adjustment",
            ),
        ]
        formula_res = compose_constrained_formula(
            records,
            rev_col,
            constraints,
            graph,
            operation="sum",
            for_=req_id,
        )
        payload = {
            "schema": schema_res,
            "formula": formula_res,
            "nodes": graph.nodes(),
        }
        runs.append(json.dumps(payload, sort_keys=True))

    assert len(set(runs)) == 1
    assert normalize_column_name("FY26_rev_usd")[0] == "2026 rev"


def test_select_table_cells_binds_row_and_column():
    headers = ["Metric", "2022", "2023", "2024"]
    rows = [
        ["Total Revenue", 1000, 1250, 1500],
        ["Operating Income", 210, 295, 340],
        ["Net Income", 150, 200, 245],
    ]

    cells = select_table_cells("What was Operating Income in 2023?", headers, rows, top_k=2)

    assert len(cells) == 2
    assert cells[0]["row_label"] == "Operating Income"
    assert cells[0]["col_header"] == "2023"
    assert cells[0]["value"] == 295
    assert cells[0]["score"] > cells[1]["score"]
    assert select_table_cells("", headers, rows) == []


def test_extract_grounded_span_selects_highest_overlap_sentence():
    paragraphs = [
        "The company operates manufacturing facilities in three regions. Capital expenditures rose last year.",
        "Customer retention improved after the loyalty program launched in April. The board approved a new buyback plan.",
    ]

    span = extract_grounded_span("When did the loyalty program launch and improve retention?", paragraphs)

    assert span == "Customer retention improved after the loyalty program launched in April."
    assert extract_grounded_span("unrelated quantum mechanics query", paragraphs) == ""
    assert extract_grounded_span("loyalty program", []) == ""
