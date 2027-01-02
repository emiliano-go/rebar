"""Tests for organ/graph/business_report.py."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from organ.graph.business_report import (
    export_auditable_report,
    format_metric,
    reconcile_ledger,
    render_bar_svg,
    render_line_svg,
    render_waterfall_svg,
)
from organ.graph.turn_graph import TurnGraph


def test_format_metric_currency_and_percent() -> None:
    assert format_metric(1_200_000, "$") == "$1.2M"
    assert format_metric(14.5, "%") == "14.5%"
    assert format_metric(-450_000, "$") == "-$450K"
    assert format_metric(2_500_000_000, "$") == "$2.5B"


def test_render_bar_svg_provenance_and_formatting() -> None:
    svg = render_bar_svg(
        "Quarterly Revenue",
        ["Q1", "Q2", "Q3"],
        [1_200_000, 1_450_000, 950_000],
        source_nodes=["n1", "n2", "n3"],
        unit="$",
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "$1.2M" in svg
    assert 'data-source-node="n1"' in svg
    assert 'data-source-node="n2"' in svg
    assert 'data-source-node="n3"' in svg


def test_render_line_svg_multi_series_percent() -> None:
    svg = render_line_svg(
        "Gross Margin Trend",
        ["Jan", "Feb", "Mar"],
        {
            "Actual": [14.5, 16.0, 18.2],
            "Target": [15.0, 15.5, 16.0],
        },
        unit="%",
        source_nodes={"Actual": ["e1", "e2", "e3"]},
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "14.5%" in svg
    assert "Actual" in svg
    assert "Target" in svg
    assert "<polyline" in svg
    assert 'data-source-node="e1"' in svg


def test_render_waterfall_svg_pl_bridge() -> None:
    svg = render_waterfall_svg(
        "Q3 P&L Bridge",
        [
            ("Revenue", 1_200_000),
            ("COGS", -450_000),
            ("Upsell", 150_000),
            ("OpEx", -300_000),
            ("Net Income", 600_000),
        ],
        unit="$",
        source_nodes=["w1", "w2", "w3", "w4", "w5"],
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert 'data-bar-type="positive"' in svg
    assert 'data-bar-type="negative"' in svg
    assert 'data-bar-type="total"' in svg
    assert "$1.2M" in svg
    assert 'data-source-node="w1"' in svg


def test_reconcile_ledger_match_duplicate_mismatch_unmatched() -> None:
    g = TurnGraph()
    req_id = g.add("request", {"task": "close_q3"}, move="user", reason="reconcile Q3 ledger")
    invoices = [
        {"ref": "INV-100", "vendor": "Acme", "amount": 5000.00},
        {"ref": "INV-100", "vendor": "Acme", "amount": 5000.00},  # duplicate invoice
        {"ref": "INV-101", "vendor": "Beta", "amount": 2500.00},  # amount mismatch
        {"ref": "INV-102", "vendor": "Gamma", "amount": 1200.00},  # unmatched invoice
        {"vendor": "Delta", "amount": 800.00},  # vendor match
    ]
    bank_rows = [
        {"ref": "INV-100", "vendor": "Acme", "amount": 5000.00},
        {"ref": "INV-101", "vendor": "Beta", "amount": 2400.00},
        {"vendor": "Delta", "amount": 800.00},
        {"vendor": "Delta", "amount": 800.00},  # duplicate bank row
    ]

    result = reconcile_ledger(invoices, bank_rows, g, for_=req_id)

    assert len(result["matched"]) == 2
    assert result["matched_total"] == 5800.0
    assert len(result["duplicates"]) == 2
    assert len(result["mismatches"]) == 1
    assert result["mismatches"][0]["invoice_amount"] == 2500.0
    assert result["mismatches"][0]["bank_amount"] == 2400.0
    assert len(result["unmatched_invoices"]) == 1
    assert len(result["evidence_node_ids"]) == 1
    assert len(result["miss_node_ids"]) == 4

    nodes = g.nodes(live_only=True)
    subtypes = [nodes[mid]["data"]["subtype"] for mid in result["miss_node_ids"]]
    assert subtypes.count("ledger_duplicate") == 2
    assert subtypes.count("ledger_amount_mismatch") == 1
    assert subtypes.count("ledger_unmatched_invoice") == 1

    ev = nodes[result["evidence_node_ids"][0]]
    assert ev["kind"] == "evidence"
    assert ev["data"]["matched_total"] == 5800.0


def test_export_auditable_report_blocks_unattested() -> None:
    g = TurnGraph()
    g.add("evidence", {"revenue": 1200000}, move="ledger", reason="verified revenue")

    ok, html_out, info = export_auditable_report(
        "Executive Summary",
        "Revenue reached $1,200,000 with an unverified bonus of $99,999.",
        [],
        g,
    )
    assert ok is False
    assert html_out == ""
    assert info["status"] == "blocked"
    assert "$99,999" in info["attestation"]["unattested_figures"]
    assert len(info["miss_node_ids"]) == 1


def test_export_auditable_report_emits_attested_html_with_audit_trail() -> None:
    g = TurnGraph()
    ev_id = g.add(
        "evidence",
        {"revenue": 1200000, "margin_pct": 14.5},
        move="ledger",
        reason="Q3 audited financials",
    )
    chart = render_bar_svg("Revenue", ["Q3"], [1_200_000], source_nodes=[ev_id], unit="$")

    ok, html_out, info = export_auditable_report(
        "Q3 Executive Report",
        "# Highlights\n\n- Revenue was **$1,200,000** with **14.5%** margin.",
        [chart],
        g,
    )
    assert ok is True
    assert info["status"] == "attested"
    assert ev_id in info["evidence_node_ids"]
    assert "<!DOCTYPE html>" in html_out
    assert "<svg" in html_out
    assert 'data-source-node="' + ev_id + '"' in html_out
    assert "Audit Trail Appendix" in html_out
    assert ev_id in html_out
    assert "ATTESTED" in html_out
