from __future__ import annotations

from types import SimpleNamespace
import pytest

from organ.graph.turn_graph import TurnGraph
from organ.graph.math_organ import (
    amortization_schedule,
    differentiate,
    integrate_verified,
    irr,
    npv,
    solve_eq,
    summation,
    verify_lean_snippet,
)
from organ.graph.report_organ import (
    compose_report,
    extract_bound_series,
    mermaid_from_graph,
    svg_bar_chart,
    svg_line_chart,
)


def test_symbolic_math_and_turn_graph_commits():
    g = TurnGraph()
    req_id = g.request("Compute symbolic math")

    res_int = integrate_verified("3*x**2 + 2*x", "x", graph=g, for_=req_id)
    assert res_int["verified"] is True
    assert res_int["symbolic"] == "x**3 + x**2"
    assert "x^{3}" in res_int["latex"]
    assert res_int["value_node_id"] in g.nodes()
    assert res_int["evidence_node_id"] in g.nodes()

    res_diff = differentiate("x**3 + sin(x)", "x", graph=g, for_=req_id)
    assert res_diff["symbolic"] == "3*x**2 + cos(x)"

    res_sum = summation("k", "k", 1, 10, graph=g, for_=req_id)
    assert res_sum["symbolic"] == "55"
    assert res_sum["numeric"] == 55.0

    res_solve = solve_eq("x**2 - 9", "x", graph=g, for_=req_id)
    assert set(res_solve["numeric"]) == {-3.0, 3.0}


def test_business_math_and_amortization_table():
    g = TurnGraph()
    req_id = g.request("Evaluate investment and loan")

    res_npv = npv(0.1, [-1000.0, 400.0, 400.0, 500.0], graph=g, for_=req_id)
    assert res_npv["npv"] == pytest.approx(69.872276, rel=1e-4)

    res_irr = irr([-1000.0, 500.0, 600.0], graph=g, for_=req_id)
    assert res_irr["irr"] == pytest.approx(0.063941, rel=1e-4)

    res_amort = amortization_schedule(1200.0, 0.12, 3, graph=g, for_=req_id)
    assert len(res_amort["schedule"]) == 3
    assert res_amort["schedule"][-1]["balance"] == 0.0
    table_node = g.nodes()[res_amort["value_node_id"]]
    assert table_node["data"]["kind"] == "table"
    assert table_node["data"]["columns"] == ["month", "payment", "principal", "interest", "balance"]


def test_lean_hook_loud_when_absent_and_ok_when_mocked(monkeypatch):
    monkeypatch.setattr("organ.graph.math_organ.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="lean_not_installed"):
        verify_lean_snippet("theorem t : 1 + 1 = 2 := rfl")

    monkeypatch.setattr("organ.graph.math_organ.shutil.which", lambda _: "/usr/bin/lean")
    monkeypatch.setattr(
        "organ.graph.math_organ.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    )
    res = verify_lean_snippet("theorem t : 1 + 1 = 2 := rfl")
    assert res["ok"] is True
    assert res["returncode"] == 0


def test_charts_and_reports_bound_to_turn_graph():
    empty_g = TurnGraph()
    with pytest.raises(ValueError, match="no_bound_numeric_data"):
        extract_bound_series(empty_g)

    g = TurnGraph()
    req_id = g.request("Loan report")
    amortization_schedule(1000.0, 0.06, 4, graph=g, for_=req_id)

    series = extract_bound_series(g)
    assert len(series) == 4
    bar_svg = svg_bar_chart(series, title="Balance")
    line_svg = svg_line_chart(series, title="Balance")
    assert "<svg" in bar_svg and "<rect" in bar_svg
    assert "<svg" in line_svg and "<polyline" in line_svg

    mermaid = mermaid_from_graph(g)
    assert "flowchart TD" in mermaid

    md_report = compose_report(g, title="Loan Report", fmt="markdown")
    assert "# Loan Report" in md_report
    assert "[S1]" in md_report
    assert "<svg" in md_report
    assert "```mermaid" in md_report

    html_report = compose_report(g, title="Loan Report", fmt="html")
    assert "<h1>Loan Report</h1>" in html_report
    assert "<table>" in html_report
    assert "<svg" in html_report
