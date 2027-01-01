"""Tests for visual numeric cross-checking (tables, receipts, bar charts)."""
from __future__ import annotations

import pytest

from organ.graph.perception_crosscheck import (
    crosscheck_chart_bar_ratios,
    crosscheck_table_totals,
    crosscheck_visual_numeric,
)
from organ.graph.turn_graph import TurnGraph


def _make_table_consistent_cases() -> list[tuple[str, list[list[float]], list[float], list[float], float]]:
    cases = []
    for idx in range(20):
        nrows = 2 + (idx % 4)
        ncols = 2 + ((idx // 4) % 4)
        base = 10.0 + idx * 3.75
        rows = [
            [round(base + r * 4.25 + c * 1.15 + ((r + c + idx) % 7) * 0.33, 2) for c in range(ncols)]
            for r in range(nrows)
        ]
        row_totals = [round(sum(r), 2) for r in rows]
        col_totals = [round(sum(rows[r][c] for r in range(nrows)), 2) for c in range(ncols)]
        grand_total = round(sum(row_totals), 2)
        cases.append((f"table_ok_{idx}_{nrows}x{ncols}", rows, row_totals, col_totals, grand_total))
    return cases


def _make_table_misread_cases() -> list[tuple[str, list[list[float]], list[float], list[float], float, str]]:
    cases = []
    # 10 row-total misreads (digit perturbations: +50, -30, *10, etc.)
    for idx in range(10):
        rows = [[12.50 + idx, 8.25, 4.10], [9.00, 15.75 + idx * 0.5, 6.20], [3.40, 7.60, 11.00]]
        row_totals = [round(sum(r), 2) for r in rows]
        col_totals = [round(sum(rows[r][c] for r in range(3)), 2) for c in range(3)]
        grand_total = round(sum(row_totals), 2)
        target_row = idx % 3
        row_totals[target_row] = round(row_totals[target_row] + (5.0 if idx % 2 == 0 else -3.0), 2)
        cases.append((f"table_row_misread_{idx}", rows, row_totals, col_totals, grand_total, "row"))
    # 10 col-total misreads
    for idx in range(10):
        rows = [[21.0 + idx, 14.5, 9.25], [18.75, 22.0, 11.5 + idx * 0.25]]
        row_totals = [round(sum(r), 2) for r in rows]
        col_totals = [round(sum(rows[r][c] for r in range(2)), 2) for c in range(3)]
        grand_total = round(sum(row_totals), 2)
        target_col = idx % 3
        col_totals[target_col] = round(col_totals[target_col] + (10.0 if idx % 2 == 0 else -6.0), 2)
        cases.append((f"table_col_misread_{idx}", rows, row_totals, col_totals, grand_total, "col"))
    # 5 grand-total misreads
    for idx in range(5):
        rows = [[100.0 + idx * 10, 50.25], [75.50, 24.25]]
        row_totals = [round(sum(r), 2) for r in rows]
        col_totals = [round(sum(rows[r][c] for r in range(2)), 2) for c in range(2)]
        grand_total = round(sum(row_totals) + (20.0 + idx), 2)
        cases.append((f"table_grand_misread_{idx}", rows, row_totals, col_totals, grand_total, "grand_total"))
    return cases


def _make_receipt_cases() -> list[tuple[str, list[float], float, bool]]:
    cases = []
    # 10 consistent receipts
    for idx in range(10):
        items = [round(2.99 + i * 1.45 + idx * 0.37, 2) for i in range(3 + (idx % 5))]
        total = round(sum(items), 2)
        cases.append((f"receipt_ok_{idx}", items, total, True))
    # 10 misread-digit receipts (e.g. 8 misread as 3, 1 as 7, decimal shift)
    for idx in range(10):
        items = [round(4.50 + i * 2.15 + idx * 0.5, 2) for i in range(3 + (idx % 4))]
        delta = [5.0, -3.0, 10.0, -0.50, 100.0, -4.0, 6.0, -2.0, 8.0, -1.0][idx]
        total = round(sum(items) + delta, 2)
        cases.append((f"receipt_misread_{idx}", items, total, False))
    return cases


def _make_chart_consistent_cases() -> list[tuple[str, list[float], list[float], list[str]]]:
    cases = []
    for idx in range(20):
        n_bars = 3 + (idx % 6)
        scale = [0.5, 1.0, 2.5, 10.0, 0.25][idx % 5]
        heights = [20.0 + (i + 1) * (15.0 + idx * 1.5) for i in range(n_bars)]
        # Small realistic pixel quantization jitter (<= 2%)
        values = [round(h * scale * (1.0 + (((i + idx) % 3) - 1) * 0.01), 2) for i, h in enumerate(heights)]
        labels = [f"Cat{i}" for i in range(n_bars)]
        cases.append((f"chart_ok_{idx}_{n_bars}bars", values, heights, labels))
    return cases


def _make_chart_misread_cases() -> list[tuple[str, list[float], list[float], list[str], int]]:
    cases = []
    # 20 single-bar misread digits (e.g., 85->35, 120->720, 40->4)
    for idx in range(20):
        n_bars = 4 + (idx % 4)
        scale = [0.5, 1.0, 2.0, 5.0][idx % 4]
        heights = [30.0 + i * 25.0 for i in range(n_bars)]
        values = [round(h * scale, 2) for h in heights]
        bad_idx = idx % n_bars
        factor = [0.45, 2.5, 0.1, 1.6, 0.65][idx % 5]
        values[bad_idx] = round(values[bad_idx] * factor, 2)
        labels = [f"Series{i}" for i in range(n_bars)]
        cases.append((f"chart_misread_{idx}", values, heights, labels, bad_idx))
    # 5 zero-height bar with nonzero OCR value
    for idx in range(5):
        heights = [0.0, 40.0, 80.0, 120.0]
        values = [15.0 + idx * 5.0, 40.0, 80.0, 120.0]
        labels = ["ZeroBar", "B", "C", "D"]
        cases.append((f"chart_zero_height_misread_{idx}", values, heights, labels, 0))
    return cases


@pytest.mark.parametrize(
    "case_id,rows,row_totals,col_totals,grand_total",
    _make_table_consistent_cases(),
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_table_totals_consistent(case_id, rows, row_totals, col_totals, grand_total):
    g = TurnGraph()
    misses = crosscheck_table_totals(
        g,
        rows=rows,
        row_totals=row_totals,
        col_totals=col_totals,
        grand_total=grand_total,
    )
    assert misses == [], f"{case_id} unexpectedly flagged: {misses}"


@pytest.mark.parametrize(
    "case_id,rows,row_totals,col_totals,grand_total,expected_axis",
    _make_table_misread_cases(),
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_table_totals_misread_commits_miss(case_id, rows, row_totals, col_totals, grand_total, expected_axis):
    g = TurnGraph()
    req_id = g.request(f"verify {case_id}")
    misses = crosscheck_table_totals(
        g,
        rows=rows,
        row_totals=row_totals,
        col_totals=col_totals,
        grand_total=grand_total,
        for_=req_id,
    )
    assert len(misses) >= 1
    nodes = g.nodes(live_only=True)
    axes = {nodes[mid]["data"]["axis"] for mid in misses}
    assert expected_axis in axes
    for mid in misses:
        node = nodes[mid]
        assert node["kind"] == "miss"
        assert node["data"]["kind"] == "table_total_mismatch"
        assert node["data"]["status"] == "needs_recheck"
        assert node["data"]["action"] == "zoom_crop_reread"


@pytest.mark.parametrize(
    "case_id,items,reported_total,is_consistent",
    _make_receipt_cases(),
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_receipt_totals(case_id, items, reported_total, is_consistent):
    g = TurnGraph()
    misses = crosscheck_table_totals(
        g,
        rows=[[v] for v in items],
        grand_total=reported_total,
    )
    if is_consistent:
        assert misses == [], f"{case_id} unexpectedly flagged"
    else:
        assert len(misses) == 1
        node = g.nodes(live_only=True)[misses[0]]
        assert node["kind"] == "miss"
        assert node["data"]["axis"] == "grand_total"
        assert node["data"]["action"] == "zoom_crop_reread"


@pytest.mark.parametrize(
    "case_id,values,heights,labels",
    _make_chart_consistent_cases(),
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_chart_bar_ratios_consistent(case_id, values, heights, labels):
    g = TurnGraph()
    misses = crosscheck_chart_bar_ratios(g, values=values, bar_heights=heights, labels=labels)
    assert misses == [], f"{case_id} unexpectedly flagged: {misses}"


@pytest.mark.parametrize(
    "case_id,values,heights,labels,bad_idx",
    _make_chart_misread_cases(),
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_chart_bar_ratios_misread_commits_miss(case_id, values, heights, labels, bad_idx):
    g = TurnGraph()
    req_id = g.request(f"verify {case_id}")
    misses = crosscheck_chart_bar_ratios(
        g,
        values=values,
        bar_heights=heights,
        labels=labels,
        for_=req_id,
    )
    assert len(misses) >= 1
    nodes = g.nodes(live_only=True)
    flagged_indices = {nodes[mid]["data"]["index"] for mid in misses}
    assert bad_idx in flagged_indices
    for mid in misses:
        node = nodes[mid]
        assert node["kind"] == "miss"
        assert node["data"]["kind"] == "chart_bar_ratio_mismatch"
        assert node["data"]["status"] == "needs_recheck"
        assert node["data"]["action"] == "zoom_crop_reread"


def test_unified_visual_numeric_crosscheck_blocks_on_any_failure():
    g = TurnGraph()
    req_id = g.request("audit invoice and chart")
    ev_id = g.add(
        "evidence",
        {"source": "ocr", "value": 42.0, "confidence": 0.62},
        move="ocr:read",
        for_=req_id,
    )
    allowed, misses = crosscheck_visual_numeric(
        g,
        table={"rows": [[10.0, 20.0], [5.0, 7.0]], "grand_total": 99.0, "parent_ids": (ev_id,)},
        chart={"values": [10.0, 20.0, 95.0], "bar_heights": [10.0, 20.0, 30.0], "parent_ids": (ev_id,)},
        for_=req_id,
    )
    assert allowed is False
    assert len(misses) == 3
    nodes = g.nodes(live_only=True)
    kinds = {nodes[mid]["data"]["kind"] for mid in misses}
    assert kinds == {"perception_low_confidence", "table_total_mismatch", "chart_bar_ratio_mismatch"}


def test_unified_visual_numeric_crosscheck_allows_clean_inputs():
    g = TurnGraph()
    req_id = g.request("audit clean invoice and chart")
    g.add(
        "evidence",
        {"source": "ocr", "value": 42.0, "confidence": 0.96},
        move="ocr:read",
        for_=req_id,
    )
    allowed, misses = crosscheck_visual_numeric(
        g,
        table={"rows": [[10.0, 20.0], [5.0, 7.0]], "row_totals": [30.0, 12.0], "grand_total": 42.0},
        chart={"values": [10.0, 20.0, 30.0], "bar_heights": [10.0, 20.0, 30.0]},
        for_=req_id,
    )
    assert allowed is True
    assert misses == []
