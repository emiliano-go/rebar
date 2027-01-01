# Proven in proofs/RebarWriter.lean
"""Deterministic cross-check gate for OCR/HTR/audio numeric nodes."""
from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from organ.graph.turn_graph import TurnGraph

_PERCEPTION_SOURCES = frozenset({"ocr", "htr", "audio", "vision", "perception"})
_NUMERIC_KEYS = ("value", "text", "digits", "number", "raw")


def _extract_numeric_payload(data: dict) -> str | int | float | None:
    for key in _NUMERIC_KEYS:
        if key in data and data[key] is not None:
            val = data[key]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return val
            if isinstance(val, str) and any(ch.isdigit() for ch in val):
                return val
    return None


def _is_perception_node(move: str, data: dict) -> bool:
    source = str(data.get("source", "")).lower()
    if source in _PERCEPTION_SOURCES:
        return True
    move_lower = move.lower()
    return any(move_lower.startswith(prefix) for prefix in _PERCEPTION_SOURCES)


def crosscheck_numeric_nodes(
    graph: TurnGraph,
    *,
    confidence_threshold: float = 0.85,
    for_: str = "",
    move: str = "perception_crosscheck",
) -> list[str]:
    """Flag live OCR/HTR/audio numeric nodes with confidence < threshold as miss (needs_recheck)."""
    miss_ids: list[str] = []
    for nid, node in list(graph.nodes(live_only=True).items()):
        if node.get("kind") not in ("evidence", "value"):
            continue
        data = node.get("data", {})
        if not _is_perception_node(node.get("move", ""), data):
            continue
        raw_val = _extract_numeric_payload(data)
        if raw_val is None:
            continue
        conf = data.get("confidence")
        if conf is None:
            continue
        conf_val = float(conf)
        if conf_val < confidence_threshold:
            miss_id = graph.add(
                "miss",
                {
                    "status": "needs_recheck",
                    "kind": "perception_low_confidence",
                    "source_node": nid,
                    "source": data.get("source", "perception"),
                    "confidence": conf_val,
                    "threshold": confidence_threshold,
                    "raw_value": raw_val,
                },
                move=f"{move}:recheck",
                for_=for_,
                parents=(nid,),
            )
            miss_ids.append(miss_id)
    return miss_ids


def gate_numeric_execution(
    graph: TurnGraph,
    *,
    confidence_threshold: float = 0.85,
    for_: str = "",
    move: str = "perception_crosscheck",
) -> tuple[bool, list[str]]:
    """Return (allowed, miss_ids). Blocks downstream Python/SymPy if any numeric node needs recheck."""
    miss_ids = crosscheck_numeric_nodes(
        graph,
        confidence_threshold=confidence_threshold,
        for_=for_,
        move=move,
    )
    return len(miss_ids) == 0, miss_ids


def _mismatch(expected: float, reported: float, abs_tol: float, rel_tol: float) -> bool:
    limit = max(abs_tol, rel_tol * max(abs(expected), abs(reported)))
    return abs(expected - reported) > limit


def crosscheck_table_totals(
    graph: TurnGraph,
    *,
    rows: Sequence[Sequence[float | int]] = (),
    row_totals: Sequence[float | int | None] | None = None,
    col_totals: Sequence[float | int | None] | None = None,
    grand_total: float | int | None = None,
    abs_tol: float = 0.02,
    rel_tol: float = 1e-4,
    parent_ids: tuple[str, ...] = (),
    for_: str = "",
    move: str = "perception_crosscheck",
) -> list[str]:
    """Cross-check OCR table row, column, and grand totals; commit miss nodes on discrepancy."""
    miss_ids: list[str] = []
    grid = [[float(cell) for cell in row] for row in rows]

    def _emit(axis: str, index: int | None, expected: float, reported: float) -> None:
        miss_id = graph.add(
            "miss",
            {
                "status": "needs_recheck",
                "kind": "table_total_mismatch",
                "axis": axis,
                "index": index,
                "expected": round(expected, 6),
                "reported": round(reported, 6),
                "delta": round(reported - expected, 6),
                "action": "zoom_crop_reread",
            },
            move=f"{move}:table_total",
            for_=for_,
            parents=parent_ids,
        )
        miss_ids.append(miss_id)

    if row_totals is not None:
        for i, rep in enumerate(row_totals):
            if rep is None or i >= len(grid):
                continue
            exp = sum(grid[i])
            if _mismatch(exp, float(rep), abs_tol, rel_tol):
                _emit("row", i, exp, float(rep))

    if col_totals is not None and grid:
        ncols = max(len(r) for r in grid)
        for j, rep in enumerate(col_totals):
            if rep is None or j >= ncols:
                continue
            exp = sum(r[j] for r in grid if j < len(r))
            if _mismatch(exp, float(rep), abs_tol, rel_tol):
                _emit("col", j, exp, float(rep))

    if grand_total is not None and grid:
        exp = sum(sum(r) for r in grid)
        if _mismatch(exp, float(grand_total), abs_tol, rel_tol):
            _emit("grand_total", None, exp, float(grand_total))

    return miss_ids


def crosscheck_chart_bar_ratios(
    graph: TurnGraph,
    *,
    values: Sequence[float | int],
    bar_heights: Sequence[float | int],
    labels: Sequence[str] | None = None,
    rel_tol: float = 0.08,
    min_height: float = 1.0,
    parent_ids: tuple[str, ...] = (),
    for_: str = "",
    move: str = "perception_crosscheck",
) -> list[str]:
    """Cross-check chart bar-height ratios against reported OCR values; commit miss nodes on discrepancy."""
    miss_ids: list[str] = []
    n = min(len(values), len(bar_heights))
    if n < 2:
        return miss_ids

    vals = [float(v) for v in values[:n]]
    heights = [float(h) for h in bar_heights[:n]]
    scales = [v / h for v, h in zip(vals, heights) if h >= min_height and v > 0.0]
    if not scales:
        return miss_ids
    consensus_scale = float(median(scales))

    for i, (val, h) in enumerate(zip(vals, heights)):
        lbl = labels[i] if labels and i < len(labels) else f"bar_{i}"
        expected = consensus_scale * max(0.0, h)
        if h < min_height:
            if abs(val) > max(1e-6, rel_tol * consensus_scale * min_height):
                rel_err = 1.0
                miss_ids.append(
                    graph.add(
                        "miss",
                        {
                            "status": "needs_recheck",
                            "kind": "chart_bar_ratio_mismatch",
                            "index": i,
                            "label": lbl,
                            "reported": val,
                            "expected_from_height": round(expected, 6),
                            "bar_height": h,
                            "rel_error": rel_err,
                            "action": "zoom_crop_reread",
                        },
                        move=f"{move}:chart_ratio",
                        for_=for_,
                        parents=parent_ids,
                    )
                )
            continue
        denom = max(abs(expected), abs(val), 1e-9)
        rel_err = abs(val - expected) / denom
        if rel_err > rel_tol:
            miss_ids.append(
                graph.add(
                    "miss",
                    {
                        "status": "needs_recheck",
                        "kind": "chart_bar_ratio_mismatch",
                        "index": i,
                        "label": lbl,
                        "reported": val,
                        "expected_from_height": round(expected, 6),
                        "bar_height": h,
                        "rel_error": round(rel_err, 6),
                        "action": "zoom_crop_reread",
                    },
                    move=f"{move}:chart_ratio",
                    for_=for_,
                    parents=parent_ids,
                )
            )
    return miss_ids


def crosscheck_visual_numeric(
    graph: TurnGraph,
    *,
    table: dict | None = None,
    chart: dict | None = None,
    confidence_threshold: float = 0.85,
    for_: str = "",
    move: str = "perception_crosscheck",
) -> tuple[bool, list[str]]:
    """Run all visual numeric cross-checks (confidence, table totals, chart bar ratios)."""
    miss_ids = crosscheck_numeric_nodes(
        graph,
        confidence_threshold=confidence_threshold,
        for_=for_,
        move=move,
    )
    if table is not None:
        miss_ids.extend(crosscheck_table_totals(graph, for_=for_, move=move, **table))
    if chart is not None:
        miss_ids.extend(crosscheck_chart_bar_ratios(graph, for_=for_, move=move, **chart))
    return len(miss_ids) == 0, miss_ids
