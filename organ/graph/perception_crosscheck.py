# Proven in proofs/RebarWriter.lean
"""Deterministic cross-check gate for OCR/HTR/audio numeric nodes."""
from __future__ import annotations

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
