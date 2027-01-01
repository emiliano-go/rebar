# Proven in proofs/RebarWriter.lean
"""Artifact Diffing Organelle: deterministic diff for texts/contracts, CSV/tables, and dicts.

Emits `added`, `removed`, `changed` evidence nodes with `[S1]`/`[S2]` provenance into `TurnGraph`,
preserving RebarWriter.lean's append-only and live-node provenance invariants.
"""
from __future__ import annotations

import csv
import difflib
import io
from typing import Any

from organ.graph.turn_graph import TurnGraph


def _emit_diff_node(
    graph: TurnGraph,
    diff_kind: str,
    key: str,
    s1_val: Any,
    s2_val: Any,
    *,
    for_: str = "",
    move: str = "diff",
) -> str:
    """Append a single diff evidence node with [S1]/[S2] provenance."""
    provenance = []
    if diff_kind in ("removed", "changed"):
        provenance.append("[S1]")
    if diff_kind in ("added", "changed"):
        provenance.append("[S2]")
    data = {
        "diff_kind": diff_kind,
        "key": key,
        "s1": s1_val,
        "s2": s2_val,
        "provenance": provenance,
        "summary": f"{diff_kind} {key}: [S1]={s1_val!r} -> [S2]={s2_val!r}",
    }
    return graph.add("evidence", data, move=move, for_=for_)


def diff_dicts(
    graph: TurnGraph,
    d1: dict[str, Any],
    d2: dict[str, Any],
    *,
    prefix: str = "",
    for_: str = "",
    move: str = "diff",
) -> list[str]:
    """Deterministically diff two dicts, emitting added/removed/changed nodes."""
    emitted: list[str] = []
    all_keys = sorted(set(d1.keys()) | set(d2.keys()))
    for k in all_keys:
        path = f"{prefix}.{k}" if prefix else str(k)
        if k not in d1:
            emitted.append(_emit_diff_node(graph, "added", path, None, d2[k], for_=for_, move=move))
        elif k not in d2:
            emitted.append(_emit_diff_node(graph, "removed", path, d1[k], None, for_=for_, move=move))
        elif isinstance(d1[k], dict) and isinstance(d2[k], dict):
            emitted.extend(diff_dicts(graph, d1[k], d2[k], prefix=path, for_=for_, move=move))
        elif d1[k] != d2[k]:
            emitted.append(_emit_diff_node(graph, "changed", path, d1[k], d2[k], for_=for_, move=move))
    return emitted


def diff_texts(
    graph: TurnGraph,
    text1: str,
    text2: str,
    *,
    for_: str = "",
    move: str = "diff",
) -> list[str]:
    """Deterministically diff two texts/contracts line by line."""
    lines1 = text1.splitlines()
    lines2 = text2.splitlines()
    matcher = difflib.SequenceMatcher(None, lines1, lines2)
    emitted: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        key = f"lines[{i1}:{i2}]->[{j1}:{j2}]"
        s1_chunk = "\n".join(lines1[i1:i2]) if i1 < i2 else None
        s2_chunk = "\n".join(lines2[j1:j2]) if j1 < j2 else None
        if tag == "insert":
            emitted.append(_emit_diff_node(graph, "added", key, None, s2_chunk, for_=for_, move=move))
        elif tag == "delete":
            emitted.append(_emit_diff_node(graph, "removed", key, s1_chunk, None, for_=for_, move=move))
        elif tag == "replace":
            emitted.append(_emit_diff_node(graph, "changed", key, s1_chunk, s2_chunk, for_=for_, move=move))
    return emitted


def _parse_csv(raw: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    reader = csv.DictReader(io.StringIO(raw.strip()))
    return list(reader)


def diff_tables(
    graph: TurnGraph,
    table1: str | list[dict[str, Any]],
    table2: str | list[dict[str, Any]],
    *,
    key_col: str | None = None,
    for_: str = "",
    move: str = "diff",
) -> list[str]:
    """Deterministically diff two CSV strings or lists of row dicts."""
    rows1 = _parse_csv(table1)
    rows2 = _parse_csv(table2)
    emitted: list[str] = []

    if key_col is not None:
        map1 = {str(r[key_col]): r for r in rows1}
        map2 = {str(r[key_col]): r for r in rows2}
        for k in sorted(set(map1.keys()) | set(map2.keys())):
            if k not in map1:
                emitted.append(_emit_diff_node(graph, "added", f"row[{k}]", None, map2[k], for_=for_, move=move))
            elif k not in map2:
                emitted.append(_emit_diff_node(graph, "removed", f"row[{k}]", map1[k], None, for_=for_, move=move))
            elif map1[k] != map2[k]:
                emitted.extend(diff_dicts(graph, map1[k], map2[k], prefix=f"row[{k}]", for_=for_, move=move))
        return emitted

    max_len = max(len(rows1), len(rows2))
    for i in range(max_len):
        if i >= len(rows1):
            emitted.append(_emit_diff_node(graph, "added", f"row[{i}]", None, rows2[i], for_=for_, move=move))
        elif i >= len(rows2):
            emitted.append(_emit_diff_node(graph, "removed", f"row[{i}]", rows1[i], None, for_=for_, move=move))
        elif rows1[i] != rows2[i]:
            emitted.extend(diff_dicts(graph, rows1[i], rows2[i], prefix=f"row[{i}]", for_=for_, move=move))
    return emitted


def diff_artifacts(
    graph: TurnGraph,
    s1: Any,
    s2: Any,
    *,
    kind: str | None = None,
    key_col: str | None = None,
    for_: str = "",
    move: str = "diff",
) -> list[str]:
    """Dispatch deterministic diffing for dicts, tables/CSVs, or texts."""
    if kind == "dict" or (kind is None and isinstance(s1, dict) and isinstance(s2, dict)):
        return diff_dicts(graph, s1, s2, for_=for_, move=move)
    if kind == "table" or (kind is None and isinstance(s1, list) and isinstance(s2, list)):
        return diff_tables(graph, s1, s2, key_col=key_col, for_=for_, move=move)
    return diff_texts(graph, str(s1), str(s2), for_=for_, move=move)
