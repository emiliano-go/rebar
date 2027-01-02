"""Graph-native organ moves: symbolic math/proofs, temporal memory, and tabular analyst."""
from __future__ import annotations

import logging
import re
from typing import Any

import sympy

from core_py import attest
from organ.graph.analyst_organ import extract_grounded_span, select_table_cells
from organ.graph.big_loop import Move, Obs
from organ.graph.math_organ import differentiate, integrate_verified, solve_eq
from organ.graph.math_proof_loop import prove_symbolic_goal
from organ.graph.memory_supersede import (
    TemporalMemoryStore,
    _lexical_overlap_score,
    resolve_relative_dates,
)

from .base import Turn

_LOG = logging.getLogger("rebar.loop_moves.graph_organs")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")


def _clean_expr(raw: str) -> str:
    return raw.strip().rstrip("?.!").replace("^", "**")


def _extract_var(tokens: list[str], default: str = "x") -> tuple[str, list[str]]:
    if len(tokens) >= 2 and len(tokens[-1]) == 2 and tokens[-1].lower().startswith("d") and tokens[-1][1].isalpha():
        return tokens[-1][1], tokens[:-1]
    return default, tokens


def _parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [ln.strip() for ln in text.splitlines() if _TABLE_ROW_RE.match(ln)]
    if len(lines) < 2:
        return [], []
    rows: list[list[str]] = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if all(re.fullmatch(r"[-:\s]+", c) for c in cells if c):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return [], []
    return rows[0], rows[1:]


def moves(turn: Turn) -> dict[str, Move]:
    def math_organ(part: str, state: Any) -> Obs | None:
        text = part.strip()
        if not text:
            return None
        tokens = text.split()
        head = tokens[0].lower() if tokens else ""

        if head == "integrate" and len(tokens) >= 2:
            var, body = _extract_var(tokens[1:])
            expr = _clean_expr(" ".join(body))
            try:
                res = integrate_verified(expr, var, graph=state.graph, move="math_organ")
            except (ValueError, TypeError, sympy.SympifyError) as exc:
                _LOG.debug("math_organ integrate skipped: %s", exc)
                return None
            ans = f"Integral of {expr} d{var} = {res['symbolic']} + C"
            attest.read("math_organ", ans)
            return Obs("done", ans, data={"trace": "MathOrgan: integrate", "result": {"status": "done", **res}})

        if head == "differentiate" and len(tokens) >= 2:
            var, body = _extract_var(tokens[1:])
            expr = _clean_expr(" ".join(body))
            try:
                res = differentiate(expr, var, graph=state.graph, move="math_organ")
            except (ValueError, TypeError, sympy.SympifyError) as exc:
                _LOG.debug("math_organ differentiate skipped: %s", exc)
                return None
            ans = f"d/d{var}({expr}) = {res['symbolic']}"
            attest.read("math_organ", ans)
            return Obs("done", ans, data={"trace": "MathOrgan: differentiate", "result": {"status": "done", **res}})

        if head == "solve" and "=" in text:
            eq = _clean_expr(" ".join(tokens[1:]))
            var = "x"
            try:
                res = solve_eq(eq, var, graph=state.graph, move="math_organ")
            except (ValueError, TypeError, sympy.SympifyError) as exc:
                _LOG.debug("math_organ solve skipped: %s", exc)
                return None
            ans = f"Solutions for {var}: {res['symbolic']}"
            attest.read("math_organ", ans)
            return Obs("done", ans, data={"trace": "MathOrgan: solve", "result": {"status": "done", **res}})

        if head == "prove" and "=" in text:
            body = " ".join(tokens[1:])
            sep = "==" if "==" in body else "="
            lhs_raw, rhs_raw = body.split(sep, 1)
            lhs, rhs = _clean_expr(lhs_raw), _clean_expr(rhs_raw)
            try:
                res = prove_symbolic_goal(lhs, rhs, state.graph, move="math_proof_loop")
            except (ValueError, TypeError, sympy.SympifyError) as exc:
                _LOG.debug("math_proof_loop skipped: %s", exc)
                return None
            if res.get("verified"):
                ans = f"Verified: {lhs} == {rhs}"
                attest.read("math_proof_loop", ans)
                return Obs("done", ans, data={"trace": "MathProofLoop: verified", "result": {"status": "done", **res}})
        return None

    def temporal_memory(part: str, state: Any) -> Obs | None:
        messages = list(turn.original or ())
        if len(messages) < 2:
            return None
        user_turns = [
            str(m.get("content") or "").strip()
            for m in messages[:-1]
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
        ]
        if not user_turns:
            return None

        store = TemporalMemoryStore(state.graph)
        anchor = ""
        for idx_i, ut in enumerate(user_turns):
            m_date = _ISO_DATE_RE.search(ut)
            if m_date:
                anchor = m_date.group(0)
            resolved = resolve_relative_dates(ut, anchor) if anchor else ut
            store.upsert_fact(
                entity="conversation",
                attribute=f"turn_{idx_i}",
                value=resolved,
                graph=state.graph,
                ts=idx_i,
                move="temporal_memory",
            )

        query = resolve_relative_dates(part.strip(), anchor) if anchor else part.strip()
        live = store.query_live_facts(graph=state.graph)
        if not live:
            return None
        scored = sorted(
            ((_lexical_overlap_score(query, str(f.get("value") or "")), f) for f in live),
            key=lambda pair: pair[0],
            reverse=True,
        )
        best_score, top = scored[0]
        if best_score < 0.25:
            return None
        ans = str(top.get("value") or "").strip()
        if not ans:
            return None
        attest.read("temporal_memory", ans)
        return Obs(
            "done",
            ans,
            data={"trace": "TemporalMemory: recall", "result": {"status": "done", "match": top, "score": best_score}},
        )

    def analyst_organ(part: str, state: Any) -> Obs | None:
        headers, rows = _parse_markdown_table(part)
        if not headers or not rows:
            return None
        selected = select_table_cells(part, headers, rows)
        if selected:
            ans = "; ".join(f"{c['column']}={c['value']}" for c in selected[:5])
        else:
            ans = extract_grounded_span(part, [" | ".join(r) for r in rows])
        if not ans:
            return None
        attest.read("analyst_organ", ans)
        return Obs(
            "done",
            ans,
            data={"trace": "AnalystOrgan: table", "result": {"status": "done", "cells": selected}},
        )

    return {
        "math_organ": Move("math_organ", math_organ),
        "temporal_memory": Move("temporal_memory", temporal_memory),
        "analyst_organ": Move("analyst_organ", analyst_organ),
    }
