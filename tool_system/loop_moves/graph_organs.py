"""Graph-native organ moves: symbolic math/proofs, temporal memory, and tabular analyst."""
from __future__ import annotations

import csv
import io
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
    _parse_anchor_date,
    resolve_relative_dates,
)

from .base import Turn

_LOG = logging.getLogger("rebar.loop_moves.graph_organs")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_NUMERIC_CELL_RE = re.compile(r"^\s*[$€£¥+-]?\d[\d,]*(?:\.\d+)?%?\s*$")
_LATEX_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_LATEX_SQRT_RE = re.compile(r"\\sqrt\{([^{}]+)\}")
_LATEX_INT_RE = re.compile(r"\\int\s*(.+?)\s*d([a-zA-Z])\b")
_LATEX_DIFF_RE = re.compile(r"\\frac\{d\}\{d([a-zA-Z])\}\s*\(?([^)]+)\)?")
_MATH_SPAN_RE = re.compile(r"\$\$(.+?)\$\$|\$([^$]+)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)")
_IMPLICIT_MUL_RE = re.compile(r"(\d)([a-zA-Z])")
_STANDALONE_EQ_RE = re.compile(r"(?<![a-zA-Z0-9_])([a-zA-Z0-9_()+\-*/^.\s]+=\s*[a-zA-Z0-9_()+\-*/^.\s]+)")
_CONTEXT_HEADER_RE = re.compile(r"^\s*[A-Za-z_]+\s*:\s*$")
_QUESTION_PREFIX_RE = re.compile(r"^\s*q(?:uestion)?\s*:\s*", re.IGNORECASE)
_SPEAKER_OR_TS_RE = re.compile(r"^\s*(?:\[[^\]]+\]|[A-Z][a-z]+\s*:)")
_DATE_ANCHOR_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}\b")
_VERB_INTEGRATE_RE = re.compile(r"\bintegrate\s+(.+)", re.IGNORECASE)
_VERB_DIFF_RE = re.compile(r"\bdifferentiate\s+(.+)", re.IGNORECASE)
_VERB_SOLVE_RE = re.compile(r"\bsolve(?:\s+for\s+([a-zA-Z]))?\s*:?\s*(.+)", re.IGNORECASE)
_VERB_PROVE_RE = re.compile(r"\bprove\s+(?:that\s+)?(.+)", re.IGNORECASE)


def _find_anchor_date(text: str) -> str:
    m = _ISO_DATE_RE.search(text)
    if m:
        return m.group(0)
    cleaned = text.replace("[", " ").replace("]", " ")
    toks = cleaned.split()
    for n in (3, 1):
        for i in range(len(toks) - n + 1):
            cand = " ".join(toks[i : i + n]).strip(".,;:()")
            if _parse_anchor_date(cand) is not None:
                return cand
    return ""


def _clean_expr(raw: str) -> str:
    s = raw.strip().rstrip("?.!;:,")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    for _ in range(3):
        s_new = _LATEX_FRAC_RE.sub(r"((\1)/(\2))", s)
        s_new = _LATEX_SQRT_RE.sub(r"sqrt(\1)", s_new)
        if s_new == s:
            break
        s = s_new
    s = s.replace("$", "").replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.replace("^", "**")
    s = _IMPLICIT_MUL_RE.sub(r"\1*\2", s)
    return s.strip()


def _extract_var(tokens: list[str], default: str = "x") -> tuple[str, list[str]]:
    if len(tokens) >= 2 and len(tokens[-1]) == 2 and tokens[-1].lower().startswith("d") and tokens[-1][1].isalpha():
        return tokens[-1][1], tokens[:-1]
    return default, tokens


def _infer_var(expr: str, default: str = "x") -> str:
    try:
        if "=" in expr:
            lhs, rhs = expr.split("=", 1)
            syms = sympy.sympify(lhs).free_symbols | sympy.sympify(rhs).free_symbols
        else:
            syms = sympy.sympify(expr).free_symbols
        if len(syms) == 1:
            return str(next(iter(syms)))
    except (ValueError, TypeError, sympy.SympifyError):
        pass
    return default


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


def _parse_delimited_table(text: str, delimiter: str) -> tuple[list[str], list[list[str]]]:
    candidates: list[list[str]] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or delimiter not in ln:
            continue
        try:
            row = [c.strip() for c in next(csv.reader(io.StringIO(ln), delimiter=delimiter))]
        except csv.Error:
            continue
        if len(row) >= 2:
            candidates.append(row)
    if len(candidates) < 2:
        return [], []
    width = len(candidates[0])
    aligned = [r for r in candidates if len(r) == width]
    if len(aligned) < 2:
        return [], []
    data_rows = aligned[1:]
    if delimiter == "," and not any(_NUMERIC_CELL_RE.match(c) for r in data_rows for c in r):
        return [], []
    return aligned[0], data_rows


def _parse_whitespace_table(text: str) -> tuple[list[str], list[list[str]]]:
    candidates: list[list[str]] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in _MULTI_SPACE_RE.split(ln) if p.strip()]
        if len(parts) >= 2:
            candidates.append(parts)
    if len(candidates) < 2:
        return [], []
    width = len(candidates[0])
    aligned = [r for r in candidates if len(r) == width]
    if len(aligned) < 2:
        return [], []
    data_rows = aligned[1:]
    if not any(_NUMERIC_CELL_RE.match(c) for r in data_rows for c in r):
        return [], []
    return aligned[0], data_rows


def _parse_table(text: str) -> tuple[list[str], list[list[str]]]:
    for parser in (
        _parse_markdown_table,
        lambda t: _parse_delimited_table(t, "|"),
        lambda t: _parse_delimited_table(t, "\t"),
        lambda t: _parse_delimited_table(t, ","),
        _parse_whitespace_table,
    ):
        headers, rows = parser(text)
        if headers and rows:
            return headers, rows
    return [], []


def _extract_embedded_context(text: str) -> tuple[list[str], str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return [], ""
    last = lines[-1]
    is_question = bool(_QUESTION_PREFIX_RE.match(last) or last.endswith("?"))
    if not is_question:
        return [], ""
    ctx_lines = [ln for ln in lines[:-1] if not _CONTEXT_HEADER_RE.match(ln)]
    if not ctx_lines:
        return [], ""
    has_temporal_or_dialog = any(
        _SPEAKER_OR_TS_RE.search(ln) or _DATE_ANCHOR_RE.search(ln) for ln in ctx_lines
    )
    if not has_temporal_or_dialog:
        return [], ""
    question = _QUESTION_PREFIX_RE.sub("", last).strip()
    return ctx_lines, question


def moves(turn: Turn) -> dict[str, Move]:
    def _run_integrate(expr_raw: str, var: str, state: Any) -> Obs | None:
        expr = _clean_expr(expr_raw)
        if not expr:
            return None
        try:
            res = integrate_verified(expr, var, graph=state.graph, move="math_organ")
        except (ValueError, TypeError, sympy.SympifyError) as exc:
            _LOG.debug("math_organ integrate skipped: %s", exc)
            return None
        ans = f"Integral of {expr} d{var} = {res['symbolic']} + C"
        attest.read("math_organ", ans)
        return Obs("done", ans, data={"trace": "MathOrgan: integrate", "result": {"status": "done", **res}})

    def _run_differentiate(expr_raw: str, var: str, state: Any) -> Obs | None:
        expr = _clean_expr(expr_raw)
        if not expr:
            return None
        try:
            res = differentiate(expr, var, graph=state.graph, move="math_organ")
        except (ValueError, TypeError, sympy.SympifyError) as exc:
            _LOG.debug("math_organ differentiate skipped: %s", exc)
            return None
        ans = f"d/d{var}({expr}) = {res['symbolic']}"
        attest.read("math_organ", ans)
        return Obs("done", ans, data={"trace": "MathOrgan: differentiate", "result": {"status": "done", **res}})

    def _run_solve(eq_raw: str, var: str | None, state: Any) -> Obs | None:
        eq = _clean_expr(eq_raw)
        if not eq or "=" not in eq:
            return None
        lhs, rhs = eq.split("=", 1)
        lhs, rhs = lhs.strip(), rhs.strip()
        if not lhs or not rhs:
            return None
        expr = f"({lhs}) - ({rhs})"
        target_var = var or _infer_var(eq)
        try:
            res = solve_eq(expr, target_var, graph=state.graph, move="math_organ")
        except (ValueError, TypeError, sympy.SympifyError, NotImplementedError) as exc:
            _LOG.debug("math_organ solve skipped: %s", exc)
            return None
        sols = res.get("symbolic")
        if not sols or sols == "[]":
            return None
        ans = f"Solutions for {target_var}: {sols}"
        attest.read("math_organ", ans)
        return Obs("done", ans, data={"trace": "MathOrgan: solve", "result": {"status": "done", **res}})

    def _run_prove(body_raw: str, state: Any) -> Obs | None:
        sep = "==" if "==" in body_raw else "="
        if sep not in body_raw:
            return None
        lhs_raw, rhs_raw = body_raw.split(sep, 1)
        lhs, rhs = _clean_expr(lhs_raw), _clean_expr(rhs_raw)
        if not lhs or not rhs:
            return None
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

    def math_organ(part: str, state: Any) -> Obs | None:
        text = part.strip()
        if not text:
            return None

        # 1. Explicit LaTeX integral or derivative anywhere in the prompt
        m_int = _LATEX_INT_RE.search(text)
        if m_int:
            obs = _run_integrate(m_int.group(1), m_int.group(2), state)
            if obs is not None:
                return obs

        m_diff = _LATEX_DIFF_RE.search(text)
        if m_diff:
            obs = _run_differentiate(m_diff.group(2), m_diff.group(1), state)
            if obs is not None:
                return obs

        # 2. Natural-language math verbs anywhere in the prompt
        m_vi = _VERB_INTEGRATE_RE.search(text)
        if m_vi:
            var, body = _extract_var(m_vi.group(1).split())
            obs = _run_integrate(" ".join(body), var, state)
            if obs is not None:
                return obs

        m_vd = _VERB_DIFF_RE.search(text)
        if m_vd:
            var, body = _extract_var(m_vd.group(1).split())
            obs = _run_differentiate(" ".join(body), var, state)
            if obs is not None:
                return obs

        m_vp = _VERB_PROVE_RE.search(text)
        if m_vp:
            obs = _run_prove(m_vp.group(1), state)
            if obs is not None:
                return obs

        m_vs = _VERB_SOLVE_RE.search(text)
        if m_vs:
            obs = _run_solve(m_vs.group(2), m_vs.group(1), state)
            if obs is not None:
                return obs

        # 3. Inline LaTeX math spans ($...$, $$...$$, \[...\], \(...\)) containing an equation
        for m_span in _MATH_SPAN_RE.finditer(text):
            span = next((g for g in m_span.groups() if g is not None), "")
            if "=" in span:
                obs = _run_solve(span, None, state)
                if obs is not None:
                    return obs

        # 4. Standalone algebraic equation anywhere in the prompt (must contain a variable)
        if "=" in text:
            for m_eq in _STANDALONE_EQ_RE.finditer(text):
                cand = m_eq.group(1).strip()
                if any(ch.isalpha() for ch in cand):
                    obs = _run_solve(cand, None, state)
                    if obs is not None:
                        return obs

        return None

    def temporal_memory(part: str, state: Any) -> Obs | None:
        messages = list(turn.original or ())
        context_lines: list[str] = []
        query_raw = part.strip()

        if len(messages) >= 2:
            context_lines = [
                str(m.get("content") or "").strip()
                for m in messages[:-1]
                if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
            ]

        if not context_lines:
            embedded_lines, embedded_q = _extract_embedded_context(part)
            if embedded_lines and embedded_q:
                context_lines = embedded_lines
                query_raw = embedded_q

        if not context_lines or not query_raw:
            return None

        store = TemporalMemoryStore(state.graph)
        anchor = ""
        for idx_i, ut in enumerate(context_lines):
            m_date = _DATE_ANCHOR_RE.search(ut)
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

        query = resolve_relative_dates(query_raw, anchor) if anchor else query_raw
        ranked = store.query_ranked_facts(query, top_k=3, graph=state.graph)
        if not ranked:
            return None
        top = ranked[0]
        best_score = float(top.get("score") or 0.0)
        if best_score < 0.15:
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
        headers, rows = _parse_table(part)
        if not headers or not rows:
            return None
        lines = [ln.strip() for ln in part.splitlines() if ln.strip()]
        query = _QUESTION_PREFIX_RE.sub("", lines[-1]).strip() if lines else part
        selected = select_table_cells(query, headers, rows)
        if selected:
            ans = "; ".join(f"{c['row_label']} {c['col_header']}={c['value']}" for c in selected[:5])
        else:
            ans = extract_grounded_span(query, [" | ".join(r) for r in rows])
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
