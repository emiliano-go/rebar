# Proven in proofs/RebarWriter.lean
"""Symbolic/Business Math + Lean 4 check hook organ."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
import sympy

from organ.graph.turn_graph import TurnGraph


def _to_symbol(var: str | sympy.Symbol) -> sympy.Symbol:
    return var if isinstance(var, sympy.Symbol) else sympy.Symbol(str(var))


def _to_expr(expr: str | sympy.Expr) -> sympy.Expr:
    return expr if isinstance(expr, sympy.Expr) else sympy.sympify(expr)


def _numeric_or_none(expr: sympy.Expr) -> float | None:
    if getattr(expr, "is_number", False):
        try:
            val = complex(expr.evalf())
            if abs(val.imag) < 1e-12:
                return float(val.real)
        except (TypeError, ValueError):
            return None
    return None


def _commit_math_nodes(
    graph: TurnGraph | None,
    *,
    for_: str,
    move: str,
    value_data: dict[str, Any],
    evidence_text: str,
) -> tuple[str | None, str | None]:
    if graph is None:
        return None, None
    val_id = graph.add("value", value_data, move, for_=for_)
    ev_id = graph.add(
        "evidence",
        {"status": "done", "text": evidence_text, "source_op": value_data.get("op", "math")},
        move,
        for_=for_,
        parents=(val_id,),
    )
    return val_id, ev_id


def integrate_verified(
    expr: str | sympy.Expr,
    var: str | sympy.Symbol,
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Compute indefinite integral and self-verify via differentiation."""
    sym_var = _to_symbol(var)
    sym_expr = _to_expr(expr)
    res = sympy.integrate(sym_expr, sym_var)
    if isinstance(res, sympy.Integral):
        raise ValueError(f"integral_unevaluated: {sym_expr}")
    diff_check = sympy.simplify(sympy.diff(res, sym_var) - sym_expr)
    if diff_check != 0:
        raise ValueError(f"integral_verification_failed: diff={diff_check}")

    num = _numeric_or_none(res)
    latex_str = sympy.latex(res)
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "integrate",
            "expr": str(sym_expr),
            "var": str(sym_var),
            "value": str(res),
            "latex": latex_str,
            "numeric": num,
            "verified": True,
        },
        evidence_text=f"Verified d/d{sym_var}({res}) == {sym_expr}",
    )
    return {
        "symbolic": str(res),
        "latex": latex_str,
        "numeric": num,
        "verified": True,
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def differentiate(
    expr: str | sympy.Expr,
    var: str | sympy.Symbol,
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Compute symbolic derivative."""
    sym_var = _to_symbol(var)
    sym_expr = _to_expr(expr)
    res = sympy.diff(sym_expr, sym_var)
    num = _numeric_or_none(res)
    latex_str = sympy.latex(res)
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "differentiate",
            "expr": str(sym_expr),
            "var": str(sym_var),
            "value": str(res),
            "latex": latex_str,
            "numeric": num,
        },
        evidence_text=f"d/d{sym_var}({sym_expr}) = {res}",
    )
    return {
        "symbolic": str(res),
        "latex": latex_str,
        "numeric": num,
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def summation(
    expr: str | sympy.Expr,
    var: str | sympy.Symbol,
    lower: int | str | sympy.Expr,
    upper: int | str | sympy.Expr,
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Compute symbolic summation over (var, lower, upper)."""
    sym_var = _to_symbol(var)
    sym_expr = _to_expr(expr)
    res = sympy.summation(sym_expr, (sym_var, _to_expr(lower), _to_expr(upper)))
    num = _numeric_or_none(res)
    latex_str = sympy.latex(res)
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "summation",
            "expr": str(sym_expr),
            "var": str(sym_var),
            "value": str(res),
            "latex": latex_str,
            "numeric": num,
        },
        evidence_text=f"sum_{sym_var}={lower}^{upper}({sym_expr}) = {res}",
    )
    return {
        "symbolic": str(res),
        "latex": latex_str,
        "numeric": num,
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def solve_eq(
    expr: str | sympy.Expr,
    var: str | sympy.Symbol,
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Solve symbolic equation expr == 0 for var."""
    sym_var = _to_symbol(var)
    sym_expr = _to_expr(expr)
    sols = sympy.solve(sym_expr, sym_var)
    sym_list = [str(s) for s in sols]
    latex_list = [sympy.latex(s) for s in sols]
    num_list = [_numeric_or_none(s) for s in sols]
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "solve_eq",
            "expr": str(sym_expr),
            "var": str(sym_var),
            "value": ", ".join(sym_list),
            "solutions": sym_list,
            "latex": latex_list,
            "numeric": num_list,
        },
        evidence_text=f"solve({sym_expr} = 0, {sym_var}) -> {sym_list}",
    )
    return {
        "symbolic": sym_list,
        "latex": latex_list,
        "numeric": num_list,
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def npv(
    rate: float,
    cashflows: list[float] | tuple[float, ...],
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Compute Net Present Value using numpy."""
    cf = np.asarray(cashflows, dtype=float)
    if cf.size == 0:
        raise ValueError("empty_cashflows")
    t = np.arange(cf.size, dtype=float)
    val = float(np.sum(cf / ((1.0 + float(rate)) ** t)))
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "npv",
            "rate": float(rate),
            "cashflows": [float(x) for x in cf],
            "numeric": val,
            "value": f"{val:.6f}",
        },
        evidence_text=f"NPV(rate={rate}, n={cf.size}) = {val:.6f}",
    )
    return {
        "npv": val,
        "rate": float(rate),
        "cashflows": [float(x) for x in cf],
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def irr(
    cashflows: list[float] | tuple[float, ...],
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Compute Internal Rate of Return using numpy polynomial roots."""
    cf = np.asarray(cashflows, dtype=float)
    if cf.size < 2:
        raise ValueError("irr_requires_at_least_two_cashflows")
    roots = np.roots(cf)
    real_pos = [
        float(r.real)
        for r in roots
        if abs(r.imag) < 1e-9 and r.real > 0
    ]
    if not real_pos:
        raise ValueError("irr_no_real_positive_root")
    best_u = min(real_pos, key=lambda u: abs(u - 1.0))
    val = float(best_u - 1.0)
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "irr",
            "cashflows": [float(x) for x in cf],
            "numeric": val,
            "value": f"{val:.6f}",
        },
        evidence_text=f"IRR(n={cf.size}) = {val:.6f}",
    )
    return {
        "irr": val,
        "cashflows": [float(x) for x in cf],
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def amortization_schedule(
    principal: float,
    annual_rate: float,
    months: int,
    graph: TurnGraph | None = None,
    for_: str = "",
    move: str = "math_organ",
) -> dict[str, Any]:
    """Compute loan amortization schedule and commit structured table node."""
    if months <= 0:
        raise ValueError("months_must_be_positive")
    if principal < 0:
        raise ValueError("principal_must_be_non_negative")

    r = float(annual_rate) / 12.0
    p = float(principal)
    if r == 0.0:
        payment = p / months
    else:
        factor = (1.0 + r) ** months
        payment = p * r * factor / (factor - 1.0)

    balance = p
    rows: list[dict[str, Any]] = []
    total_interest = 0.0
    for m in range(1, months + 1):
        interest = balance * r
        principal_paid = payment - interest
        if m == months:
            principal_paid = balance
            actual_payment = principal_paid + interest
            balance = 0.0
        else:
            actual_payment = payment
            balance = max(0.0, balance - principal_paid)
        total_interest += interest
        rows.append(
            {
                "month": m,
                "payment": round(actual_payment, 2),
                "principal": round(principal_paid, 2),
                "interest": round(interest, 2),
                "balance": round(balance, 2),
            }
        )

    total_paid = round(p + total_interest, 2)
    val_id, ev_id = _commit_math_nodes(
        graph,
        for_=for_,
        move=move,
        value_data={
            "status": "done",
            "op": "amortization_schedule",
            "kind": "table",
            "title": "Amortization Schedule",
            "columns": ["month", "payment", "principal", "interest", "balance"],
            "rows": rows,
            "numeric": round(payment, 2),
            "value": f"monthly_payment={payment:.2f}, total_interest={total_interest:.2f}",
        },
        evidence_text=(
            f"Amortization(principal={p:.2f}, annual_rate={annual_rate}, months={months}): "
            f"payment={payment:.2f}, total_interest={total_interest:.2f}"
        ),
    )
    return {
        "monthly_payment": round(payment, 2),
        "total_interest": round(total_interest, 2),
        "total_paid": total_paid,
        "schedule": rows,
        "value_node_id": val_id,
        "evidence_node_id": ev_id,
    }


def verify_lean_snippet(code: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """Run Lean 4 on a snippet if installed, or raise RuntimeError('lean_not_installed')."""
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        raise RuntimeError("lean_not_installed")

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as fh:
        fh.write(code)
        tmp_path = fh.name
    try:
        proc = subprocess.run(
            [lean_bin, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
