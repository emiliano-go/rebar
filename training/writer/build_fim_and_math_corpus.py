"""Build schema-aligned MODE_CODE FIM rows and procedural NL+LaTeX -> SymPy MODE_COMPUTE rows.

1. MODE_CODE FIM:
   Extracts real `(signature + docstring in TurnGraph -> complete function body)` rows
   from `organ/` using `ast.parse` + `CodeOrgan.project_source()` so the serialized
   `TurnGraph` schema matches `CodeOrgan.project_source()` 100% identically.

2. MODE_COMPUTE NL+LaTeX -> SymPy:
   Generates 2,000+ diverse procedural math/finance/unit-conversion pairs
   (linear/quadratic equations, derivatives, integrals, sums, financial ratios,
   unit conversions) with zero benchmark questions.

3. Saves to `/data/writer_fim_math/fim_code.jsonl` and `/data/writer_fim_math/nl_sympy.jsonl`
   and runs `preflight_check` from `deploy/h100_train_350m.py` on both files.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import random
import textwrap
from typing import Any

from deploy.h100_train_350m import load_vocab, preflight_check
from organ.graph.code_organ import CodeOrgan
from organ.graph.turn_graph import TurnGraph

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_ORGAN_DIR = REPO_ROOT / "organ"
DEFAULT_OUT_DIR = pathlib.Path("/data/writer_fim_math")
DEFAULT_VOCAB = REPO_ROOT / "models/writer/fixed_vocab.json"
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", ".venv"}


def _is_clean_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def _extract_body_and_stub(
    src_lines: list[str],
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str, str] | None:
    """Return `(stub_source, body_source)` for a function AST node.

    `stub_source` contains only the function signature and docstring (if any) followed
    by `pass`, so `CodeOrgan.project_source()` never sees the implementation body.
    `body_source` contains the complete dedented implementation body after any docstring.
    """
    if not node.body or node.end_lineno is None:
        return None

    body_stmts = list(node.body)
    first_stmt = body_stmts[0]
    has_docstring = (
        isinstance(first_stmt, ast.Expr)
        and isinstance(first_stmt.value, ast.Constant)
        and isinstance(first_stmt.value.value, str)
    )

    if has_docstring:
        if len(body_stmts) < 2:
            return None
        header_end = first_stmt.end_lineno or first_stmt.lineno
        impl_start = body_stmts[1].lineno
    else:
        impl_start = first_stmt.lineno
        header_end = impl_start - 1

    if header_end < node.lineno or impl_start > node.end_lineno:
        return None

    # Skip trivial 1-statement `pass` or `...` bodies.
    impl_stmts = body_stmts[1:] if has_docstring else body_stmts
    if len(impl_stmts) == 1:
        only = impl_stmts[0]
        if isinstance(only, ast.Pass):
            return None
        if (
            isinstance(only, ast.Expr)
            and isinstance(only.value, ast.Constant)
            and only.value.value is Ellipsis
        ):
            return None

    raw_header = "\n".join(src_lines[node.lineno - 1 : header_end])
    raw_body = "\n".join(src_lines[impl_start - 1 : node.end_lineno])
    dedented_header = textwrap.dedent(raw_header)
    dedented_body = textwrap.dedent(raw_body).strip("\n")

    if len(dedented_body) < 12 or len(dedented_body) > 2500:
        return None
    if "<ans>" in dedented_body or not _is_clean_ascii(dedented_body):
        return None

    stub_source = f"{dedented_header}\n    pass\n"
    try:
        ast.parse(stub_source)
    except SyntaxError:
        return None

    return stub_source, dedented_body


def _serialize_code_organ_graph(g: TurnGraph) -> list[dict[str, Any]]:
    """Serialize `CodeOrgan.project_source()` evidence nodes for `row_to_turn_graph_and_seq`."""
    serialized: list[dict[str, Any]] = []
    for node in g.nodes(live_only=False).values():
        if node.get("kind") != "evidence":
            continue
        p = dict(node.get("data") or {})
        idx = len(serialized)
        sig = str(p.get("signature") or p.get("name") or f"sym_{idx}")
        serialized.append(
            {
                "id": idx,
                "status": p.get("status", "done"),
                "kind": str(p.get("kind") or "python_function"),
                "language": str(p.get("language") or "python"),
                "symbol_kind": str(p.get("symbol_kind") or "function"),
                "file": str(p.get("file") or ""),
                "name": str(p.get("name") or f"sym_{idx}"),
                "surface": sig[:80],
                "signature": sig,
                "docstring": str(p.get("docstring") or ""),
                "params": list(p.get("params") or []),
                "role_tokens": [str(t) for t in (p.get("role_tokens") or [])],
                "lineno": int(p.get("lineno", 0)),
                "pos": int(p.get("lineno", 0)),
                "call_sites": list(p.get("call_sites") or []),
            }
        )
    return serialized


def build_fim_code_rows(organ_dir: pathlib.Path = DEFAULT_ORGAN_DIR) -> list[dict[str, Any]]:
    """Extract real `(signature + docstring in TurnGraph -> complete function body)` rows from `organ/`."""
    rows: list[dict[str, Any]] = []
    py_files = sorted(
        p
        for p in organ_dir.rglob("*.py")
        if not any(part in SKIP_DIRS for part in p.parts)
    )
    for py_path in py_files:
        try:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue

        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src_lines = src.splitlines()

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            extracted = _extract_body_and_stub(src_lines, node)
            if extracted is None:
                continue
            stub_source, body_source = extracted

            g = TurnGraph()
            req_text = f"Complete Python function {node.name} in {rel}"
            req_id = g.request(req_text)
            co = CodeOrgan()
            node_ids = co.project_source(
                stub_source,
                g,
                filename=rel,
                language="python",
                for_=req_id,
            )
            if not node_ids:
                continue

            graph_nodes = _serialize_code_organ_graph(g)
            if not graph_nodes:
                continue

            rows.append(
                {
                    "id": f"fim_code:{rel}:{node.name}:{node.lineno}",
                    "mode": "CODE",
                    "subtype": "code_fim",
                    "file": rel,
                    "symbol": node.name,
                    "request": req_text,
                    "graph": {"nodes": graph_nodes},
                    "target": body_source,
                }
            )
    return rows


def _make_compute_row(
    row_id: str,
    subtype: str,
    request: str,
    target: str,
    nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": row_id,
        "mode": "COMPUTE",
        "subtype": subtype,
        "request": request,
        "graph": {"nodes": nodes},
        "target": target,
    }


def _gen_linear(rng: random.Random, idx: int) -> dict[str, Any]:
    var = rng.choice(["x", "y", "t", "n", "z"])
    a = rng.choice([i for i in range(-12, 13) if i not in (0, 1, -1)])
    b = rng.randint(-25, 25)
    c = rng.randint(-30, 30)
    b_str = f"+ {b}" if b >= 0 else f"- {abs(b)}"
    templates = [
        f"Solve ${a}{var} {b_str} = {c}$ for ${var}$.",
        f"Find ${var}$ such that ${a}{var} {b_str} = {c}$.",
        f"What value of ${var}$ satisfies ${a}{var} {b_str} = {c}$?",
    ]
    req = rng.choice(templates)
    b_sym = f"+ {b}" if b >= 0 else f"- {abs(b)}"
    target = f"solve(Eq({a}*{var} {b_sym}, {c}), {var})"
    nodes = [
        {"id": 0, "kind": "math_var", "name": var, "surface": var, "role_tokens": ["var", var], "pos": 0},
        {"id": 1, "kind": "math_eq", "name": "linear_eq", "surface": f"{a}*{var} {b_sym} = {c}", "role_tokens": ["linear", "equation"], "pos": 1},
    ]
    return _make_compute_row(f"nl_sympy:linear:{idx}", "linear_equation", req, target, nodes)


def _gen_quadratic(rng: random.Random, idx: int) -> dict[str, Any]:
    var = rng.choice(["x", "t", "u", "r"])
    a = rng.choice([1, 2, 3, 4, 5, -1, -2, -3])
    b = rng.randint(-15, 15)
    c = rng.randint(-20, 20)
    a_tex = "" if a == 1 else ("-" if a == -1 else str(a))
    b_tex = f"+ {b}{var}" if b >= 0 else f"- {abs(b)}{var}"
    c_tex = f"+ {c}" if c >= 0 else f"- {abs(c)}"
    templates = [
        f"Find the roots of ${a_tex}{var}^2 {b_tex} {c_tex} = 0$.",
        f"Solve the quadratic equation ${a_tex}{var}^2 {b_tex} {c_tex} = 0$ for ${var}$.",
        f"Determine all solutions to ${a_tex}{var}^2 {b_tex} {c_tex} = 0$.",
    ]
    req = rng.choice(templates)
    b_sym = f"+ {b}*{var}" if b >= 0 else f"- {abs(b)}*{var}"
    c_sym = f"+ {c}" if c >= 0 else f"- {abs(c)}"
    target = f"solve(Eq({a}*{var}**2 {b_sym} {c_sym}, 0), {var})"
    nodes = [
        {"id": 0, "kind": "math_var", "name": var, "surface": var, "role_tokens": ["var", var], "pos": 0},
        {"id": 1, "kind": "math_eq", "name": "quadratic_eq", "surface": f"{a}*{var}**2 {b_sym} {c_sym} = 0", "role_tokens": ["quadratic", "equation"], "pos": 1},
    ]
    return _make_compute_row(f"nl_sympy:quadratic:{idx}", "quadratic_equation", req, target, nodes)


def _gen_derivative(rng: random.Random, idx: int) -> dict[str, Any]:
    var = rng.choice(["x", "t", "s"])
    a = rng.randint(1, 9)
    b = rng.randint(1, 9)
    p = rng.randint(2, 5)
    form = idx % 4
    if form == 0:
        tex = f"{a}{var}^{p} + {b}{var}"
        sym = f"{a}*{var}**{p} + {b}*{var}"
    elif form == 1:
        tex = f"{a}\\sin({b}{var}) + {var}^{p}"
        sym = f"{a}*sin({b}*{var}) + {var}**{p}"
    elif form == 2:
        tex = f"{a}e^{{{b}{var}}} + {b}\\cos({var})"
        sym = f"{a}*exp({b}*{var}) + {b}*cos({var})"
    else:
        tex = f"{a}\\ln({var}) + {b}{var}^{p}"
        sym = f"{a}*log({var}) + {b}*{var}**{p}"
    templates = [
        f"Differentiate $f({var}) = {tex}$ with respect to ${var}$.",
        f"Compute $\\frac{{d}}{{d{var}}}\\left({tex}\\right)$.",
        f"Find the derivative of ${tex}$ with respect to ${var}$.",
    ]
    req = rng.choice(templates)
    target = f"diff({sym}, {var})"
    nodes = [
        {"id": 0, "kind": "math_var", "name": var, "surface": var, "role_tokens": ["var", var], "pos": 0},
        {"id": 1, "kind": "math_expr", "name": "deriv_expr", "surface": sym, "role_tokens": ["derivative", "calculus"], "pos": 1},
    ]
    return _make_compute_row(f"nl_sympy:derivative:{idx}", "derivative", req, target, nodes)


def _gen_integral(rng: random.Random, idx: int) -> dict[str, Any]:
    var = rng.choice(["x", "t", "u"])
    a = rng.randint(1, 8)
    b = rng.randint(1, 9)
    p = rng.randint(2, 4)
    if idx % 2 == 0:
        lo = rng.randint(0, 3)
        hi = lo + rng.randint(1, 6)
        tex = f"{a}{var}^{p} + {b}{var}"
        sym = f"{a}*{var}**{p} + {b}*{var}"
        req = f"Evaluate the definite integral $\\int_{{{lo}}}^{{{hi}}} ({tex})\\,d{var}$."
        target = f"integrate({sym}, ({var}, {lo}, {hi}))"
    else:
        tex = f"{a}{var}^{p} + {b}\\cos({var})"
        sym = f"{a}*{var}**{p} + {b}*cos({var})"
        req = f"Find the indefinite integral $\\int ({tex})\\,d{var}$."
        target = f"integrate({sym}, {var})"
    nodes = [
        {"id": 0, "kind": "math_var", "name": var, "surface": var, "role_tokens": ["var", var], "pos": 0},
        {"id": 1, "kind": "math_expr", "name": "integral_expr", "surface": sym, "role_tokens": ["integral", "calculus"], "pos": 1},
    ]
    return _make_compute_row(f"nl_sympy:integral:{idx}", "integral", req, target, nodes)


def _gen_summation(rng: random.Random, idx: int) -> dict[str, Any]:
    k = rng.choice(["k", "i", "n"])
    a = rng.randint(1, 6)
    b = rng.randint(1, 9)
    lo = rng.randint(1, 3)
    hi = rng.randint(lo + 3, 25)
    form = idx % 3
    if form == 0:
        tex = f"{a}{k}^2 + {b}{k}"
        sym = f"{a}*{k}**2 + {b}*{k}"
    elif form == 1:
        tex = f"{a}{k} + {b}"
        sym = f"{a}*{k} + {b}"
    else:
        tex = f"{a}{k}^3 - {b}{k}"
        sym = f"{a}*{k}**3 - {b}*{k}"
    req = f"Compute the finite sum $\\sum_{{{k}={lo}}}^{{{hi}}} ({tex})$."
    target = f"summation({sym}, ({k}, {lo}, {hi}))"
    nodes = [
        {"id": 0, "kind": "math_var", "name": k, "surface": k, "role_tokens": ["index", k], "pos": 0},
        {"id": 1, "kind": "math_expr", "name": "sum_expr", "surface": f"sum({sym}, {lo}..{hi})", "role_tokens": ["summation", "series"], "pos": 1},
    ]
    return _make_compute_row(f"nl_sympy:sum:{idx}", "summation", req, target, nodes)


def _gen_financial_ratio(rng: random.Random, idx: int) -> dict[str, Any]:
    form = idx % 5
    if form == 0:
        rev = rng.randint(50, 900) * 1000
        cogs = rng.randint(20, rev // 1000 - 5) * 1000
        req = f"Calculate the gross margin ratio for revenue $\\${rev}$ and COGS $\\${cogs}$."
        target = f"Rational({rev} - {cogs}, {rev})"
        kind_tok = "gross_margin"
    elif form == 1:
        net_inc = rng.randint(10, 400) * 1000
        equity = rng.randint(100, 2000) * 1000
        req = f"Compute return on equity (ROE) with net income $\\${net_inc}$ and equity $\\${equity}$."
        target = f"Rational({net_inc}, {equity})"
        kind_tok = "roe"
    elif form == 2:
        debt = rng.randint(50, 1200) * 1000
        equity = rng.randint(80, 1500) * 1000
        req = f"Find the debt-to-equity ratio for total debt $\\${debt}$ and equity $\\${equity}$."
        target = f"Rational({debt}, {equity})"
        kind_tok = "debt_to_equity"
    elif form == 3:
        price = rng.randint(15, 450)
        eps = rng.randint(1, 25)
        req = f"What is the P/E ratio when share price is $\\${price}$ and EPS is $\\${eps}$?"
        target = f"Rational({price}, {eps})"
        kind_tok = "pe_ratio"
    else:
        principal = rng.randint(1, 50) * 1000
        rate_pct = rng.randint(2, 12)
        years = rng.randint(2, 15)
        req = f"Compute compound amount for principal $\\${principal}$ at ${rate_pct}\\%$ annual interest over ${years}$ years."
        target = f"{principal} * (1 + Rational({rate_pct}, 100))**{years}"
        kind_tok = "compound_interest"
    nodes = [
        {"id": 0, "kind": "finance_metric", "name": kind_tok, "surface": kind_tok, "role_tokens": ["finance", kind_tok], "pos": 0},
    ]
    return _make_compute_row(f"nl_sympy:finance:{idx}", "financial_ratio", req, target, nodes)


def _gen_unit_conversion(rng: random.Random, idx: int) -> dict[str, Any]:
    form = idx % 6
    if form == 0:
        c = rng.randint(-40, 120)
        req = f"Convert ${c}^\\circ\\text{{C}}$ to Fahrenheit."
        target = f"Rational(9, 5) * {c} + 32"
        label = "c_to_f"
    elif form == 1:
        f_val = rng.randint(-20, 220)
        req = f"Convert ${f_val}^\\circ\\text{{F}}$ to Celsius."
        target = f"Rational(5, 9) * ({f_val} - 32)"
        label = "f_to_c"
    elif form == 2:
        km = rng.randint(1, 500)
        req = f"Convert ${km}\\,\\text{{km}}$ to meters."
        target = f"{km} * 1000"
        label = "km_to_m"
    elif form == 3:
        hrs = rng.randint(1, 48)
        req = f"Convert ${hrs}\\,\\text{{hours}}$ to seconds."
        target = f"{hrs} * 3600"
        label = "hours_to_seconds"
    elif form == 4:
        deg = rng.choice([30, 45, 60, 90, 120, 135, 150, 180, 270, 360, rng.randint(10, 350)])
        req = f"Convert ${deg}^\\circ$ to radians."
        target = f"Rational({deg}, 180) * pi"
        label = "deg_to_rad"
    else:
        mps = rng.randint(1, 100)
        req = f"Convert ${mps}\\,\\text{{m/s}}$ to $\\text{{km/h}}$."
        target = f"{mps} * Rational(18, 5)"
        label = "mps_to_kmh"
    nodes = [
        {"id": 0, "kind": "unit_conversion", "name": label, "surface": label, "role_tokens": ["unit", "conversion", label], "pos": 0},
    ]
    return _make_compute_row(f"nl_sympy:unit:{idx}", "unit_conversion", req, target, nodes)


def build_nl_sympy_rows(n_rows: int = 2450, seed: int = 2027) -> list[dict[str, Any]]:
    """Generate `n_rows` (>=2000) diverse procedural NL+LaTeX -> SymPy MODE_COMPUTE rows."""
    rng = random.Random(seed)
    generators = [
        _gen_linear,
        _gen_quadratic,
        _gen_derivative,
        _gen_integral,
        _gen_summation,
        _gen_financial_ratio,
        _gen_unit_conversion,
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        gen = generators[i % len(generators)]
        rows.append(gen(rng, i))
    return rows


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build MODE_CODE FIM and NL+LaTeX->SymPy corpora.")
    ap.add_argument("--organ-dir", type=pathlib.Path, default=DEFAULT_ORGAN_DIR)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--vocab", type=pathlib.Path, default=DEFAULT_VOCAB)
    ap.add_argument("--n-math", type=int, default=2450)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    fim_rows = build_fim_code_rows(args.organ_dir)
    math_rows = build_nl_sympy_rows(n_rows=args.n_math, seed=args.seed)

    fim_path = args.out_dir / "fim_code.jsonl"
    math_path = args.out_dir / "nl_sympy.jsonl"
    write_jsonl(fim_path, fim_rows)
    write_jsonl(math_path, math_rows)

    vocab = load_vocab(args.vocab)
    fim_tot, fim_unk, fim_rate = preflight_check(
        fim_rows, vocab, max_rows=len(fim_rows), max_unk_rate=0.01
    )
    math_tot, math_unk, math_rate = preflight_check(
        math_rows, vocab, max_rows=len(math_rows), max_unk_rate=0.01
    )
    print(
        f"fim_code.jsonl: rows={len(fim_rows)}, tokens={fim_tot}, "
        f"unk={fim_unk} ({fim_rate:.4%}), <ans>=0 -> {fim_path}"
    )
    print(
        f"nl_sympy.jsonl: rows={len(math_rows)}, tokens={math_tot}, "
        f"unk={math_unk} ({math_rate:.4%}), <ans>=0 -> {math_path}"
    )


if __name__ == "__main__":
    main()
