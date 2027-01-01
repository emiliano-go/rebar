"""Tests for language-agnostic CodeOrgan, lint_code, and select_best_of_n."""

from __future__ import annotations

from organ.graph.best_of_n_code import select_best_of_n
from organ.graph.code_lang import LanguageRegistry, LanguageSpec, SymbolRecord
from organ.graph.code_lint_gate import lint_code
from organ.graph.code_organ import CodeOrgan
from organ.graph.turn_graph import TurnGraph


def test_code_organ_projects_multiple_languages():
    organ = CodeOrgan()
    g = TurnGraph()

    rust_src = "// Compute tax\npub fn calc_tax(amount: f64, rate: f64) -> f64 { amount * rate }\n"
    rs_ids = organ.project_source(rust_src, g, filename="tax.rs")
    assert len(rs_ids) == 1
    assert organ.records[rs_ids[0]]["language"] == "rust"
    assert organ.records[rs_ids[0]]["name"] == "calc_tax"

    go_src = "func SumTotals(items []int) int {\n    return 0\n}\n"
    go_ids = organ.project_source(go_src, g, filename="totals.go")
    assert len(go_ids) == 1
    assert organ.records[go_ids[0]]["language"] == "go"
    assert organ.records[go_ids[0]]["name"] == "SumTotals"

    ts_src = "export async function fetchInvoices(orgId: string) { return []; }\n"
    ts_ids = organ.project_source(ts_src, g, filename="api.ts")
    assert len(ts_ids) == 1
    assert organ.records[ts_ids[0]]["language"] == "typescript"
    assert organ.records[ts_ids[0]]["name"] == "fetchInvoices"

    sh_src = "deploy_release() {\n  echo ok\n}\n"
    sh_ids = organ.project_source(sh_src, g, filename="deploy.sh")
    assert len(sh_ids) == 1
    assert organ.records[sh_ids[0]]["language"] == "bash"
    assert organ.records[sh_ids[0]]["name"] == "deploy_release"

    sql_src = "CREATE VIEW monthly_revenue AS SELECT 1;\n"
    sql_ids = organ.project_source(sql_src, g, filename="views.sql")
    assert len(sql_ids) == 1
    assert organ.records[sql_ids[0]]["language"] == "sql"
    assert organ.records[sql_ids[0]]["name"] == "monthly_revenue"


def test_lint_code_works_across_languages():
    g = TurnGraph()

    ok_rs, _, diags_rs = lint_code("fn main() { println!(\"hi\"); }", g, language="rust")
    assert ok_rs is True and diags_rs == []

    bad_rs, _, diags_bad = lint_code("fn main() { println!(\"hi\");", g, language="rust")
    assert bad_rs is False and len(diags_bad) == 1

    ok_sh, _, _ = lint_code("echo hello\n", g, language="bash")
    assert ok_sh is True

    bad_sh, _, _ = lint_code("if true; then echo hi\n", g, language="bash")
    assert bad_sh is False


def test_best_of_n_generalized_for_non_python_and_custom_evaluator():
    g = TurnGraph()
    candidates = [
        "fn broken() {",
        "fn add(a: i32, b: i32) -> i32 { let res = a + b; res }",
        "fn add(a: i32, b: i32) -> i32 { a + b }",
    ]
    _, winner = select_best_of_n(candidates, g, language="rust")
    assert winner["status"] == "done"
    assert winner["winner_index"] == 2
    assert winner["passing_count"] == 2


def test_custom_language_registration():
    reg = LanguageRegistry()
    reg.register(
        LanguageSpec(
            name="zig",
            extensions=("zig",),
            extract_symbols=lambda src, fn: [
                SymbolRecord(name="init", kind="fn", signature="init()", language="zig")
            ],
            check_syntax=lambda code: [],
        )
    )
    organ = CodeOrgan(registry=reg)
    g = TurnGraph()
    ids = organ.project_source("pub fn init() void {}", g, filename="main.zig")
    assert len(ids) == 1
    assert organ.records[ids[0]]["language"] == "zig"
