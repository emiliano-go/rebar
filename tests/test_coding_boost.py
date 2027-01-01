"""Tests for coding + algorithmic multi-step problem-solving upgrades."""
from __future__ import annotations

import random

from organ.graph.algo_decompose import AlgoSubStep, run_algo_decompose
from organ.graph.best_of_n_code import select_best_of_n
from organ.graph.code_lint_gate import lint_python_code
from organ.graph.code_organ import CodeOrgan
from organ.graph.turn_graph import TurnGraph
from training.writer.build_350m_datasets import build_code_train, format_fim_sample


def test_fim_formatting_and_ratio() -> None:
    snippet = "def add(a, b):\n    total = a + b\n    return total\n"
    fim = format_fim_sample(snippet, random.Random(42))
    assert fim is not None
    assert fim["prompt"].startswith("<PREFIX>")
    assert "<SUFFIX>" in fim["prompt"]
    assert fim["prompt"].endswith("<MIDDLE>")
    assert fim["prefix"] + fim["target"] + fim["suffix"] == snippet

    rows = build_code_train(max_rows=100, fim_ratio=0.30, seed=42)
    assert len(rows) > 0
    fim_rows = [r for r in rows if r.get("fim") is True]
    ratio = len(fim_rows) / len(rows)
    assert 0.15 <= ratio <= 0.45
    for r in fim_rows:
        assert r["task"] == "code_fim"
        assert "<PREFIX>" in r["prompt"]
        assert "<SUFFIX>" in r["prompt"]
        assert "<MIDDLE>" in r["prompt"]


def test_code_lint_gate_ast_and_clean() -> None:
    g = TurnGraph()
    ok_bad, ids_bad, diags_bad = lint_python_code("def broken(:\n    pass\n", g, use_ruff=False)
    assert ok_bad is False
    assert len(diags_bad) == 1
    assert diags_bad[0]["tool"] == "ast"
    assert g.nodes()[ids_bad[0]]["kind"] == "miss"

    ok_good, ids_good, diags_good = lint_python_code("def ok(x: int) -> int:\n    return x + 1\n", g, use_ruff=False)
    assert ok_good is True
    assert diags_good == []
    assert g.nodes()[ids_good[0]]["kind"] == "evidence"


def test_best_of_n_code_picks_shortest_passing() -> None:
    g = TurnGraph()
    candidates = [
        "raise ValueError('fail')",
        "x = 1 + 2 + 3\nprint(x)\n",
        "print(6)\n",
    ]
    win_id, win_data = select_best_of_n(candidates, g, n=3)
    assert win_data["status"] == "done"
    assert win_data["winner_index"] == 2
    assert win_data["code"] == "print(6)\n"
    assert g.nodes()[win_id]["kind"] == "evidence"

    miss_id, miss_data = select_best_of_n(["1/0", "raise RuntimeError()"], g, n=2)
    assert miss_data["status"] == "error"
    assert g.nodes()[miss_id]["kind"] == "miss"


def test_code_organ_call_site_extraction() -> None:
    src = (
        "def helper(x):\n"
        "    return x * 2\n\n"
        "def main():\n"
        "    a = helper(3)\n"
        "    b = helper(5)\n"
        "    c = helper(7)\n"
        "    return a + b + c\n"
    )
    g = TurnGraph()
    organ = CodeOrgan()
    nids = organ.project_source(src, g, filename="sample.py")
    nodes = g.nodes()
    helper_nodes = [nodes[nid] for nid in nids if nodes[nid]["data"]["name"] == "helper"]
    assert len(helper_nodes) == 1
    call_sites = helper_nodes[0]["data"]["call_sites"]
    assert len(call_sites) == 2
    assert "helper(3)" in call_sites[0]
    assert "helper(5)" in call_sites[1]


def test_algo_decompose_pass_and_fail() -> None:
    g = TurnGraph()
    steps = [
        AlgoSubStep(
            name="parse",
            description="Parse input numbers",
            code="nums = [1, 2, 3, 4]",
            verify_code="assert len(nums) == 4",
        ),
        AlgoSubStep(
            name="sum_even",
            description="Sum even numbers",
            code="nums = [1, 2, 3, 4]\nres = sum(x for x in nums if x % 2 == 0)",
            verify_code="assert res == 6\nprint(res)",
        ),
    ]
    ok, nids = run_algo_decompose("sum_even_nums", steps, g)
    assert ok is True
    assert g.nodes()[nids[-1]]["kind"] == "value"
    assert g.nodes()[nids[-1]]["data"]["stdout"].strip() == "6"

    g2 = TurnGraph()
    bad_steps = [
        AlgoSubStep(
            name="bad_step",
            description="Failing assertion",
            code="x = 1",
            verify_code="assert x == 2",
        ),
    ]
    ok2, nids2 = run_algo_decompose("fail_task", bad_steps, g2)
    assert ok2 is False
    assert g2.nodes()[nids2[-1]]["kind"] == "miss"
