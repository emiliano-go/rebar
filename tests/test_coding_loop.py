"""Tests for organ/graph/coding_loop.py."""

from __future__ import annotations

from organ.graph.code_engram import CodeEngram
from organ.graph.coding_loop import (
    CandidateScore,
    diff_line_count,
    run_test_first_repro,
    select_minimal_diff_candidate,
)
from organ.graph.perturbation_gate import Perturbation
from organ.graph.turn_graph import TurnGraph


def test_diff_line_count_excludes_headers() -> None:
    original = "def add(a, b):\n    return a - b\n"
    patched = "def add(a, b):\n    return a + b\n"
    assert diff_line_count(original, original) == 0
    # One removed line (`-    return a - b`) + one added line (`+    return a + b`)
    assert diff_line_count(original, patched) == 2


def test_run_test_first_repro_confirms_failure() -> None:
    graph = TurnGraph()
    req_id = graph.request("Fix off-by-one in discount calculation")

    confirmed, nid = run_test_first_repro(
        lambda: False,
        graph,
        description="discount(100, 10) returned 110 instead of 90",
        for_=req_id,
    )

    assert confirmed is True
    node = graph.nodes()[nid]
    assert node["kind"] == "evidence"
    assert node["data"]["subtype"] == "repro_confirmed"
    assert node["data"]["repro_failed_as_expected"] is True
    assert node["for"] == req_id


def test_run_test_first_repro_rejects_non_failing_repro() -> None:
    graph = TurnGraph()
    req_id = graph.request("Fix off-by-one in discount calculation")

    confirmed, nid = run_test_first_repro(
        lambda: True,
        graph,
        description="repro unexpectedly passed on buggy code",
        for_=req_id,
    )

    assert confirmed is False
    node = graph.nodes()[nid]
    assert node["kind"] == "miss"
    assert node["data"]["subtype"] == "repro_did_not_fail"
    assert node["data"]["repro_failed_as_expected"] is False
    assert node["for"] == req_id


def test_select_minimal_diff_candidate_prefers_smaller_clean_diff() -> None:
    graph = TurnGraph()
    req_id = graph.request("Fix add()")
    original = "def add(a: int, b: int) -> int:\n    return a - b\n"

    verbose_candidate = (
        "def add(a: int, b: int) -> int:\n"
        "    # Compute sum carefully\n"
        "    left = int(a)\n"
        "    right = int(b)\n"
        "    total = left + right\n"
        "    return total\n"
    )
    minimal_candidate = "def add(a: int, b: int) -> int:\n    return a + b\n"
    broken_compiler_candidate = "def add(a: int, b: int) -> int:\n    return a + b  # type_err\n"

    def compiler_fn(code: str) -> str:
        if "type_err" in code:
            return "math.py:2: error: Incompatible return value type [return-value]"
        return ""

    winner, winner_nid = select_minimal_diff_candidate(
        original,
        [verbose_candidate, broken_compiler_candidate, minimal_candidate],
        test_fn=lambda code: "return a + b" in code or "total = left + right" in code,
        compiler_fn=compiler_fn,
        language="python",
        graph=graph,
        for_=req_id,
    )

    assert isinstance(winner, CandidateScore)
    assert winner.index == 2
    assert winner.code == minimal_candidate
    assert winner.diff_lines == 2
    assert winner.node_id == winner_nid
    node = graph.nodes()[winner_nid]
    assert node["kind"] == "evidence"
    assert node["data"]["subtype"] == "minimal_diff_winner"
    assert node["data"]["index"] == 2


def test_select_minimal_diff_candidate_prefers_higher_mutation_score_on_tie() -> None:
    graph = TurnGraph()
    req_id = graph.request("Fix clamp()")
    original = "def clamp(x: int) -> int:\n    return x\n"

    # Both candidates have identical diff_lines == 2
    cand_weak = "def clamp(x: int) -> int:\n    return max(0, x)  # weak\n"
    cand_strong = "def clamp(x: int) -> int:\n    return max(0, x)  # strong\n"

    def perturb_fn(code: str) -> list[Perturbation]:
        if "weak" in code:
            # One surviving mutant (still passes test_fn) -> mutation_score = 0.5
            return [
                Perturbation("m1", "code", "break return", "broken"),
                Perturbation("m2", "code", "noop comment", code),
            ]
        # Both mutants killed -> mutation_score = 1.0
        return [
            Perturbation("m1", "code", "break return", "broken"),
            Perturbation("m2", "code", "negate", "broken2"),
        ]

    winner, winner_nid = select_minimal_diff_candidate(
        original,
        [cand_weak, cand_strong],
        test_fn=lambda code: "max(0, x)" in code,
        perturb_fn=perturb_fn,
        graph=graph,
        for_=req_id,
    )

    assert winner is not None
    assert winner.index == 1
    assert winner.diff_lines == 2
    assert winner.mutation_score == 1.0
    assert winner.node_id == winner_nid


def test_select_minimal_diff_candidate_commits_miss_when_none_pass() -> None:
    graph = TurnGraph()
    req_id = graph.request("Fix failing code")
    original = "def f() -> int:\n    return 0\n"

    winner, miss_nid = select_minimal_diff_candidate(
        original,
        ["def f() -> int:\n    return -1\n"],
        test_fn=lambda code: "return 1" in code,
        graph=graph,
        for_=req_id,
    )

    assert winner is None
    node = graph.nodes()[miss_nid]
    assert node["kind"] == "miss"
    assert node["data"]["subtype"] == "no_passing_candidate"


def test_end_to_end_code_engram_compiler_diagnostics_and_perturbation_gate(tmp_path) -> None:
    src_file = tmp_path / "billing.py"
    buggy_source = (
        "def apply_tax(amount: int) -> int:\n"
        "    return amount\n"
        "\n"
        "def total_price(price: int) -> int:\n"
        "    return apply_tax(price)\n"
    )
    src_file.write_text(buggy_source, encoding="utf-8")

    graph = TurnGraph()
    req_id = graph.request("Fix apply_tax to add 10% tax")

    # 1. Inject call neighborhood via CodeEngram
    engram = CodeEngram()
    engram.index_directory(tmp_path)
    engram_res = engram.inject_call_neighborhood("apply_tax", graph, hops=1, for_=req_id)
    assert len(engram_res["injected_node_ids"]) >= 1

    # 2. Confirm test-first repro fails on buggy code
    def run_unit_test(source: str) -> bool:
        ns: dict[str, object] = {}
        try:
            exec(compile(source, "billing.py", "exec"), ns)
        except Exception:
            return False
        fn = ns.get("total_price")
        if not callable(fn):
            return False
        return fn(100) == 110 and fn(200) == 220

    repro_ok, repro_nid = run_test_first_repro(
        lambda: run_unit_test(buggy_source),
        graph,
        description="total_price(100) must equal 110",
        for_=req_id,
    )
    assert repro_ok is True
    assert graph.nodes()[repro_nid]["data"]["subtype"] == "repro_confirmed"

    # 3. Select minimal-diff candidate with compiler_diagnostics + PerturbationGate
    cand_bad_types = buggy_source.replace(
        "return amount",
        "return amount + amount // 10  # type_error",
    )
    cand_good_minimal = buggy_source.replace(
        "return amount",
        "return amount + amount // 10",
    )
    cand_good_verbose = buggy_source.replace(
        "return amount",
        "tax = amount // 10\n    final_amount = amount + tax\n    return final_amount",
    )

    def compiler_fn(code: str) -> str:
        if "type_error" in code:
            return "billing.py:2:5: error: Unsupported operand types [operator]"
        return ""

    def perturb_fn(code: str) -> list[Perturbation]:
        return [
            Perturbation(
                perturbation_id="sub_instead_of_add",
                domain="code",
                description="flip + to -",
                mutated=code.replace(" + ", " - "),
            ),
        ]

    winner, winner_nid = select_minimal_diff_candidate(
        buggy_source,
        [cand_bad_types, cand_good_verbose, cand_good_minimal],
        test_fn=run_unit_test,
        compiler_fn=compiler_fn,
        perturb_fn=perturb_fn,
        language="python",
        graph=graph,
        for_=req_id,
    )

    assert winner is not None
    assert winner.index == 2
    assert winner.code == cand_good_minimal
    assert winner.compiler_clean is True
    assert winner.tests_pass is True
    assert winner.mutation_score == 1.0
    assert winner.diff_lines == 2

    # Verify TurnGraph recorded CodeEngram evidence, repro evidence, compiler miss, and winner evidence
    nodes = graph.nodes()
    subtypes = [n["data"].get("subtype") for n in nodes.values()]
    assert "code_engram_call_graph" in subtypes
    assert "repro_confirmed" in subtypes
    assert "minimal_diff_winner" in subtypes
    assert any(n["kind"] == "miss" and n["data"].get("code") == "operator" for n in nodes.values())
    assert nodes[winner_nid]["kind"] == "evidence"
