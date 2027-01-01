"""Tests for generic PerturbationGate across Code, Math, SQL, Claims, and custom domains."""

from __future__ import annotations

from organ.graph.perturbation_gate import (
    Perturbation,
    claim_twin_perturbations,
    code_perturbations,
    math_boundary_perturbations,
    run_perturbation_gate,
    sql_perturbations,
)
from organ.graph.turn_graph import TurnGraph


def test_code_mutation_catches_weak_tests_and_passes_strong_tests():
    code = "def is_adult(age):\n    return age >= 18\n"

    def _run_code(src: str, test_cases: list[tuple[int, bool]]) -> bool:
        ns: dict = {}
        exec(src, ns)
        fn = ns["is_adult"]
        return all(fn(age) == expected for age, expected in test_cases)

    # Weak test (misses boundary age == 18): mutant `age > 18` survives!
    g_weak = TurnGraph()
    rep_weak = run_perturbation_gate(
        code,
        code_perturbations,
        lambda m: _run_code(m, [(25, True), (10, False)]),
        g_weak,
        domain="code",
    )
    assert rep_weak.passed is False
    assert len(rep_weak.survived) == 1
    assert rep_weak.mutation_score == 0.0

    # Strong test (includes boundary age == 18): mutant is killed!
    g_strong = TurnGraph()
    rep_strong = run_perturbation_gate(
        code,
        code_perturbations,
        lambda m: _run_code(m, [(25, True), (18, True), (10, False)]),
        g_strong,
        domain="code",
    )
    assert rep_strong.passed is True
    assert rep_strong.mutation_score == 1.0


def test_math_boundary_probe_catches_missing_domain_guard():
    # Claim: (x^2 - 1) / (x - 1) == x + 1 for all x (fails at x == 1 due to ZeroDivisionError)
    g_bad = TurnGraph()
    rep_bad = run_perturbation_gate(
        "identity",
        math_boundary_perturbations(probes=(0, 1, -1, 2)),
        lambda x: ((x * x - 1) / (x - 1)) == (x + 1),
        g_bad,
        domain="math",
        expect_kill=False,
    )
    assert rep_bad.passed is False
    assert len(rep_bad.survived) == 1
    assert rep_bad.survived[0].metadata["probe"] == "1"

    # Guarded identity: holds on all probes when x != 1
    g_good = TurnGraph()
    rep_good = run_perturbation_gate(
        "guarded_identity",
        math_boundary_perturbations(probes=(0, -1, 2, 0.5)),
        lambda x: abs(((x * x - 1) / (x - 1)) - (x + 1)) < 1e-9,
        g_good,
        domain="math",
        expect_kill=False,
    )
    assert rep_good.passed is True
    assert rep_good.mutation_score == 1.0


def test_sql_and_claim_twin_perturbations():
    query = "SELECT DISTINCT id FROM orders INNER JOIN users ON orders.uid = users.id WHERE total >= 100 AND active = 1"
    g_sql = TurnGraph()
    rep_sql = run_perturbation_gate(
        query,
        sql_perturbations,
        lambda q: q == query,  # strict verifier kills every SQL mutant
        g_sql,
        domain="sql",
    )
    assert rep_sql.passed is True
    assert rep_sql.total == 4

    claim = "Total rent is 1200 USD due on May 5."
    g_claim = TurnGraph()
    rep_claim = run_perturbation_gate(
        claim,
        claim_twin_perturbations([("1200", "1500"), ("May 5", "June 5")]),
        lambda c: "1200" in c and "May 5" in c,
        g_claim,
        domain="claim",
    )
    assert rep_claim.passed is True
    assert rep_claim.total == 2


def test_custom_domain_adapter_generalization():
    g = TurnGraph()
    rep = run_perturbation_gate(
        {"timeout": 5, "retries": 2},
        lambda cfg: [
            Perturbation("cfg_01", "config", "set timeout=0", {**cfg, "timeout": 0}),
            Perturbation("cfg_02", "config", "set retries=-1", {**cfg, "retries": -1}),
        ],
        lambda cfg: cfg["timeout"] > 0 and cfg["retries"] >= 0,
        g,
        domain="config",
    )
    assert rep.passed is True
    assert rep.killed == 2
