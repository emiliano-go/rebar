"""10 daily-job workflows + 3,000-request procedural stress/generalization suite.

Exercises Rebar's TurnGraph, ChatGraph (`extend`/`join`/`left_open`),
ReportVerifier (`verify_report_attestation`, unsigned cashflow/expense magnitude
matching, entity binding, NLI gate, `detect_cross_organ_contradictions`),
and RegressionGate across 10 realistic daily-job workflows (300 procedurally
varied requests per workflow = 3,000 requests total).
"""
from __future__ import annotations

import random
from decimal import Decimal

import pytest

from organ.graph.chat_graph import extend, join, left_open
from organ.graph.report_verifier import (
    detect_cross_organ_contradictions,
    extract_figures,
    verify_report_attestation,
)
from organ.graph.turn_graph import TurnGraph

VENDORS = [
    "Acme", "Globex", "Initech", "Umbrella", "Soylent",
    "Stark", "Wayne", "Cyberdyne", "Oscorp", "Massive",
]
CATEGORIES = [
    "cloud", "payroll", "travel", "software", "marketing",
    "hosting", "hardware", "consulting", "shipping", "utilities",
]
DEPARTMENTS = [
    "engineering", "sales", "finance", "operations", "support",
    "legal", "product", "security", "research", "design",
]
REGIONS = ["us-east", "us-west", "eu-central", "ap-south", "latam"]


def _rng(workflow_idx: int, i: int) -> random.Random:
    return random.Random(workflow_idx * 100_003 + i * 7_919 + 42)


# ---------------------------------------------------------------------------
# 10 Daily-Job Workflows
# ---------------------------------------------------------------------------

def wf_01_cashflow_expense_attestation(i: int) -> bool:
    """Cashflow/expense report: negative evidence values attested by positive prose."""
    rng = _rng(1, i)
    vendor = VENDORS[i % len(VENDORS)]
    cat = CATEGORIES[(i // len(VENDORS)) % len(CATEGORIES)]
    expense = round(rng.uniform(12.50, 9850.75), 2)
    tax_rate = round(rng.uniform(1.0, 25.0), 1)

    graph = TurnGraph()
    req = graph.request(f"Summarize {vendor} {cat} expense")
    graph.add(
        "evidence",
        {
            "status": "done",
            "vendor": vendor,
            "category": cat,
            "cashflow": -expense,
            "tax_drag_ratio": -round(tax_rate / 100.0, 4),
        },
        move="analyst",
        for_=req,
    )
    prose = f"{vendor} {cat} expense totaled ${expense:,.2f} with a {tax_rate}% tax impact."
    ok, node_ids, summary = verify_report_attestation(prose, graph, for_=req)
    return ok and len(node_ids) == 1 and summary["unattested_count"] == 0


def wf_02_chat_graph_extend_without_turn_key(i: int) -> bool:
    """Multi-turn chat_graph.extend() on raw TurnGraph nodes lacking 'turn' key."""
    rng = _rng(2, i)
    dept = DEPARTMENTS[i % len(DEPARTMENTS)]
    val1 = rng.randint(10, 500)
    val2 = rng.randint(501, 999)

    past = TurnGraph()
    r1 = past.request(f"Check {dept} headcount")
    past.add("value", {"status": "done", "department": dept, "count": val1}, move="analyst", for_=r1)

    now = TurnGraph()
    r2 = now.request(f"Update {dept} target")
    now.add("value", {"status": "done", "department": dept, "target": val2}, move="analyst", for_=r2)

    merged = extend(past, now)
    nodes = merged.nodes(live_only=False)
    # Past nodes had no 'turn' key; new nodes must receive turn == 0 and preserve all values.
    new_turns = [n.get("turn") for n in nodes.values() if "turn" in n]
    ok, _, summary = verify_report_attestation(
        f"{dept} headcount is {val1} with target {val2}.",
        merged,
    )
    return ok and summary["attested_count"] == 2 and all(t == 0 for t in new_turns) and len(new_turns) >= 2


def wf_03_multi_turn_join_and_extend_chain(i: int) -> bool:
    """Multi-turn join() followed by extend() preserves monotonic turn indices."""
    rng = _rng(3, i)
    n_turns = 2 + (i % 4)
    turns = []
    values = []
    for t in range(n_turns):
        v = rng.randint(100, 9999)
        values.append(v)
        g = TurnGraph()
        r = g.request(f"Turn {t} metric")
        g.add("evidence", {"status": "done", "metric": v}, move="analyst", for_=r)
        turns.append({"asked": f"Turn {t} metric", "commits": g.commits})

    joined = join(turns)
    extra = TurnGraph()
    re = extra.request("Final turn")
    v_final = rng.randint(10000, 50000)
    extra.add("value", {"status": "done", "final": v_final}, move="analyst", for_=re)

    combined = extend(joined, extra)
    max_turn = max(n.get("turn", -1) for n in combined.nodes(live_only=False).values())
    ok, _, _ = verify_report_attestation(
        f"Metrics: {values[0]} and final {v_final}.",
        combined,
    )
    return ok and max_turn == n_turns


def wf_04_cross_organ_consistency_and_revert(i: int) -> bool:
    """Cross-organ contradiction gate passes when organs agree or stale node is reverted."""
    rng = _rng(4, i)
    vendor = VENDORS[i % len(VENDORS)]
    agreed = rng.randint(50, 5000)
    stale_val = agreed + rng.randint(1, 500)

    graph = TurnGraph()
    req = graph.request(f"Verify {vendor} ARR")
    graph.add(
        "evidence",
        {"status": "done", "organ": "web", "entity": vendor, "attribute": "arr", "value": agreed},
        move="web",
        for_=req,
    )
    graph.add(
        "value",
        {"status": "done", "organ": "analyst", "entity": vendor.lower(), "attribute": "ARR", "value": str(agreed)},
        move="analyst",
        for_=req,
    )
    stale = graph.add(
        "evidence",
        {"status": "done", "organ": "cache", "entity": vendor, "attribute": "arr", "value": stale_val},
        move="cache",
        for_=req,
    )
    graph.revert(stale, reason="superseded")

    ok, miss_ids, conflicts = detect_cross_organ_contradictions(graph, for_=req)
    return ok and not miss_ids and not conflicts


def wf_05_cross_organ_contradiction_caught(i: int) -> bool:
    """Cross-organ contradiction gate blocks conflicting live organ values."""
    rng = _rng(5, i)
    vendor = VENDORS[i % len(VENDORS)]
    v1 = rng.randint(100, 1000)
    v2 = v1 + rng.randint(10, 500)

    graph = TurnGraph()
    req = graph.request(f"Audit {vendor} margin")
    graph.add(
        "evidence",
        {"status": "done", "organ": "erp", "entity": vendor, "attribute": "margin", "value": v1},
        move="erp",
        for_=req,
    )
    graph.add(
        "value",
        {"status": "done", "organ": "sheet", "entity": vendor, "attribute": "margin", "value": v2},
        move="sheet",
        for_=req,
    )

    ok, miss_ids, conflicts = detect_cross_organ_contradictions(graph, for_=req)
    return (not ok) and len(miss_ids) == 1 and len(conflicts) == 1


def wf_06_entity_bound_attestation(i: int) -> bool:
    """Entity-bound attestation binds figures to matching entity/content tokens."""
    rng = _rng(6, i)
    dept_a = DEPARTMENTS[i % len(DEPARTMENTS)]
    dept_b = DEPARTMENTS[(i + 3) % len(DEPARTMENTS)]
    val_a = rng.randint(10, 900)
    val_b = rng.randint(901, 1900)

    graph = TurnGraph()
    req = graph.request("Compare department budgets")
    graph.add("evidence", {"status": "done", "department": dept_a, "budget": val_a}, move="analyst", for_=req)
    graph.add("evidence", {"status": "done", "department": dept_b, "budget": val_b}, move="analyst", for_=req)

    prose = f"The {dept_a} budget is ${val_a}. The {dept_b} budget is ${val_b}."
    ok, _, summary = verify_report_attestation(
        prose,
        graph,
        require_entity_binding=True,
        for_=req,
    )
    return ok and summary["attested_count"] == 2 and summary["unattested_count"] == 0


def wf_07_hallucinated_figure_blocked(i: int) -> bool:
    """Unattested/hallucinated figure in prose is deterministically blocked."""
    rng = _rng(7, i)
    real_val = rng.randint(100, 999)
    fake_val = real_val + rng.randint(50, 500)

    graph = TurnGraph()
    req = graph.request("Report revenue")
    graph.add("value", {"status": "done", "revenue": real_val}, move="analyst", for_=req)

    ok, miss_ids, summary = verify_report_attestation(
        f"Revenue was ${real_val}, projected to reach ${fake_val}.",
        graph,
        for_=req,
    )
    return (not ok) and len(miss_ids) == 1 and summary["unattested_count"] == 1


def wf_08_nli_claim_gate(i: int) -> bool:
    """Non-numeric claim NLI gate blocks unsupported claims and passes grounded ones."""
    region = REGIONS[i % len(REGIONS)]
    vendor = VENDORS[i % len(VENDORS)]

    graph = TurnGraph()
    req = graph.request(f"Check {vendor} deployment in {region}")
    graph.add(
        "evidence",
        {"status": "done", "summary": f"{vendor} deployed cleanly in {region}"},
        move="ops",
        for_=req,
    )

    def nli_check(claim: str, evidence: str) -> bool:
        return vendor.lower() in evidence.lower() and region.lower() in claim.lower() and region.lower() in evidence.lower()

    ok_good, _, _ = verify_report_attestation(
        f"{vendor} is live in {region}.",
        graph,
        nli_fn=nli_check,
        for_=req,
    )
    ok_bad, miss_ids, summary = verify_report_attestation(
        f"{vendor} failed over to antarctica.",
        graph,
        nli_fn=nli_check,
        for_=req,
    )
    return ok_good and (not ok_bad) and len(miss_ids) == 1 and len(summary["unattested_claims"]) == 1


def wf_09_left_open_request_tracking(i: int) -> bool:
    """left_open() identifies unanswered last request and clears once evidence lands."""
    dept = DEPARTMENTS[i % len(DEPARTMENTS)]
    q = f"What is the SLA for {dept}?"

    g_open = join([{"asked": q, "commits": []}])
    open_text = left_open(g_open)

    g_done = TurnGraph()
    r = g_done.request(q)
    g_done.add("evidence", {"status": "done", "sla": 99.9}, move="ops", for_=r)
    g_closed = join([{"asked": q, "commits": g_done.commits}])
    closed_text = left_open(g_closed)

    return open_text == q and closed_text == ""


def wf_10_figure_extraction_and_percentage_ratio(i: int) -> bool:
    """extract_figures + percentage-to-ratio attestation across varied formats."""
    rng = _rng(10, i)
    amount = rng.randint(1000, 99999)
    pct = Decimal(rng.randint(5, 95)) / Decimal(10)  # e.g. 0.5 .. 9.5
    ratio = (pct / Decimal(100)).normalize()

    prose = f"Total volume hit ${amount:,} (+{pct}% YoY) on build v{(i % 9) + 1}."
    figs = extract_figures(prose)
    if len(figs) != 2:
        return False

    graph = TurnGraph()
    req = graph.request("Verify volume growth")
    graph.add(
        "evidence",
        {"status": "done", "volume": amount, "yoy_ratio": float(ratio)},
        move="analyst",
        for_=req,
    )
    ok, _, summary = verify_report_attestation(prose, graph, for_=req)
    return ok and summary["attested_count"] == 2


DAILY_JOB_WORKFLOWS = [
    ("wf_01_cashflow_expense_attestation", wf_01_cashflow_expense_attestation),
    ("wf_02_chat_graph_extend_without_turn_key", wf_02_chat_graph_extend_without_turn_key),
    ("wf_03_multi_turn_join_and_extend_chain", wf_03_multi_turn_join_and_extend_chain),
    ("wf_04_cross_organ_consistency_and_revert", wf_04_cross_organ_consistency_and_revert),
    ("wf_05_cross_organ_contradiction_caught", wf_05_cross_organ_contradiction_caught),
    ("wf_06_entity_bound_attestation", wf_06_entity_bound_attestation),
    ("wf_07_hallucinated_figure_blocked", wf_07_hallucinated_figure_blocked),
    ("wf_08_nli_claim_gate", wf_08_nli_claim_gate),
    ("wf_09_left_open_request_tracking", wf_09_left_open_request_tracking),
    ("wf_10_figure_extraction_and_percentage_ratio", wf_10_figure_extraction_and_percentage_ratio),
]


def test_daily_jobs_10_of_10_canonical() -> None:
    """Verify all 10 daily-job workflows pass on their canonical case."""
    results = {name: fn(0) for name, fn in DAILY_JOB_WORKFLOWS}
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"Failed daily jobs: {failed}"
    assert len(results) == 10


@pytest.mark.parametrize("workflow_name,fn", DAILY_JOB_WORKFLOWS, ids=[n for n, _ in DAILY_JOB_WORKFLOWS])
def test_daily_jobs_3000_stress(workflow_name: str, fn) -> None:
    """Run 300 procedurally varied requests per workflow (3,000 total)."""
    passed = 0
    failed_indices: list[int] = []
    for i in range(300):
        if fn(i):
            passed += 1
        else:
            failed_indices.append(i)
    assert passed == 300, f"{workflow_name}: {passed}/300 passed; failed indices (first 5): {failed_indices[:5]}"
