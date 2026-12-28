"""Tests for organ.internal.preconditions: unmet needs, providers, and verification after."""

from __future__ import annotations

import pytest

from organ.graph.errors import GraphError
from organ.internal.ledger import Ledger
from organ.internal.preconditions import Need, PreconditionError, check, verify

TOOLS = [
    {"name": "login", "description": "Sign in", "needs": [], "provides": ["login"]},
    {"name": "search", "description": "Find documents", "needs": ["login"],
     "provides": ["doc_id"]},
    {"name": "open", "description": "Open a document", "needs": ["login", "doc_id"],
     "provides": []},
    {"name": "send", "description": "Send a message", "needs": ["login"], "provides": []},
]


def _states(report) -> dict:
    return {(s.need.key, s.need.entity): s for s in report.needs}


def test_error_is_graph_error_with_reason() -> None:
    bad = [{"name": "x", "needs": 5}]
    with pytest.raises(PreconditionError) as info:
        check(["x"], bad, Ledger())
    assert isinstance(info.value, GraphError)
    assert info.value.reason == "wrong_type"


def test_unmet_needs_list_their_providers_with_readiness() -> None:
    report = check(["open"], TOOLS, Ledger())
    assert report.status == "missing"
    states = _states(report)
    login = states[("login", "")]
    assert login.status == "unmet"
    assert [p.name for p in login.providers] == ["login"]
    assert login.providers[0].ready is True
    doc = states[("doc_id", "")]
    assert [(p.name, p.ready) for p in doc.providers] == [("search", False)]


def test_provider_is_ready_only_when_its_own_needs_are_met() -> None:
    ledger = Ledger()
    ledger.record(1, "login", True, "tool_result", "login")
    report = check(["open"], TOOLS, ledger)
    doc = _states(report)[("doc_id", "")]
    assert [(p.name, p.ready) for p in doc.providers] == [("search", True)]


def test_met_needs_are_reported_met_and_done_when_all_are_met() -> None:
    ledger = Ledger()
    ledger.record(1, "login", True, "tool_result", "login")
    ledger.record(1, "doc_id", "d-9", "tool_result", "search")
    report = check(["open"], TOOLS, ledger)
    assert report.status == "done"
    assert all(s.status == "met" for s in report.needs)


def test_needs_are_deduplicated_across_operations() -> None:
    report = check(["open", "send"], TOOLS, Ledger())
    keys = [(s.need.key, s.need.entity) for s in report.needs]
    assert keys.count(("login", "")) == 1


def test_need_with_no_provider_is_missing_with_reason() -> None:
    tools = [{"name": "run", "needs": ["gpu"], "provides": []}]
    report = check(["run"], tools, Ledger())
    assert report.status == "missing"
    state = _states(report)[("gpu", "")]
    assert state.reason == "no_provider"
    assert state.providers == ()


def test_unknown_operation_fails() -> None:
    report = check(["ghost"], TOOLS, Ledger())
    assert report.status == "failed"
    assert report.reason == "unknown_operation:ghost"


def test_entity_scoped_need_is_met_only_by_the_same_entity() -> None:
    tools = [
        {"name": "read", "needs": [{"key": "doc_id", "entity": "report"}], "provides": []},
        {"name": "find", "needs": [], "provides": [{"key": "doc_id"}]},
    ]
    ledger = Ledger()
    ledger.record(1, "doc_id", "x", "tool_result", "find", entity="other")
    report = check(["read"], tools, ledger)
    assert report.status == "missing"
    assert _states(report)[("doc_id", "report")].status == "unmet"

    ledger.record(2, "doc_id", "r", "tool_result", "find", entity="report")
    assert check(["read"], tools, ledger).status == "done"


def test_provider_without_entity_serves_any_entity_of_the_key() -> None:
    tools = [
        {"name": "read", "needs": [{"key": "doc_id", "entity": "report"}], "provides": []},
        {"name": "find", "needs": [], "provides": ["doc_id"]},
    ]
    state = _states(check(["read"], tools, Ledger()))[("doc_id", "report")]
    assert [p.name for p in state.providers] == ["find"]


def test_conflicting_ledger_values_make_the_need_ambiguous() -> None:
    ledger = Ledger()
    ledger.record(1, "login", True, "user", "turn-text")
    ledger.record(1, "login", False, "tool_result", "login")
    report = check(["open"], TOOLS, ledger)
    assert report.status == "ambiguous"
    assert _states(report)[("login", "")].reason == "conflict"


def test_verify_is_done_once_every_need_is_met() -> None:
    ledger = Ledger()
    before = check(["open"], TOOLS, ledger)
    assert before.status == "missing"

    ledger.record(1, "login", True, "tool_result", "login")
    ledger.record(1, "doc_id", "d-9", "tool_result", "search")
    after = verify(before, ledger)
    assert after.status == "done"
    assert all(s.status == "met" for s in after.needs)


def test_verify_fails_listing_the_needs_still_unmet() -> None:
    ledger = Ledger()
    before = check(["open"], TOOLS, ledger)
    ledger.record(1, "login", True, "tool_result", "login")
    after = verify(before, ledger)
    assert after.status == "failed"
    assert after.reason == "still_unmet"
    unmet = {s.need.key for s in after.needs if s.status == "unmet"}
    assert unmet == {"doc_id"}


def test_verify_reads_the_ledger_not_the_earlier_report() -> None:
    ledger = Ledger()
    met = Ledger()
    met.record(1, "login", True, "tool_result", "login")
    report = check(["send"], TOOLS, met)
    assert report.status == "done"
    assert verify(report, ledger).status == "failed"


def test_verify_turns_a_stale_fact_into_a_failure() -> None:
    tools = [{"name": "send", "needs": [{"key": "login", "entity": "acct"}], "provides": []}]
    ledger = Ledger()
    ledger.record(1, "login", True, "tool_result", "login", entity="acct")
    report = check(["send"], tools, ledger)
    assert report.status == "done"
    ledger.invalidate("acct", 2, "session expired")
    after = verify(report, ledger)
    assert after.status == "failed"
    assert after.reason == "still_unmet"


def test_verify_passes_a_failed_report_through_unchanged() -> None:
    failed = check(["ghost"], TOOLS, Ledger())
    assert verify(failed, Ledger()) is failed


def test_need_dataclass_defaults_to_session_wide() -> None:
    assert Need("login") == Need("login", "")
