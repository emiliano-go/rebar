"""Tests for the CAG prototype: gate order, currency precision, no leakage."""
from __future__ import annotations

import datetime as dt

from cag_gate import (SessionView, commit_check, content_words, gate,
                      infer_contract, ledger_record, parse_date, values_of)


def _view(sid, date, text, score=1.0, rank=0, user=None, assistant=None):
    return SessionView(session_id=sid, date=parse_date(date), text=text,
                       score=score, rank=rank,
                       user_text=user if user is not None else text,
                       assistant_text=assistant or "")


def test_content_words_deterministic():
    assert content_words("What was my personal best time?") == [
        "personal", "best", "time"]


def test_parse_date():
    assert parse_date("2023/04/10 (Mon)") == dt.date(2023, 4, 10)
    assert parse_date("2023-04-10") == dt.date(2023, 4, 10)
    assert parse_date("unknown date") is None


def test_currency_rejects_superseded_value():
    contract = infer_contract("What was my personal best time in the 5K?",
                              "knowledge-update", "2023/06/01")
    old = _view("s0", "2023/05/25", "my personal best time was 27:12")
    new = _view("s1", "2023/05/27", "hoping to beat my personal best time of 25:50")
    out = {s.view.session_id: s for s in gate([old, new], contract).supports}
    assert out["s0"].eligibility.currency is False
    assert out["s1"].eligibility.currency is True


def test_context_only_newer_session_does_not_supersede():
    contract = infer_contract("What was my personal best time in the 5K?",
                              "knowledge-update", "2023/06/01")
    old = _view("s0", "2023/05/25", "my personal best time was 27:12")
    new = _view("s1", "2023/05/27", "I am training for a personal best attempt")
    out = {s.view.session_id: s for s in gate([old, new], contract).supports}
    assert out["s0"].eligibility.currency is True


def test_authority_is_presence_not_length():
    # user states the preference once; the assistant paraphrases it at length
    contract = infer_contract("What do I prefer for coffee?",
                              "single-session-preference", "2023/06/01")
    v = _view("s0", "2023/05/01", "user: I prefer light roast coffee " * 2,
              user="I prefer light roast coffee",
              assistant=("You prefer light roast coffee. " * 200))
    e = gate([v], contract).supports[0].eligibility
    assert e.authority is True


def test_authority_rejects_when_expected_role_absent():
    contract = infer_contract("What did you suggest for coffee?",
                              "single-session-assistant", "2023/06/01")
    v = _view("s0", "2023/05/01", "I like coffee",
              user="I like coffee", assistant="")
    e = gate([v], contract).supports[0].eligibility
    assert e.authority is False


def test_consumer_time_rejects_future_session():
    contract = infer_contract("How many runs?", "multi-session", "2023/05/01")
    v = _view("s0", "2023/05/02", "a run happened")
    e = gate([v], contract).supports[0].eligibility
    assert e.valid_time is False


def test_prefilter_recovers_support_postrank_budget_drops():
    contract = infer_contract("What was my personal best time?",
                              "knowledge-update", "2023/06/01")
    # top-ranked is the stale session, the admissible one is ranked lower
    stale = _view("old", "2023/05/01", "personal best time 27:12", score=9.0, rank=0)
    fresh = _view("new", "2023/05/02", "personal best time 25:50", score=1.0, rank=1)
    post = gate([stale, fresh], contract, order="postrank", budget=1)
    pre = gate([stale, fresh], contract, order="prefilter", budget=1)
    assert post.chosen() is None
    assert pre.chosen().view.session_id == "new"


def test_ledger_marks_excluded_not_never_retrieved():
    contract = infer_contract("What was my personal best time?",
                              "knowledge-update", "2023/06/01")
    old = _view("s0", "2023/05/25", "personal best time 27:12")
    new = _view("s1", "2023/05/27", "personal best time 25:50")
    rec = ledger_record(gate([old, new], contract), {"s1"})
    assert [e["session"] for e in rec["excluded"]] == ["s0"]
    assert rec["gold_excluded"] == []
    assert rec["gold_admitted"] == ["s1"]


def test_no_gold_leakage_in_decisions():
    """Flipping every gold marker must not change one gate decision."""
    question = "What was my personal best time?"
    contract = infer_contract(question, "knowledge-update", "2023/06/01")
    views = [_view("s0", "2023/05/25", "personal best time 27:12"),
             _view("s1", "2023/05/27", "personal best time 25:50")]
    a = gate(views, contract).ledger()
    # gold is only consumed by ledger_record, after decisions
    b = ledger_record(gate(views, contract), {"s0"})
    c = ledger_record(gate(views, contract), {"s1"})
    assert a["excluded"] == b["excluded"] == c["excluded"]
    assert a["support_set"] == b["support_set"] == c["support_set"]
    # the gold-dependent fields are the only ones that differ
    assert b["gold_excluded"] == ["s0"] and c["gold_excluded"] == []
    assert b["gold_admitted"] == [] and c["gold_admitted"] == ["s1"]


def test_commit_shape_mismatch():
    contract = infer_contract("How much did I spend?", "single-session-user",
                              "2023/06/01")
    ok, reasons = commit_check("banana", None, contract)
    assert not ok and "intent:expected-money" in reasons


def test_commit_currency_flags_stale_answer():
    contract = infer_contract("What was my personal best time?",
                              "knowledge-update", "2023/06/01")
    views = [_view("s0", "2023/05/25", "personal best time 27:12"),
             _view("s1", "2023/05/27", "personal best time 25:50")]
    chosen = gate(views, contract).supports[1]
    ok, reasons = commit_check("27:12", chosen, contract, views)
    assert not ok and "currency:answer-superseded" in reasons
    ok2, _ = commit_check("25:50", chosen, contract, views)
    assert ok2
