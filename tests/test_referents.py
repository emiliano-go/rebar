"""Unit gates for the journaled session-referent table.

The 20-case multi-turn suite lives in tool_system/referents_test.py; this
file pins the properties a single case cannot show: bounded storage, journal
round-trip, TTL after reload, session isolation, provenance on every trace
entry, and compatibility with the non-generative pipeline's span contract.
"""
import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest

from core_py import referents


def table(session="s", journal=None, ttl=8):
    return referents.SessionReferents(session, journal_path=journal,
                                      ttl_turns=ttl)


def search(t, n=3, host="example.com"):
    rows = [{"url": "https://%s/%d" % (host, i), "title": "R%d" % i,
             "snippet": "snippet %d" % i} for i in range(1, n + 1)]
    t.note_search(rows)
    return rows


def test_search_list_is_indexed_and_capped():
    t = table()
    search(t, 8)
    rows = t.last_search_results
    assert [r["index"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["url"] == "https://example.com/1"
    assert rows[0]["spans"][0]["text"] == "snippet 1"


def test_hash_and_ordinal_forms_resolve():
    t = table()
    search(t)
    assert t.resolve("#2").text == "https://example.com/2"
    assert t.resolve("the second link").text == "https://example.com/2"
    assert t.resolve("result 3").text == "https://example.com/3"


def test_missing_index_offers_instead_of_guessing():
    t = table()
    search(t, 2)
    r = t.resolve("summarize #9")
    assert r.text == "summarize #9"
    assert r.offer and "#1..#2" in r.offer
    assert r.trace[-1]["status"] == "clarify"


def test_expired_referent_offers():
    t = table(ttl=1)
    search(t)
    t.tick()
    t.tick()
    r = t.resolve("#1")
    assert r.text == "#1" and "expired" in r.offer


def test_named_slots_resolve_and_offer():
    t = table()
    t.note_file("/tmp/x.py")
    assert t.resolve("explain that file").text == "explain /tmp/x.py"
    t.note_symbol("foo", path="/tmp/x.py")
    assert t.resolve("show that symbol").text == "show foo"
    t.note_bash("Traceback\nValueError: nope\n")
    assert t.resolve("explain that error").text == "explain ValueError: nope"

    empty = table()
    r = empty.resolve("explain that error")
    assert r.text == "explain that error" and r.offer


def test_sessions_are_isolated():
    a, b = table("a"), table("b")
    search(a, 2, host="a.example")
    search(b, 2, host="b.example")
    assert a.resolve("#2").text == "https://a.example/2"
    assert b.resolve("#2").text == "https://b.example/2"
    assert a.snapshot()["last_search_results"] != \
        b.snapshot()["last_search_results"]


def test_journal_round_trip(tmp_path):
    path = str(tmp_path / "j.jsonl")
    t = table("j", journal=path)
    search(t)
    t.note_file("/tmp/f.py", line=4)
    t.note_bash("out\n", command="echo", exit_code=0)
    t.tick()
    assert t.resolve("#2").text == "https://example.com/2"
    again = table("j", journal=path)
    assert again.snapshot() == t.snapshot()
    assert again.turn == 1
    assert again.last_file == "/tmp/f.py"


def test_journal_rows_are_inspectable(tmp_path):
    path = str(tmp_path / "j.jsonl")
    t = table("j", journal=path)
    search(t)
    rows = t.journal_rows()
    assert rows and all({"rev", "turn", "kind", "value"} <= set(r)
                        for r in rows)
    assert rows[0]["kind"] == "search"
    assert rows[0]["provenance"] == "web_search"
    assert [r["rev"] for r in rows] == sorted(r["rev"] for r in rows)


def test_ttl_survives_reload(tmp_path):
    path = str(tmp_path / "ttl.jsonl")
    t = table("ttl", journal=path, ttl=1)
    search(t)
    t.tick()
    t.tick()
    again = table("ttl", journal=path, ttl=1)
    assert again.resolve("#1").offer


def test_trace_has_provenance_and_is_bounded():
    t = table()
    search(t)
    r = t.resolve("#2")
    entry = r.trace[0]
    assert entry["status"] == "resolved"
    assert entry["provenance"] == "search_results[2].url"
    for i in range(referents.SessionReferents._INDEX_PATTERNS.__len__() + 60):
        t.resolve("#2")
    assert len(t.trace()) <= 40


def test_expand_sets_and_clears_offer():
    ctl = SimpleNamespace()
    t = referents.session_table(ctl)
    search(t)
    referents.expand(ctl, "summarize #9")
    offer = referents.take_offer(ctl)
    assert offer and "#9" in offer
    assert referents.take_offer(ctl) is None


def test_record_field_referent_still_expands():
    ctl = SimpleNamespace(
        _last_referent={"tool": "meetings", "id": "m1", "label": "standup",
                        "fields": {"time": "15:00", "date": "2026-12-18",
                                   "who": "Ana"}})
    text, steps = referents.expand(
        ctl, "schedule another at the same time with the same person")
    assert text == "schedule another on 2026-12-18 at 3pm with Ana"
    assert len(steps) == 2


def test_explicit_value_is_not_rewritten():
    t = table()
    t.note_file("/tmp/old.py")
    r = t.resolve("read this file: /tmp/new.py")
    assert r.text == "read this file: /tmp/new.py"
    assert not r.trace


def test_url_fragment_is_not_an_index():
    t = table()
    search(t)
    text = "open https://example.com/page#2 please"
    assert t.resolve(text).text == text


def test_web_sources_become_indexed_results():
    t = table()
    t.observe({"tool": "web",
               "sources": "1. [Alpha](https://a.example)\n"
                          "2. [Beta](https://b.example)",
               "summary": "Alpha is first [1]. Beta is second [2]."})
    rows = t.last_search_results
    assert [r["url"] for r in rows] == ["https://a.example",
                                       "https://b.example"]
    assert rows[0]["spans"][0]["text"] == "Alpha is first"
    assert rows[1]["spans"][0]["text"] == "Beta is second"


def test_records_are_not_search_results():
    t = table()
    t.observe({"tool": "meetings", "status": "done",
               "results": [{"id": "m1", "item": "standup"}]})
    assert t.last_search_results == []


def test_bounds_are_enforced():
    t = table()
    t.note_bash("x" * (referents.MAX_BASH_CHARS + 500))
    assert len(t.last_bash_stdout) == referents.MAX_BASH_CHARS
    t.note_answer_spans([{"span_id": "s", "text": "y" * 5000}])
    assert len(t.last_answer_spans[0]["text"]) == referents.MAX_SPAN_CHARS


def test_snapshot_is_a_copy_with_the_named_table():
    t = table()
    search(t)
    snap = t.snapshot()
    assert set(snap) >= {"last_search_results", "last_url", "last_file",
                         "last_symbol", "last_bash_stdout",
                         "last_answer_spans", "trace", "turn", "revision"}
    snap["last_search_results"][0]["url"] = "mutated"
    assert t.last_search_results[0]["url"] == "https://example.com/1"


def test_journal_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("REBAR_REFERENT_JOURNAL", "0")
    assert referents.journal_path("s") is None
    monkeypatch.delenv("REBAR_REFERENT_JOURNAL")
    monkeypatch.setenv("REBAR_REFERENT_JOURNAL_DIR", "/tmp/refs")
    assert referents.journal_path("s") == "/tmp/refs/s.jsonl"


def test_pipeline_result_interface():
    path = os.environ.get("REBAR_PIPELINE_PATH")
    if not path or not os.path.exists(path):
        pytest.skip("REBAR_PIPELINE_PATH not set to non_generative_pipeline.py")
    spec = importlib.util.spec_from_file_location("ng_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    span = module.EvidenceSpan(span_id="e1", source="https://x.example/doc",
                              text="Bash is a shell.", line_start=2,
                              line_end=2)
    result = module.PipelineResult(
        answered=True, answer="Bash is a shell.", abstain_reason=None,
        citations=(span,),
        verdict=module.VerificationVerdict(True, "entails", 1.0))
    t = table()
    t.observe(result)
    assert t.last_answer_spans[0]["span_id"] == "e1"
    assert t.last_answer_spans[0]["line_start"] == 2


def test_web_result_records_every_row_and_keeps_content():
    t = table()
    t.observe({"tool": "web", "status": "done",
               "sources": "1. [Alpha](https://a.example)\n"
                          "2. [Beta](https://b.example)\n"
                          "3. [Gamma](https://c.example)",
               "summary": "Alpha is first [1]. Beta is second [2]."})
    rows = t.last_search_results
    assert [r["url"] for r in rows] == ["https://a.example",
                                       "https://b.example",
                                       "https://c.example"]
    assert t.last_content and "Alpha is first" in t.last_content


def test_last_content_is_a_bounded_slot():
    from core_py.session_referents import MAX_CONTENT_CHARS
    t = table()
    t.note_content("x" * (MAX_CONTENT_CHARS + 500))
    assert len(t.last_content) == MAX_CONTENT_CHARS
    assert t.snapshot()["last_content"] == t.last_content
    # an abstention is not content: a refusal leaves the previous material
    # in place rather than becoming the thing "summarize that" points at.
    t.observe({"status": "abstain", "reason": "no_tool", "detail": "nope"})
    assert "nope" not in (t.last_content or "")


def test_no_tool_abstain_carries_a_next_step():
    ctl = SimpleNamespace()
    result = {"status": "abstain", "reason": "no_tool",
              "ask": "what is a mutex?"}
    referents.remember(ctl, result)
    assert result.get("advice")
    # a result that already offers something keeps its own offer
    kept = {"status": "abstain", "reason": "no_tool",
            "advice": "I can search online for it - want me to?"}
    referents.remember(ctl, kept)
    assert kept["advice"] == "I can search online for it - want me to?"


def test_late_result_is_observed_once():
    ctl = SimpleNamespace()
    result = {"tool": "web", "status": "done",
              "sources": "1. [Alpha](https://a.example)",
              "summary": "Alpha [1]."}
    referents.remember(ctl, result)
    before = ctl._referent_sessions
    table_obj = next(iter(before.values()))
    rev = table_obj.revision
    referents.observe(ctl, result)
    assert table_obj.revision == rev  # same object: no second observation
    other = {"tool": "web", "status": "done",
             "sources": "1. [Beta](https://b.example)", "summary": "Beta [1]."}
    referents.observe(ctl, other)
    assert table_obj.revision > rev
    assert table_obj.last_search_results[0]["url"] == "https://b.example"
