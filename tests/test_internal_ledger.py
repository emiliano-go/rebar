"""Tests for organ.internal.ledger: append-only session world state."""

from __future__ import annotations

import pytest

from organ.graph.errors import GraphError
from organ.internal.ledger import Ledger, LedgerError


def _rec(ledger: Ledger, turn: int, key: str, value, kind: str = "user",
         ref: str = "msg", entity: str = "") -> str:
    return ledger.record(turn, key, value, kind, ref, entity)


def test_error_is_graph_error_with_reason() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "a", 1, kind="user", ref="x")
    with pytest.raises(LedgerError) as info:
        ledger.record(0, "a", 1, "bogus", "x")
    assert isinstance(info.value, GraphError)
    assert info.value.reason == "unknown_source"


def test_record_returns_sequential_ids() -> None:
    ledger = Ledger()
    assert _rec(ledger, 0, "cwd", "/a") == "led_1"
    assert _rec(ledger, 0, "cwd", "/b", ref="other") == "led_2"


def test_current_returns_latest_entry() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "cwd", "/a")
    _rec(ledger, 2, "cwd", "/b")
    entry = ledger.current("cwd")
    assert entry is not None
    assert entry["value"] == "/b"
    assert entry["turn"] == 2
    assert entry["id"] == "led_2"


def test_current_is_none_for_unknown_key_or_entity() -> None:
    ledger = Ledger()
    assert ledger.current("cwd") is None
    _rec(ledger, 0, "status", "open", entity="ticket-1")
    assert ledger.current("status") is None
    assert ledger.current("status", entity="ticket-2") is None
    assert ledger.current("status", entity="ticket-1")["value"] == "open"


def test_entities_are_independent() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "status", "open", entity="a")
    _rec(ledger, 0, "status", "closed", entity="b", ref="other")
    assert ledger.current("status", entity="a")["value"] == "open"
    assert ledger.current("status", entity="b")["value"] == "closed"


def test_values_are_json_normalized() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "pair", (1, 2))
    assert ledger.current("pair")["value"] == [1, 2]


@pytest.mark.parametrize("bad", [{1: "x"}, {"a", "b"}, b"raw", float("nan"), object()])
def test_non_json_value_is_rejected(bad) -> None:
    ledger = Ledger()
    with pytest.raises(LedgerError) as info:
        _rec(ledger, 0, "k", bad)
    assert info.value.reason == "not_json"
    assert ledger.current("k") is None


def test_rejected_record_changes_nothing() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "k", "ok")
    with pytest.raises(LedgerError):
        _rec(ledger, 5, "k", {1: "x"})
    assert len(ledger.history("k")) == 1
    # The rejected turn 5 did not advance the clock.
    _rec(ledger, 1, "k", "next")


def test_nested_value_is_deep_copied_on_record() -> None:
    ledger = Ledger()
    source = {"items": [1, 2]}
    _rec(ledger, 0, "bag", source)
    source["items"].append(3)
    assert ledger.current("bag")["value"] == {"items": [1, 2]}


def test_reads_return_deep_copies() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "bag", {"items": [1]})
    got = ledger.current("bag")
    got["value"]["items"].append(99)
    got["value"] = "tampered"
    assert ledger.current("bag")["value"] == {"items": [1]}

    hist = ledger.history("bag")
    hist[0]["value"]["items"].clear()
    assert ledger.history("bag")[0]["value"] == {"items": [1]}

    found = ledger.candidates(lambda e: True)
    found[0]["value"]["items"].append(7)
    assert ledger.candidates(lambda e: True)[0]["value"] == {"items": [1]}


@pytest.mark.parametrize("kwargs", [
    {"turn": True},
    {"turn": "1"},
    {"turn": 1.0},
    {"turn": -1},
    {"key": ""},
    {"key": "   "},
    {"key": 3},
    {"entity": 3},
    {"source_ref": ""},
    {"source_ref": None},
    {"source_kind": "guess"},
])
def test_record_rejects_bad_fields(kwargs) -> None:
    ledger = Ledger()
    args = {"turn": 0, "key": "k", "value": 1, "source_kind": "user", "source_ref": "r"}
    args.update(kwargs)
    with pytest.raises(LedgerError):
        ledger.record(args["turn"], args["key"], args["value"], args["source_kind"],
                      args["source_ref"], args.get("entity", ""))
    assert ledger.history("k") == []


def test_turns_must_not_go_backwards_for_record() -> None:
    ledger = Ledger()
    _rec(ledger, 3, "k", 1)
    _rec(ledger, 3, "k", 2, ref="same-turn")  # equal turn is allowed
    with pytest.raises(LedgerError) as info:
        _rec(ledger, 2, "k", 3)
    assert info.value.reason == "turn_backwards"


def test_turns_must_not_go_backwards_across_invalidate() -> None:
    ledger = Ledger()
    _rec(ledger, 4, "k", 1, kind="tool_result", ref="t", entity="e")
    ledger.invalidate("e", 5, "changed")
    with pytest.raises(LedgerError) as info:
        _rec(ledger, 4, "k", 2)
    assert info.value.reason == "turn_backwards"
    with pytest.raises(LedgerError) as info:
        ledger.invalidate("e", 4, "late")
    assert info.value.reason == "turn_backwards"


def test_first_turn_may_be_zero() -> None:
    ledger = Ledger()
    assert _rec(ledger, 0, "k", 1) == "led_1"


def test_invalidate_marks_tool_result_entries_stale_and_keeps_history() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "ticket_id", "T-1", kind="tool_result", ref="search", entity="order")
    _rec(ledger, 1, "status", "open", kind="tool_result", ref="get", entity="order")
    marked = ledger.invalidate("order", 2, "order was cancelled")
    assert marked == 2
    assert ledger.current("ticket_id", entity="order") is None
    assert ledger.current("status", entity="order") is None
    hist = ledger.history("status", entity="order")
    assert len(hist) == 1
    assert hist[0]["stale"] is True
    assert hist[0]["stale_turn"] == 2
    assert hist[0]["stale_reason"] == "order was cancelled"
    assert hist[0]["value"] == "open"


def test_invalidate_leaves_user_and_default_entries_alone() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "owner", "ann", kind="user", ref="msg", entity="order")
    _rec(ledger, 0, "region", "eu", kind="default", ref="config", entity="order")
    _rec(ledger, 0, "total", 9, kind="tool_result", ref="t", entity="order")
    assert ledger.invalidate("order", 1, "refresh") == 1
    assert ledger.current("owner", entity="order")["value"] == "ann"
    assert ledger.current("region", entity="order")["value"] == "eu"
    assert ledger.current("total", entity="order") is None


def test_invalidate_does_not_touch_other_entities() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "total", 9, kind="tool_result", ref="t", entity="order-1")
    _rec(ledger, 0, "total", 4, kind="tool_result", ref="t", entity="order-2")
    ledger.invalidate("order-1", 1, "refresh")
    assert ledger.current("total", entity="order-2")["value"] == 4


def test_invalidate_only_marks_live_entries_once() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "total", 9, kind="tool_result", ref="t", entity="o")
    assert ledger.invalidate("o", 1, "first") == 1
    assert ledger.invalidate("o", 2, "second") == 0
    hist = ledger.history("total", entity="o")
    assert hist[0]["stale_turn"] == 1
    assert hist[0]["stale_reason"] == "first"


def test_invalidate_with_no_matching_entries_returns_zero() -> None:
    ledger = Ledger()
    assert ledger.invalidate("nothing", 0, "reason") == 0


def test_new_tool_result_after_invalidate_is_current() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "total", 9, kind="tool_result", ref="t", entity="o")
    ledger.invalidate("o", 1, "changed")
    _rec(ledger, 1, "total", 12, kind="tool_result", ref="t2", entity="o")
    assert ledger.current("total", entity="o")["value"] == 12
    assert len(ledger.history("total", entity="o")) == 2


@pytest.mark.parametrize("bad", [{"entity": ""}, {"entity": 1}, {"reason": ""}])
def test_invalidate_rejects_bad_arguments(bad) -> None:
    ledger = Ledger()
    _rec(ledger, 0, "total", 9, kind="tool_result", ref="t", entity="o")
    args = {"entity": "o", "turn": 1, "reason": "r"}
    args.update(bad)
    with pytest.raises(LedgerError):
        ledger.invalidate(args["entity"], args["turn"], args["reason"])
    assert ledger.current("total", entity="o")["value"] == 9


def test_history_is_chronological_and_filtered() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "cwd", "/a")
    _rec(ledger, 1, "cwd", "/b")
    _rec(ledger, 1, "other", "x")
    _rec(ledger, 2, "cwd", "/c", entity="proj")
    hist = ledger.history("cwd")
    assert [e["value"] for e in hist] == ["/a", "/b"]
    assert [e["value"] for e in ledger.history("cwd", entity="proj")] == ["/c"]
    assert ledger.history("missing") == []


def test_same_turn_same_source_different_values_is_not_a_conflict() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "k", "first", kind="user", ref="msg-1")
    _rec(ledger, 1, "k", "second", kind="user", ref="msg-1")
    assert ledger.conflicts() == []
    assert ledger.current("k")["value"] == "second"


def test_same_turn_same_value_from_different_sources_is_not_a_conflict() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "k", "same", kind="user", ref="msg")
    _rec(ledger, 1, "k", "same", kind="tool_result", ref="lookup")
    assert ledger.conflicts() == []
    assert ledger.current("k")["value"] == "same"


def test_same_turn_different_values_from_different_sources_conflict() -> None:
    ledger = Ledger()
    _rec(ledger, 2, "ticket_id", "T-1", kind="user", ref="msg")
    _rec(ledger, 2, "ticket_id", "T-9", kind="tool_result", ref="search")
    assert ledger.conflicts() == [("ticket_id", "")]
    with pytest.raises(LedgerError) as info:
        ledger.current("ticket_id")
    assert info.value.reason == "conflict"
    assert isinstance(info.value, GraphError)


def test_conflict_is_detected_when_default_disagrees_with_user() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "cwd", "/home", kind="default", ref="config")
    _rec(ledger, 0, "cwd", "/srv", kind="user", ref="msg")
    assert ledger.conflicts() == [("cwd", "")]


def test_conflict_on_different_refs_with_same_kind() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "total", 1, kind="tool_result", ref="tool_a", entity="o")
    _rec(ledger, 0, "total", 2, kind="tool_result", ref="tool_b", entity="o")
    assert ledger.conflicts() == [("total", "o")]


def test_conflict_is_scoped_to_key_and_entity() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "k", "a", kind="user", ref="m", entity="e1")
    _rec(ledger, 1, "k", "b", kind="tool_result", ref="t", entity="e2")
    _rec(ledger, 1, "k", "c", kind="user", ref="m", entity="e2")
    _rec(ledger, 1, "other", "x", kind="user", ref="m")
    _rec(ledger, 1, "other", "y", kind="tool_result", ref="t")
    assert ledger.conflicts() == [("k", "e2"), ("other", "")]
    assert ledger.current("k", entity="e1")["value"] == "a"
    with pytest.raises(LedgerError):
        ledger.current("other")


def test_conflict_disappears_when_a_conflicting_side_is_invalidated() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "k", "user-says", kind="user", ref="m", entity="e")
    _rec(ledger, 1, "k", "tool-says", kind="tool_result", ref="t", entity="e")
    assert ledger.conflicts() == [("k", "e")]
    ledger.invalidate("e", 2, "tool output retracted")
    assert ledger.conflicts() == []
    assert ledger.current("k", entity="e")["value"] == "user-says"


def test_conflict_across_different_turns_is_not_a_conflict() -> None:
    ledger = Ledger()
    _rec(ledger, 1, "k", "old", kind="user", ref="m")
    _rec(ledger, 2, "k", "new", kind="tool_result", ref="t")
    assert ledger.conflicts() == []
    assert ledger.current("k")["value"] == "new"


def test_candidates_newest_first_and_non_stale_only() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "path", "/a/x.py", kind="tool_result", ref="ls", entity="fs")
    _rec(ledger, 1, "path", "/b/y.py", kind="tool_result", ref="ls", entity="fs")
    _rec(ledger, 2, "path", "/c/x.py", kind="tool_result", ref="ls", entity="fs")
    ledger.invalidate("fs", 3, "moved")
    _rec(ledger, 3, "path", "/d/x.py", kind="user", ref="msg")
    _rec(ledger, 3, "label", "keep", kind="user", ref="msg")
    found = ledger.candidates(lambda e: e["value"].endswith("x.py"))
    assert [e["value"] for e in found] == ["/d/x.py"]
    everything = ledger.candidates(lambda e: True)
    assert [e["id"] for e in everything] == ["led_5", "led_4"]


def test_candidates_order_is_newest_first() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "n", 1)
    _rec(ledger, 1, "n", 2, ref="b")
    _rec(ledger, 2, "n", 3, ref="c")
    values = [e["value"] for e in ledger.candidates(lambda e: True)]
    assert values == [3, 2, 1]


def test_candidates_predicate_gets_copies() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "bag", {"x": 1})

    def mutate(entry):
        entry["value"]["x"] = 500
        return False

    assert ledger.candidates(mutate) == []
    assert ledger.current("bag")["value"] == {"x": 1}


def test_candidates_predicate_must_return_bool() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "k", 1)
    with pytest.raises(LedgerError) as info:
        ledger.candidates(lambda e: "yes")
    assert info.value.reason == "wrong_type"


def test_candidates_empty_ledger() -> None:
    assert Ledger().candidates(lambda e: True) == []


def test_candidates_can_match_on_source_fields() -> None:
    ledger = Ledger()
    _rec(ledger, 0, "a", 1, kind="user", ref="m")
    _rec(ledger, 0, "b", 2, kind="tool_result", ref="t")
    found = ledger.candidates(lambda e: e["source_kind"] == "tool_result")
    assert [e["key"] for e in found] == ["b"]


def test_empty_ledger_reads() -> None:
    ledger = Ledger()
    assert ledger.current("anything") is None
    assert ledger.history("anything") == []
    assert ledger.conflicts() == []
    assert ledger.candidates(lambda e: True) == []


def test_current_validates_key_type() -> None:
    ledger = Ledger()
    with pytest.raises(LedgerError) as info:
        ledger.current(None)
    assert info.value.reason == "wrong_type"


def test_newer_observation_settles_an_older_conflict() -> None:
    ledger = Ledger()
    ledger.record(1, "cwd", "/a", "user", "msg1")
    ledger.record(1, "cwd", "/b", "tool_result", "pwd")
    ledger.record(2, "cwd", "/c", "tool_result", "pwd")
    assert ledger.current("cwd")["value"] == "/c"
    assert ledger.conflicts() == []
