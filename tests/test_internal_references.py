"""Tests for organ.internal.references: "it", "that file", "the previous one" from the ledger."""

from __future__ import annotations

import pytest

from organ.graph.errors import GraphError
from organ.internal.ledger import Ledger
from organ.internal.references import ReferenceRequestError, resolve


def _ledger() -> Ledger:
    ledger = Ledger()
    ledger.record(1, "string", "/a/one.txt", "tool_result", "list_files")
    ledger.record(2, "string", "/a/two.txt", "tool_result", "list_files")
    ledger.record(2, "count", 3, "user", "turn-2-text")
    return ledger


def test_error_is_graph_error_with_reason() -> None:
    with pytest.raises(ReferenceRequestError) as info:
        resolve("  ", _ledger())
    assert isinstance(info.value, GraphError)
    assert info.value.reason == "empty_value"


def test_newest_candidate_wins_when_it_clears_the_margin() -> None:
    result = resolve("that file", _ledger(), "string")
    assert result.status == "done"
    assert result.referent.value == "/a/two.txt"
    assert result.referent.turn == 2


def test_type_filter_keeps_only_matching_values() -> None:
    result = resolve("it", _ledger(), "integer")
    assert result.status == "done"
    assert result.referent.value == 3


def test_no_candidate_of_the_type_is_missing() -> None:
    result = resolve("it", _ledger(), "boolean")
    assert result.status == "missing"
    assert result.reason == "no_candidates"


def test_empty_ledger_is_missing() -> None:
    assert resolve("it", Ledger()).status == "missing"


def test_same_turn_candidates_are_ambiguous_below_margin() -> None:
    ledger = Ledger()
    ledger.record(3, "string", "/a/x", "tool_result", "find")
    ledger.record(3, "string", "/a/y", "tool_result", "find")
    result = resolve("the previous one", ledger, "string")
    assert result.status == "ambiguous"
    assert result.reason == "below_margin"
    assert {c.value for c in result.candidates} == {"/a/x", "/a/y"}


def test_recency_gap_at_or_above_margin_is_decisive() -> None:
    ledger = Ledger()
    ledger.record(1, "string", "/old", "tool_result", "find")
    ledger.record(2, "string", "/new", "tool_result", "find")
    result = resolve("that", ledger, "string", margin=0.5, decay=0.5)
    assert result.status == "done"
    assert result.referent.value == "/new"


def test_recency_gap_below_margin_is_ambiguous() -> None:
    ledger = Ledger()
    ledger.record(1, "string", "/old", "tool_result", "find")
    ledger.record(2, "string", "/new", "tool_result", "find")
    result = resolve("that", ledger, "string", margin=0.6, decay=0.5)
    assert result.status == "ambiguous"


def test_equal_values_collapse_to_one_referent() -> None:
    ledger = Ledger()
    ledger.record(1, "string", "/same", "tool_result", "find")
    ledger.record(2, "string", "/same", "tool_result", "find")
    result = resolve("it", ledger, "string")
    assert result.status == "done"
    assert len(result.candidates) == 1


def test_default_values_are_not_referents() -> None:
    ledger = Ledger()
    ledger.record(1, "string", "/schema-default", "default", "schema")
    assert resolve("it", ledger, "string").status == "missing"


def test_invalidated_results_are_not_referents() -> None:
    ledger = Ledger()
    ledger.record(1, "string", "/gone", "tool_result", "find", entity="x")
    ledger.invalidate("x", 2, "deleted")
    assert resolve("it", ledger, "string").status == "missing"


def test_scorer_can_choose_between_close_candidates() -> None:
    ledger = Ledger()
    ledger.record(3, "string", "/a/x", "tool_result", "find")
    ledger.record(3, "string", "/a/y", "tool_result", "find")

    def scorer(surface, referents):
        return {r.entry_id: (1.0 if r.value.endswith("y") else 0.0) for r in referents}

    result = resolve("the previous one", ledger, "string", scorer=scorer)
    assert result.status == "done"
    assert result.referent.value == "/a/y"


def test_scorer_must_score_every_candidate() -> None:
    result = resolve("it", _ledger(), "string", scorer=lambda s, refs: {refs[0].entry_id: 1.0})
    assert result.status == "failed"
    assert result.reason == "scorer_incomplete"


def test_scorer_cannot_name_an_entry_outside_the_candidates() -> None:
    result = resolve("it", _ledger(), "string",
                     scorer=lambda s, refs: {**{r.entry_id: 0.5 for r in refs},
                                             "led_99": 1.0})
    assert result.status == "failed"
    assert result.reason == "scorer_out_of_set"


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), True])
def test_scorer_scores_must_be_in_unit_interval(bad) -> None:
    result = resolve("it", _ledger(), "string",
                     scorer=lambda s, refs: {r.entry_id: bad for r in refs})
    assert result.status == "failed"
    assert result.reason == "scorer_bad_score"


def test_expected_type_must_be_a_schema_type() -> None:
    with pytest.raises(ReferenceRequestError) as info:
        resolve("it", _ledger(), "path")
    assert info.value.reason == "invalid_type"


@pytest.mark.parametrize("kwargs", [{"margin": 1.5}, {"decay": 0.0}, {"decay": 2.0}])
def test_invalid_margin_or_decay_is_rejected(kwargs) -> None:
    with pytest.raises(ReferenceRequestError):
        resolve("it", _ledger(), "string", **kwargs)
