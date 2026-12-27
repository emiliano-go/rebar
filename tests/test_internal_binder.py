"""Tests for organ.internal.binder: legal candidates per argument, ranker picks, verify."""

from __future__ import annotations

import pytest

from organ.graph.errors import GraphError
from organ.graph.schema import SchemaError, validate
from organ.internal.binder import BinderError, bind, candidates_for
from organ.internal.mentions import scan

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "City name"},
        "days": {"type": "integer"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "limit": {"type": "integer"},
    },
    "required": ["city", "days", "unit"],
}


def _entry(entry_id: str, key: str, value, stale: bool = False) -> dict:
    return {"id": entry_id, "key": key, "value": value, "stale": stale}


def _choose(picks: dict):
    """Ranker that answers each listed slot with the first candidate of the given source.

    Sources are mention, ledger, enum, default or absent. A slot not listed fails the test.
    """
    def ranker(slot, cands):
        wanted = picks[slot]
        for cand in cands:
            if cand.source == wanted:
                return cand.cid
        raise AssertionError(f"no {wanted!r} candidate for {slot}")
    return ranker


NO_LIMIT = _choose({"limit": "absent"})
# "Paris" is the first string candidate for city (the numbers are legal strings too).
STD = _choose({"city": "mention", "limit": "absent"})


def _by_name(result) -> dict:
    return {b.name: b for b in result.bindings}


def test_error_is_graph_error_with_reason() -> None:
    with pytest.raises(BinderError) as info:
        bind(SCHEMA, ["not a mention"])
    assert isinstance(info.value, GraphError)
    assert info.value.reason == "wrong_type"


def test_one_candidate_per_required_slot_binds_directly() -> None:
    mentions = scan('"Paris" for 3 days')
    result = bind(SCHEMA, mentions, fixed={"unit": "celsius"}, ranker=STD)
    assert result.status == "done"
    assert result.arguments == {"unit": "celsius", "city": "Paris", "days": 3}
    assert "limit" not in result.arguments


def test_integer_slot_takes_the_numeric_value_of_a_mention() -> None:
    result = bind(SCHEMA, scan('"Paris" for 1,200 days'), fixed={"unit": "celsius"},
                  ranker=STD)
    assert result.arguments["days"] == 1200


def test_optional_slot_with_nothing_to_offer_is_absent() -> None:
    result = bind(SCHEMA, [], fixed={"unit": "celsius", "city": "x", "days": 1})
    assert result.status == "done"
    assert "limit" not in result.arguments
    assert _by_name(result)["limit"].source == "absent"


def test_optional_slot_with_a_candidate_is_a_choice_for_the_ranker() -> None:
    mentions = scan('"Paris" for 3 days')
    unresolved = bind(SCHEMA, mentions, fixed={"unit": "celsius"})
    assert _by_name(unresolved)["limit"].status == "ambiguous"

    omitted = bind(SCHEMA, mentions, fixed={"unit": "celsius"}, ranker=STD)
    assert omitted.status == "done"
    assert "limit" not in omitted.arguments


def test_required_string_with_no_candidate_needs_generation() -> None:
    schema = {"type": "object", "properties": {"body": {"type": "string"}},
              "required": ["body"]}
    result = bind(schema, [])
    assert result.status == "needs_generation"
    assert _by_name(result)["body"].source == "needs_generation"
    assert "body" not in result.arguments


def test_required_non_string_with_no_candidate_is_missing() -> None:
    result = bind(SCHEMA, scan('"Paris" and "fahrenheit"'), fixed={"unit": "celsius"})
    binding = _by_name(result)["days"]
    assert binding.status == "missing"
    assert binding.reason == "no_candidate"
    assert result.status == "missing"


def test_type_filter_rejects_fractions_for_integer_slots() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3.5 days'), fixed={"unit": "celsius"})
    assert _by_name(result)["days"].status == "missing"


def test_several_distinct_candidates_without_ranker_are_ambiguous() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3 days, 5 nights'), fixed={"unit": "celsius"})
    binding = _by_name(result)["days"]
    assert binding.status == "ambiguous"
    assert binding.reason == "several_candidates"
    assert result.status == "ambiguous"


def test_ranker_picks_among_candidates_only() -> None:
    calls: list[tuple[str, tuple[str, ...]]] = []

    def ranker(slot, cands):
        calls.append((slot, tuple(c.cid for c in cands)))
        return cands[0].cid if slot == "city" else cands[-1].cid

    result = bind(SCHEMA, scan('"Paris" for 3 days, 5 nights'),
                  fixed={"unit": "celsius"}, ranker=ranker)
    assert result.status == "done"
    assert result.arguments["days"] == 5
    assert ("days", ("c1", "c2")) in calls


def test_ranker_answer_outside_the_candidates_fails() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3 days, 5 nights'), fixed={"unit": "celsius"},
                  ranker=lambda slot, cands: cands[0].cid if slot == "city" else "c99")
    binding = _by_name(result)["days"]
    assert binding.status == "failed"
    assert binding.reason == "ranker_out_of_set"
    assert result.status == "failed"
    assert result.arguments == {}


def test_ranker_is_called_only_for_slots_with_a_real_choice() -> None:
    asked: list[str] = []

    def ranker(slot, cands):
        asked.append(slot)
        return STD(slot, cands)

    result = bind(SCHEMA, scan('"Paris" for 3 days'), fixed={"unit": "celsius"},
                  ranker=ranker)
    assert result.status == "done"
    assert asked == ["city", "limit"]


def test_enum_members_are_candidates_only_when_nothing_else_is_given() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3 days'))
    binding = _by_name(result)["unit"]
    assert binding.status == "ambiguous"
    assert {c.value for c in binding.candidates} == {"celsius", "fahrenheit"}


def test_quoted_enum_member_is_a_mention_candidate_and_wins_over_enum() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3 days, "fahrenheit"'),
                  ranker=STD)
    binding = _by_name(result)["unit"]
    assert binding.source == "mention"
    assert binding.value == "fahrenheit"
    assert binding.status == "done"


def test_ledger_entry_is_a_candidate_for_the_same_key() -> None:
    entries = [_entry("led_1", "city", "Berlin")]
    cands = candidates_for("city", SCHEMA["properties"]["city"], scan('"Paris"'), entries)
    assert [(c.source, c.value) for c in cands] == [("mention", "Paris"), ("ledger", "Berlin")]


def test_stale_ledger_entries_are_not_candidates() -> None:
    cands = candidates_for("city", SCHEMA["properties"]["city"], [],
                           [_entry("led_1", "city", "Berlin", stale=True)])
    assert cands == ()


def test_ledger_value_of_the_wrong_type_is_not_a_candidate() -> None:
    cands = candidates_for("days", SCHEMA["properties"]["days"], [],
                           [_entry("led_1", "days", "three")])
    assert cands == ()


def test_ledger_and_mention_disagreeing_needs_a_ranker_to_choose() -> None:
    entries = [_entry("led_1", "city", "Berlin")]
    mentions = scan('"Paris" for 3 days')
    unresolved = bind(SCHEMA, mentions, entries, fixed={"unit": "celsius"})
    assert _by_name(unresolved)["city"].status == "ambiguous"

    picked = bind(SCHEMA, mentions, entries, fixed={"unit": "celsius"},
                  ranker=_choose({"city": "ledger", "limit": "absent"}))
    assert picked.status == "done"
    assert picked.arguments["city"] == "Berlin"
    assert _by_name(picked)["city"].ref == "ledger:led_1"


def test_default_is_used_when_no_mention_or_ledger_value_exists() -> None:
    schema = {"type": "object", "properties": {"when": {"type": "string", "default": "today"}}}
    result = bind(schema, [])
    assert result.status == "done"
    assert result.arguments == {"when": "today"}


def test_a_mention_beats_the_default_and_leaves_omission_as_a_choice() -> None:
    schema = {"type": "object", "properties": {"when": {"type": "string", "default": "today"}}}
    result = bind(schema, scan('"tomorrow"'))
    binding = _by_name(result)["when"]
    assert binding.status == "ambiguous"
    assert {c.source for c in binding.candidates} == {"mention", "absent"}
    chosen = bind(schema, scan('"tomorrow"'), ranker=_choose({"when": "mention"}))
    assert chosen.arguments == {"when": "tomorrow"}


def test_one_mention_bound_to_two_slots_is_ambiguous_for_both() -> None:
    schema = {"type": "object",
              "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
              "required": ["a", "b"]}
    result = bind(schema, scan('"Paris"'))
    assert result.status == "ambiguous"
    for binding in result.bindings:
        assert binding.status == "ambiguous"
        assert binding.reason == "shared_mention"
    assert result.arguments == {}


def test_fixed_values_pass_through_unbound() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3 days'), fixed={"unit": "fahrenheit"},
                  ranker=STD)
    assert result.arguments["unit"] == "fahrenheit"
    assert "unit" not in _by_name(result)


def test_fixed_name_that_is_not_a_parameter_is_rejected() -> None:
    with pytest.raises(BinderError) as info:
        bind(SCHEMA, [], fixed={"bogus": 1})
    assert info.value.reason == "unknown_argument"


def test_untyped_property_fails_before_binding() -> None:
    schema = {"type": "object", "properties": {"x": {"description": "no type"}}}
    result = bind(schema, [])
    assert result.status == "failed"
    assert result.reason == "untyped_slot:x"


def test_unsupported_schema_raises_schema_error() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "string", "pattern": "a"}}}
    with pytest.raises(SchemaError):
        bind(schema, [])


def test_non_object_schema_is_rejected() -> None:
    with pytest.raises(BinderError) as info:
        bind({"type": "string"}, [])
    assert info.value.reason == "invalid_schema"


def test_done_arguments_pass_full_schema_verification() -> None:
    result = bind(SCHEMA, scan('"Paris" for 3 days'), fixed={"unit": "celsius"}, ranker=STD)
    assert result.status == "done"
    validate(result.arguments, SCHEMA)
