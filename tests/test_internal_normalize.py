"""Tests for organ.internal.normalize.normalize."""

from __future__ import annotations

import dataclasses

import pytest

from organ.internal.normalize import Normalized, normalize

STATUS_ENUM = {"type": "string", "enum": ["in_progress", "done", "blocked"]}
RED_ENUM = {"type": "string", "enum": ["red", "Red", "blue"]}
INT_ENUM = {"type": "integer", "enum": [1, 2, 3]}
INT_LIST = {"type": "array", "items": {"type": "integer"}}


def assert_done(raw: str, schema: dict, value: object) -> None:
    result = normalize(raw, schema)
    assert result.status == "done", result
    assert result.value == value
    assert result.source == raw
    assert result.reason == ""


def assert_failed(raw: str, schema: dict, reason: str) -> None:
    result = normalize(raw, schema)
    assert result.status == "failed", result
    assert result.reason == reason
    assert result.value is None
    assert result.source == raw


# ---- the result type ----

def test_normalized_is_frozen_and_validates_status() -> None:
    result = normalize("x", {"type": "string"})
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.status = "failed"  # type: ignore[misc]
    with pytest.raises(ValueError):
        Normalized("maybe")


def test_non_string_raw_fails_with_typed_reason() -> None:
    result = normalize(None, {"type": "integer"})  # type: ignore[arg-type]
    assert result.status == "failed"
    assert result.reason == "not_text"
    assert result.source == ""


def test_schema_must_be_object() -> None:
    assert_failed("1", None, "invalid_schema")  # type: ignore[arg-type]


def test_unsupported_type_fails() -> None:
    assert_failed("x", {"type": "object"}, "unsupported_type")
    assert_failed("x", {"type": "date"}, "unsupported_type")


def test_enum_must_be_list() -> None:
    assert_failed("x", {"type": "string", "enum": "abc"}, "invalid_schema")


def test_unknown_keys_are_ignored() -> None:
    assert_done("hello", {"type": "string", "format": "email", "minLength": 3}, "hello")


# ---- plain strings ----

@pytest.mark.parametrize("raw", ["hello", "  padded  ", "", "Mixed Case_and-dashes", "42"])
def test_plain_string_returned_unchanged(raw: str) -> None:
    assert_done(raw, {"type": "string"}, raw)


def test_missing_type_means_string() -> None:
    assert_done("  keep me ", {}, "  keep me ")


def test_string_without_type_or_description_unchanged_even_with_date_text() -> None:
    assert_done("03/04/2026", {"type": "string", "description": "Name of the city"},
                "03/04/2026")


# ---- integers ----

@pytest.mark.parametrize(("raw", "value"), [
    ("42", 42),
    (" 42 ", 42),
    ("-7", -7),
    ("+8", 8),
    ("1,234", 1234),
    ("1,234,567", 1234567),
    ("3.0", 3),
    ("0", 0),
])
def test_integer_parsing(raw: str, value: int) -> None:
    result = normalize(raw, {"type": "integer"})
    assert result.status == "done"
    assert result.value == value
    assert type(result.value) is int


def test_integer_rejects_fraction() -> None:
    assert_failed("2.5", {"type": "integer"}, "not_integral")


@pytest.mark.parametrize("raw", ["abc", "", "1,23", "1e5", "12%", "5."])
def test_integer_rejects_non_numbers(raw: str) -> None:
    assert_failed(raw, {"type": "integer"}, "not_a_number")


# ---- number words ----

@pytest.mark.parametrize(("raw", "value"), [
    ("zero", 0),
    ("seven", 7),
    ("twelve", 12),
    ("twenty-three", 23),
    ("twenty three", 23),
    ("Ninety-Nine", 99),
    ("one hundred", 100),
    ("one hundred and five", 105),
    ("three hundred twenty one", 321),
    ("two thousand five hundred", 2500),
    ("one thousand one", 1001),
    ("one million two thousand three", 1002003),
    ("negative seven", -7),
])
def test_number_words(raw: str, value: int) -> None:
    assert_done(raw, {"type": "integer"}, value)


@pytest.mark.parametrize("raw", [
    "hundred", "twenty twenty", "one two", "ten hundred", "thousand", "zero hundred",
    "one hundred hundred", "negative", "minus five",
])
def test_malformed_number_words_fail(raw: str) -> None:
    assert_failed(raw, {"type": "integer"}, "not_a_number")


# ---- numbers ----

@pytest.mark.parametrize(("raw", "value", "kind"), [
    ("2.5", 2.5, float),
    ("1,234.5", 1234.5, float),
    ("7", 7, int),
    ("-3", -3, int),
    ("1,000", 1000, int),
    ("3.0", 3.0, float),
    ("forty-two", 42, int),
])
def test_number_parsing(raw: str, value: float, kind: type) -> None:
    result = normalize(raw, {"type": "number"})
    assert result.status == "done"
    assert result.value == value
    assert type(result.value) is kind


def test_number_rejects_words_it_cannot_read() -> None:
    assert_failed("a few", {"type": "number"}, "not_a_number")


# ---- booleans ----

@pytest.mark.parametrize(("raw", "value"), [
    ("yes", True), ("true", True), ("on", True), ("YES", True), (" True ", True),
    ("no", False), ("false", False), ("off", False), ("No", False),
])
def test_boolean_words(raw: str, value: bool) -> None:
    assert_done(raw, {"type": "boolean"}, value)


@pytest.mark.parametrize("raw", ["maybe", "1", "0", "y", ""])
def test_boolean_rejects_other_words(raw: str) -> None:
    assert_failed(raw, {"type": "boolean"}, "not_boolean")


# ---- enums ----

@pytest.mark.parametrize("raw", ["in_progress", "in progress", "IN-PROGRESS", "in  Progress",
                                 " in_progress "])
def test_enum_match_ignores_case_space_underscore_hyphen(raw: str) -> None:
    assert_done(raw, STATUS_ENUM, "in_progress")


def test_enum_returns_the_enum_member_not_the_raw_text() -> None:
    assert_done("DONE", STATUS_ENUM, "done")


def test_enum_no_match_fails() -> None:
    assert_failed("nope", STATUS_ENUM, "not_in_enum")
    assert_failed("", STATUS_ENUM, "not_in_enum")


def test_enum_two_matches_is_ambiguous_with_candidates() -> None:
    result = normalize("red", RED_ENUM)
    assert result.status == "ambiguous"
    assert result.candidates == ("red", "Red")
    assert result.value is None
    assert result.reason == "ambiguous_enum"
    assert result.source == "red"


def test_enum_duplicate_members_are_not_ambiguous() -> None:
    assert_done("x", {"type": "string", "enum": ["x", "x"]}, "x")


def test_integer_enum_is_exact() -> None:
    assert_done("2", INT_ENUM, 2)
    assert_failed("4", INT_ENUM, "not_in_enum")
    assert_done("two", INT_ENUM, 2)
    assert_failed("five", INT_ENUM, "not_in_enum")
    assert_failed("x", INT_ENUM, "not_a_number")


def test_boolean_enum_does_not_match_integers() -> None:
    assert_failed("1", {"type": "boolean", "enum": [True]}, "not_boolean")
    assert_failed("true", {"type": "boolean", "enum": [1]}, "not_in_enum")


# ---- arrays ----

def test_array_of_integers_split_on_commas_and_and() -> None:
    assert_done("1, 2 and 3", INT_LIST, [1, 2, 3])


def test_array_oxford_comma_and_and_are_both_separators() -> None:
    assert_done("one, two, and three", INT_LIST, [1, 2, 3])


def test_array_word_and_inside_a_word_is_not_a_separator() -> None:
    assert_done("sand, land", {"type": "array"}, ["sand", "land"])


def test_array_and_is_case_insensitive() -> None:
    assert_done("4 AND 5", INT_LIST, [4, 5])


def test_array_empty_input_is_empty_list() -> None:
    assert_done("", INT_LIST, [])


def test_array_items_default_to_strings() -> None:
    assert_done("alpha, beta", {"type": "array"}, ["alpha", "beta"])


def test_array_drops_empty_items() -> None:
    assert_done("1,,2 ,", INT_LIST, [1, 2])


def test_array_comma_inside_quotes_is_not_split() -> None:
    assert_done('"a, b", c', {"type": "array"}, ['"a, b"', "c"])


def test_array_and_inside_quotes_is_not_split() -> None:
    assert_done('"salt and pepper", rice', {"type": "array"}, ['"salt and pepper"', "rice"])


def test_array_apostrophe_is_not_a_quote() -> None:
    assert_done("don't, stop", {"type": "array"}, ["don't", "stop"])


def test_array_unbalanced_quote_fails() -> None:
    assert_failed("'tis, 2", INT_LIST, "unbalanced_quote")


def test_array_failed_item_fails_whole_array() -> None:
    assert_failed("1, x", INT_LIST, "not_a_number")


def test_array_item_not_integral_fails() -> None:
    assert_failed("1, 2.5", INT_LIST, "not_integral")


def test_array_items_use_items_enum() -> None:
    schema = {"type": "array", "items": STATUS_ENUM}
    assert_done("in progress, DONE", schema, ["in_progress", "done"])
    assert_failed("done, later", schema, "not_in_enum")


def test_array_ambiguous_item_gives_candidate_lists() -> None:
    schema = {"type": "array", "items": RED_ENUM}
    result = normalize("red, blue", schema)
    assert result.status == "ambiguous"
    assert result.reason == "ambiguous_item"
    assert result.candidates == (["red", "blue"], ["Red", "blue"])
    assert result.value is None


def test_array_enum_on_whole_list() -> None:
    schema = {"type": "array", "items": {"type": "string"}, "enum": [["a", "b"]]}
    assert_done("a and b", schema, ["a", "b"])
    assert_failed("a, c", schema, "not_in_enum")


def test_array_items_schema_must_be_object() -> None:
    assert_failed("1", {"type": "array", "items": "integer"}, "invalid_schema")


def test_nested_arrays_split_only_at_outer_level_items() -> None:
    schema = {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}
    # The outer split gives "1" and "2"; each is then a one-item inner array.
    assert_done("1 and 2", schema, [[1], [2]])


# ---- dates ----

DATE_SCHEMA = {"type": "string", "description": "Start date of the trip"}


def test_ambiguous_numeric_date_gives_both_iso_candidates() -> None:
    result = normalize("03/04/2026", DATE_SCHEMA)
    assert result.status == "ambiguous"
    assert result.candidates == ("2026-03-04", "2026-04-03")
    assert result.reason == "ambiguous_date"
    assert result.value is None


def test_numeric_date_with_only_one_valid_order_is_done() -> None:
    assert_done("25/04/2026", DATE_SCHEMA, "2026-04-25")
    assert_done("04/25/2026", DATE_SCHEMA, "2026-04-25")


def test_numeric_date_same_either_way_is_done() -> None:
    assert_done("03/03/2026", DATE_SCHEMA, "2026-03-03")


def test_numeric_date_invalid_both_ways_fails() -> None:
    assert_failed("31/02/2026", DATE_SCHEMA, "invalid_date")


def test_numeric_date_needs_date_in_description() -> None:
    schema = {"type": "string", "description": "Name of the city"}
    assert_done("03/04/2026", schema, "03/04/2026")


def test_date_hint_is_a_word_match() -> None:
    schema = {"type": "string", "description": "Update the mandate"}
    assert_done("03/04/2026", schema, "03/04/2026")


def test_numeric_date_with_dashes_or_dots_is_also_ambiguous() -> None:
    assert normalize("03-04-2026", DATE_SCHEMA).candidates == ("2026-03-04", "2026-04-03")
    assert normalize("03.04.2026", DATE_SCHEMA).status == "ambiguous"


def test_iso_date_is_not_ambiguous() -> None:
    assert_done("2026-03-04", DATE_SCHEMA, "2026-03-04")


def test_date_rule_skipped_when_enum_present() -> None:
    schema = {"type": "string", "description": "a date", "enum": ["03/04/2026"]}
    assert_done("03/04/2026", schema, "03/04/2026")


# ---- invariants ----

@pytest.mark.parametrize(("raw", "schema"), [
    ("1, 2 and 3", INT_LIST),
    ("hello", {"type": "string"}),
    ("twenty-three", {"type": "integer"}),
    ("03/04/2026", DATE_SCHEMA),
    ("red", RED_ENUM),
    ("nope", STATUS_ENUM),
    ("maybe", {"type": "boolean"}),
])
def test_every_result_keeps_source_and_consistent_fields(raw: str, schema: dict) -> None:
    result = normalize(raw, schema)
    assert result.source == raw
    if result.status == "done":
        assert result.reason == "" and result.candidates == () and result.value is not None
    elif result.status == "ambiguous":
        assert result.value is None and len(result.candidates) >= 2 and result.reason
    else:
        assert result.status == "failed"
        assert result.value is None and result.reason
