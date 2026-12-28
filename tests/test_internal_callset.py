"""Tests for organ.internal.callset: fan-out of one call template over mention groups."""

from __future__ import annotations

import pytest

from organ.graph.errors import ContractError
from organ.internal.callset import MAX_FANOUT, CallTemplate, expand
from organ.internal.mentions import scan

WEATHER = CallTemplate(
    operation="get_weather",
    slots=("city", "unit"),
    required=("city",),
    fixed={"unit": "celsius"},
    access="read",
)


def _quoted(text: str) -> list:
    return [m for m in scan(text) if m.kind == "quoted"]


def _groups(text: str, slot: str = "city") -> list[dict]:
    return [{slot: m} for m in _quoted(text)]


def test_one_call_per_group_with_fixed_arguments() -> None:
    text = 'weather for "Paris", "London" and "Rome"'
    listed = _quoted(text)
    result = expand(WEATHER, _groups(text), listed)
    assert result.status == "done"
    assert [c.arguments for c in result.calls] == [
        {"unit": "celsius", "city": "Paris"},
        {"unit": "celsius", "city": "London"},
        {"unit": "celsius", "city": "Rome"},
    ]
    assert [c.index for c in result.calls] == [0, 1, 2]
    assert all(c.operation == "get_weather" for c in result.calls)


def test_listed_entity_missing_from_every_group_is_ambiguous() -> None:
    text = 'weather for "Paris", "London" and "Rome"'
    listed = _quoted(text)
    result = expand(WEATHER, _groups(text)[:2], listed)
    assert result.status == "ambiguous"
    assert "dropped_entity" in result.reasons
    assert result.dropped == ('"Rome"',)


def test_no_listed_entities_means_nothing_can_be_dropped() -> None:
    text = 'weather for "Paris"'
    result = expand(WEATHER, _groups(text), listed=())
    assert result.status == "done"
    assert result.dropped == ()


def test_required_slot_unfilled_is_ambiguous() -> None:
    text = '"celsius"'
    groups = [{"unit": _quoted(text)[0]}]
    result = expand(WEATHER, groups)
    assert result.status == "ambiguous"
    assert result.reasons == ("unfilled_slot",)
    assert result.unfilled == ((0, "city"),)


def test_mention_shared_by_two_calls_is_ambiguous() -> None:
    text = '"Paris"'
    mention = _quoted(text)[0]
    result = expand(WEATHER, [{"city": mention}, {"city": mention}])
    assert result.status == "ambiguous"
    assert "shared_entity" in result.reasons


def test_identical_calls_are_ambiguous() -> None:
    text = '"Paris" and "Paris"'
    result = expand(WEATHER, _groups(text))
    assert result.status == "ambiguous"
    assert "duplicate_call" in result.reasons


def test_fan_out_limit_is_enforced_and_sixteen_is_allowed() -> None:
    sixteen = [{"city": m} for m in scan(" ".join(str(i) for i in range(MAX_FANOUT)))]
    assert len(sixteen) == MAX_FANOUT
    assert expand(WEATHER, sixteen).status == "done"

    seventeen = sixteen + [{"city": scan("99999")[0]}]
    result = expand(WEATHER, seventeen)
    assert result.status == "failed"
    assert result.reasons == ("fanout_limit",)


def test_fan_out_of_a_write_operation_fails() -> None:
    write = CallTemplate(operation="send_email", slots=("city",), required=("city",),
                         access="write")
    result = expand(write, _groups('"a" and "b"'))
    assert result.status == "failed"
    assert result.reasons == ("fanout_write",)


def test_single_write_call_is_allowed() -> None:
    write = CallTemplate(operation="send_email", slots=("city",), required=("city",),
                         access="write")
    assert expand(write, _groups('"a"')).status == "done"


def test_no_groups_is_missing() -> None:
    result = expand(WEATHER, [])
    assert result.status == "missing"
    assert result.reasons == ("no_groups",)


def test_unknown_slot_in_a_group_fails() -> None:
    result = expand(WEATHER, [{"bogus": _quoted('"x"')[0]}])
    assert result.status == "failed"
    assert result.reasons == ("unknown_slot:bogus",)


def test_numeric_mention_uses_its_value() -> None:
    template = CallTemplate(operation="get_page", slots=("page",), required=("page",))
    result = expand(template, [{"page": scan("page 7")[-1]}])
    assert result.status == "done"
    assert result.calls[0].arguments == {"page": 7}


@pytest.mark.parametrize("kwargs", [
    {"operation": "", "slots": ("a",)},
    {"operation": "op", "slots": ("a",), "required": ("b",)},
    {"operation": "op", "slots": ("a",), "fixed": {"b": 1}},
    {"operation": "op", "slots": ("a",), "access": "delete"},
])
def test_invalid_template_raises_contract_error(kwargs) -> None:
    with pytest.raises(ContractError):
        CallTemplate(**kwargs)


def test_group_values_must_be_mentions() -> None:
    with pytest.raises(ContractError) as info:
        expand(WEATHER, [{"city": "Paris"}])
    assert info.value.reason == "wrong_type"
