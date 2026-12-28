"""Tests for organ.internal.pending: tool calls waiting on arguments."""

from __future__ import annotations

import pytest

from organ.graph.errors import GraphError, SchemaError
from organ.internal.pending import PendingCalls, PendingError

SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string", "description": "Ticket identifier"},
        "priority": {"type": "integer", "description": "1 is highest"},
        "notify": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "state": {"type": "string", "enum": ["open", "closed"]},
    },
    "required": ["ticket_id", "priority"],
}


def _open(pc: PendingCalls, known=None, turn: int = 0, schema=None) -> str:
    return pc.open("close_ticket", schema if schema is not None else SCHEMA,
                   known if known is not None else {}, turn)


def test_error_is_graph_error_with_reason() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError) as info:
        _open(pc, known={"ticket_id": "T-1", "priority": 1})
    assert isinstance(info.value, GraphError)
    assert info.value.reason == "nothing_missing"


def test_open_returns_sequential_ids() -> None:
    pc = PendingCalls()
    assert _open(pc) == "pend_1"
    assert _open(pc) == "pend_2"


def test_open_reports_all_required_missing_in_schema_order() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    assert pc.missing(pid) == (("ticket_id", "string"), ("priority", "integer"))


def test_open_with_partial_known_args() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"priority": 2})
    assert pc.missing(pid) == (("ticket_id", "string"),)
    assert pc.ready(pid) is None


def test_open_raises_when_nothing_is_missing() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError) as info:
        _open(pc, known={"ticket_id": "T-1", "priority": 1, "notify": True})
    assert info.value.reason == "nothing_missing"


def test_open_with_only_optional_args_still_has_missing_required() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"notify": False})
    assert len(pc.missing(pid)) == 2


def test_open_with_no_required_fields_raises_nothing_missing() -> None:
    pc = PendingCalls()
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    with pytest.raises(PendingError) as info:
        pc.open("noop", schema, {}, 0)
    assert info.value.reason == "nothing_missing"


def test_open_rejects_unknown_known_argument() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError) as info:
        _open(pc, known={"ticket_id": "T-1", "bogus": 1})
    assert info.value.reason == "unknown_argument"


def test_open_validates_known_args_against_schema() -> None:
    pc = PendingCalls()
    with pytest.raises(SchemaError) as info:
        _open(pc, known={"priority": "high"})
    assert info.value.reason == "wrong_type"


@pytest.mark.parametrize("schema", [
    {"properties": {"x": {"type": "string"}}, "required": ["x"]},  # no top-level type
    {"type": "array", "items": {"type": "string"}},
    {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["y"]},
    {"type": "object", "properties": {"x": {}}, "required": ["x"]},  # required, untyped
    {"type": "object", "properties": {"x": {"type": "string"}}, "oneOf": []},
])
def test_open_rejects_bad_parameter_schemas(schema) -> None:
    pc = PendingCalls()
    with pytest.raises(GraphError):
        pc.open("op", schema, {}, 0)


def test_open_rejects_bad_operation_and_turn() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError):
        pc.open("", SCHEMA, {}, 0)
    with pytest.raises(PendingError) as info:
        pc.open("op", SCHEMA, {}, True)
    assert info.value.reason == "wrong_type"
    with pytest.raises(PendingError) as info:
        pc.open("op", SCHEMA, {}, -1)
    assert info.value.reason == "turn_backwards"


def test_open_rejects_non_dict_known_args() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError) as info:
        pc.open("op", SCHEMA, ["ticket_id"], 0)
    assert info.value.reason == "wrong_type"


def test_open_rejects_non_json_known_arg() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError) as info:
        _open(pc, known={"ticket_id": {1, 2}})
    assert info.value.reason == "not_json"


def test_open_does_not_keep_caller_schema_alive() -> None:
    pc = PendingCalls()
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    pid = pc.open("op", schema, {}, 0)
    schema["required"].append("b")
    schema["properties"]["b"] = {"type": "string"}
    assert pc.missing(pid) == (("a", "string"),)


def test_supply_fills_one_argument() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    pc.supply(pid, "ticket_id", "T-7", 1)
    assert pc.missing(pid) == (("priority", "integer"),)
    assert pc.ready(pid) is None


def test_ready_returns_full_arguments_only_when_complete() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-7"})
    assert pc.ready(pid) is None
    pc.supply(pid, "priority", 3, 0)
    assert pc.ready(pid) == {"ticket_id": "T-7", "priority": 3}


def test_ready_includes_optional_args_that_were_supplied() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-7"})
    pc.supply(pid, "notify", True, 0)
    pc.supply(pid, "priority", 1, 0)
    assert pc.ready(pid) == {"ticket_id": "T-7", "notify": True, "priority": 1}


def test_ready_returns_copies() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-7", "tags": ["a"]})
    pc.supply(pid, "priority", 1, 0)
    got = pc.ready(pid)
    got["tags"].append("tampered")
    got["ticket_id"] = "other"
    assert pc.ready(pid) == {"ticket_id": "T-7", "tags": ["a"], "priority": 1}


def test_supply_normalizes_tuples_to_lists() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-7"})
    pc.supply(pid, "tags", ("x", "y"), 0)
    pc.supply(pid, "priority", 1, 0)
    assert pc.ready(pid)["tags"] == ["x", "y"]


def test_supply_copies_caller_value() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-7"})
    tags = ["x"]
    pc.supply(pid, "tags", tags, 0)
    tags.append("y")
    pc.supply(pid, "priority", 1, 0)
    assert pc.ready(pid)["tags"] == ["x"]


def test_supply_schema_error_propagates_and_changes_nothing() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(SchemaError) as info:
        pc.supply(pid, "priority", "soon", 1)
    assert info.value.reason == "wrong_type"
    assert pc.missing(pid) == (("ticket_id", "string"), ("priority", "integer"))
    # The failed supply did not advance the turn clock.
    pc.supply(pid, "priority", 2, 0)


def test_supply_enum_violation_propagates() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(SchemaError) as info:
        pc.supply(pid, "state", "archived", 0)
    assert info.value.reason == "not_in_enum"


def test_supply_array_item_violation_propagates() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(SchemaError) as info:
        pc.supply(pid, "tags", ["ok", 5], 0)
    assert info.value.reason == "wrong_type"


def test_supply_boolean_is_not_integer() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(SchemaError):
        pc.supply(pid, "priority", True, 0)


def test_supply_unknown_name_raises() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(PendingError) as info:
        pc.supply(pid, "colour", "red", 0)
    assert info.value.reason == "unknown_argument"


@pytest.mark.parametrize("name", [None, 1, ["ticket_id"]])
def test_supply_non_string_name_raises(name) -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(PendingError) as info:
        pc.supply(pid, name, "x", 0)
    assert info.value.reason == "wrong_type"


def test_supply_already_filled_raises_and_keeps_original() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-1"})
    with pytest.raises(PendingError) as info:
        pc.supply(pid, "ticket_id", "T-2", 0)
    assert info.value.reason == "already_filled"
    pc.supply(pid, "priority", 1, 0)
    assert pc.ready(pid)["ticket_id"] == "T-1"


def test_supply_non_json_value_raises_pending_error() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    with pytest.raises(PendingError) as info:
        pc.supply(pid, "ticket_id", object(), 0)
    assert info.value.reason == "not_json"
    assert pc.missing(pid) == (("ticket_id", "string"), ("priority", "integer"))


def test_supply_backwards_turn_raises_and_changes_nothing() -> None:
    pc = PendingCalls()
    pid = _open(pc, turn=4)
    with pytest.raises(PendingError) as info:
        pc.supply(pid, "ticket_id", "T-1", 3)
    assert info.value.reason == "turn_backwards"
    assert len(pc.missing(pid)) == 2


def test_supply_same_turn_is_allowed() -> None:
    pc = PendingCalls()
    pid = _open(pc, turn=4)
    pc.supply(pid, "ticket_id", "T-1", 4)
    pc.supply(pid, "priority", 1, 4)
    assert pc.ready(pid) == {"ticket_id": "T-1", "priority": 1}


def test_turn_clock_is_shared_across_calls() -> None:
    pc = PendingCalls()
    first = _open(pc, turn=5)
    second = _open(pc, turn=5)
    with pytest.raises(PendingError) as info:
        _open(pc, turn=4)
    assert info.value.reason == "turn_backwards"
    pc.supply(first, "ticket_id", "T-1", 6)
    with pytest.raises(PendingError):
        pc.supply(second, "ticket_id", "T-2", 5)


def test_missing_and_ready_are_independent_per_call() -> None:
    pc = PendingCalls()
    a = _open(pc, known={"ticket_id": "T-1"})
    b = _open(pc)
    pc.supply(a, "priority", 1, 0)
    assert pc.ready(a) == {"ticket_id": "T-1", "priority": 1}
    assert pc.ready(b) is None
    assert len(pc.missing(b)) == 2


def test_question_is_structured_with_schema_descriptions() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"priority": 2})
    assert pc.question(pid) == {
        "operation": "close_ticket",
        "missing": [{"name": "ticket_id", "type": "string",
                     "description": "Ticket identifier"}],
    }


def test_question_updates_as_arguments_arrive() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    pc.supply(pid, "ticket_id", "T-1", 0)
    question = pc.question(pid)
    assert question["missing"] == [{"name": "priority", "type": "integer",
                                    "description": "1 is highest"}]
    pc.supply(pid, "priority", 1, 0)
    assert pc.question(pid) == {"operation": "close_ticket", "missing": []}


def test_question_defaults_missing_description_to_empty_string() -> None:
    pc = PendingCalls()
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"]}
    pid = pc.open("weather", schema, {}, 0)
    assert pc.question(pid) == {
        "operation": "weather",
        "missing": [{"name": "city", "type": "string", "description": ""}],
    }


def test_question_is_plain_data_only() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    question = pc.question(pid)
    assert set(question) == {"operation", "missing"}
    for item in question["missing"]:
        assert set(item) == {"name", "type", "description"}


def test_question_returns_copies() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    question = pc.question(pid)
    question["missing"].clear()
    assert len(pc.question(pid)["missing"]) == 2


def test_close_makes_pending_unusable() -> None:
    pc = PendingCalls()
    pid = _open(pc, known={"ticket_id": "T-1"})
    pc.supply(pid, "priority", 1, 0)
    pc.close(pid)
    for action in (
        lambda: pc.ready(pid),
        lambda: pc.missing(pid),
        lambda: pc.question(pid),
        lambda: pc.supply(pid, "notify", True, 0),
        lambda: pc.close(pid),
        lambda: pc.cancel(pid),
    ):
        with pytest.raises(PendingError) as info:
            action()
        assert info.value.reason == "closed"


def test_cancel_makes_pending_unusable() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    pc.cancel(pid)
    with pytest.raises(PendingError) as info:
        pc.ready(pid)
    assert info.value.reason == "closed"
    with pytest.raises(PendingError):
        pc.cancel(pid)


def test_closing_one_call_leaves_others_open() -> None:
    pc = PendingCalls()
    a = _open(pc)
    b = _open(pc)
    pc.cancel(a)
    assert len(pc.missing(b)) == 2


def test_unknown_pending_id_raises() -> None:
    pc = PendingCalls()
    with pytest.raises(PendingError) as info:
        pc.ready("pend_99")
    assert info.value.reason == "unknown_pending"
    with pytest.raises(PendingError):
        pc.supply("pend_99", "ticket_id", "T-1", 0)


def test_ids_from_another_instance_are_unknown() -> None:
    first = PendingCalls()
    second = PendingCalls()
    pid = _open(first)
    with pytest.raises(PendingError) as info:
        second.missing(pid)
    assert info.value.reason == "unknown_pending"


def test_stored_schema_is_independent_of_later_mutation() -> None:
    pc = PendingCalls()
    pid = _open(pc)
    before = pc.question(pid)
    SCHEMA["required"].append("notify")
    try:
        assert pc.question(pid) == before
    finally:
        SCHEMA["required"].pop()
