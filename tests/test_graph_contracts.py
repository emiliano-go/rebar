"""Round-trip and rejection tests for organ.graph.contracts."""

import pytest

from organ.graph.contracts import Observation, ObservationRef, PlanDelta, TaskNode
from organ.graph.errors import ContractError


def _node(**kw):
    base = {"id": "n1", "operation": "lookup", "arguments": {"q": "x"}}
    base.update(kw)
    return TaskNode(**base)


def test_observation_ref_round_trip():
    ref = ObservationRef("n1", ("a", "b"))
    assert ObservationRef.from_dict(ref.to_dict()) == ref


def test_task_node_round_trip_with_inputs():
    node = _node(id="n2", depends_on=("n1",), inputs={"x": ObservationRef("n1", ("v",))},
                 access="write", idempotency_key="k1", required=False)
    data = node.to_dict()
    assert data["depends_on"] == ["n1"]
    assert TaskNode.from_dict(data) == node


def test_plan_delta_round_trip():
    delta = PlanDelta(turn_id="t1", planner_step=2, add_nodes=(_node(),), terminal=True,
                      terminal_node_ids=("n1",), outcome="partial")
    assert PlanDelta.from_dict(delta.to_dict()) == delta


def test_clarify_plan_round_trip():
    delta = PlanDelta(turn_id="t1", planner_step=0, add_nodes=(), terminal=True,
                      outcome="clarify", clarification="which file?")
    assert PlanDelta.from_dict(delta.to_dict()) == delta


def test_observation_round_trip():
    obs = Observation(node_id="n1", call_id="c1", status="done", value={"a": [1, 2]},
                      evidence_ids=("ev_1",), producer="tool", latency_ms=5)
    assert Observation.from_dict(obs.to_dict()) == obs
    failed = Observation(node_id="n1", call_id="c2", status="failed", reason="timeout")
    assert Observation.from_dict(failed.to_dict()) == failed


def test_to_dict_is_a_copy():
    node = _node(arguments={"nested": {"k": 1}})
    node.to_dict()["arguments"]["nested"]["k"] = 9
    assert node.arguments == {"nested": {"k": 1}}


@pytest.mark.parametrize("build, reason", [
    (lambda: ObservationRef(""), "empty_value"),
    (lambda: ObservationRef("n1", ["a"]), "wrong_type"),
    (lambda: _node(id=" "), "empty_value"),
    (lambda: _node(operation=""), "empty_value"),
    (lambda: _node(arguments=[]), "wrong_type"),
    (lambda: _node(arguments={"f": object()}), "not_json"),
    (lambda: _node(access="delete"), "invalid_access"),
    (lambda: _node(required="yes"), "wrong_type"),
    (lambda: _node(idempotency_key=""), "empty_value"),
    (lambda: _node(depends_on=["n0"]), "wrong_type"),
    (lambda: _node(depends_on=("",)), "empty_value"),
    (lambda: _node(depends_on=("n1",)), "self_dependency"),
    (lambda: _node(inputs={"x": ObservationRef("n0")}), "undeclared_input"),
    (lambda: _node(inputs={"x": "n0"}), "wrong_type"),
])
def test_task_node_rejections(build, reason):
    with pytest.raises(ContractError) as info:
        build()
    assert info.value.reason == reason


@pytest.mark.parametrize("kwargs, reason", [
    ({"turn_id": ""}, "empty_value"),
    ({"planner_step": True}, "wrong_type"),
    ({"planner_step": -1}, "negative_value"),
    ({"add_nodes": [_node()]}, "wrong_type"),
    ({"add_nodes": (_node(), _node())}, "duplicate_node_id"),
    ({"terminal": 1}, "wrong_type"),
    ({"terminal_node_ids": ["n1"], "terminal": True}, "wrong_type"),
    ({"terminal_node_ids": ("n1",)}, "terminal_ids_without_terminal"),
    ({"outcome": "maybe"}, "invalid_outcome"),
    ({"clarification": 3}, "wrong_type"),
    ({"outcome": "clarify"}, "missing_clarification"),
    ({"outcome": "clarify", "clarification": "  "}, "missing_clarification"),
    ({"schema": "other-v9"}, "invalid_schema"),
])
def test_plan_delta_rejections(kwargs, reason):
    base = {"turn_id": "t1", "planner_step": 0, "add_nodes": ()}
    base.update(kwargs)
    with pytest.raises(ContractError) as info:
        PlanDelta(**base)
    assert info.value.reason == reason


@pytest.mark.parametrize("kwargs, reason", [
    ({"status": "weird"}, "invalid_status"),
    ({"node_id": ""}, "empty_value"),
    ({"status": "done", "reason": "oops"}, "reason_forbidden"),
    ({"status": "missing", "reason": ""}, "missing_reason"),
    ({"status": "blocked", "reason": "  "}, "missing_reason"),
    ({"value": {1, 2}}, "not_json"),
    ({"evidence_ids": ["ev_1"]}, "wrong_type"),
    ({"latency_ms": -3}, "negative_value"),
    ({"latency_ms": 1.5}, "wrong_type"),
])
def test_observation_rejections(kwargs, reason):
    base = {"node_id": "n1", "call_id": "c1", "status": "done"}
    base.update(kwargs)
    with pytest.raises(ContractError) as info:
        Observation(**base)
    assert info.value.reason == reason


def test_from_dict_rejects_unknown_key():
    with pytest.raises(ContractError) as info:
        TaskNode.from_dict({"id": "n1", "operation": "op", "arguments": {}, "extra": 1})
    assert info.value.reason == "unknown_key"


def test_from_dict_rejects_missing_key():
    with pytest.raises(ContractError) as info:
        PlanDelta.from_dict({"turn_id": "t1", "planner_step": 0})
    assert info.value.reason == "missing_key"


def test_from_dict_rejects_non_object():
    with pytest.raises(ContractError) as info:
        Observation.from_dict(["n1", "c1", "done"])
    assert info.value.reason == "wrong_type"


def test_from_dict_rejects_wrong_nested_type():
    data = {"turn_id": "t1", "planner_step": "0", "add_nodes": []}
    with pytest.raises(ContractError) as info:
        PlanDelta.from_dict(data)
    assert info.value.reason == "wrong_type"


def test_from_dict_rejects_bad_input_ref_key():
    data = {"id": "n2", "operation": "op", "arguments": {}, "depends_on": ["n1"],
            "inputs": {"x": {"node_id": "n1", "bogus": []}}}
    with pytest.raises(ContractError) as info:
        TaskNode.from_dict(data)
    assert info.value.reason == "unknown_key"
