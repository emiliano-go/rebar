"""The one way a request with tools goes: graph in, steps out."""
import json
import sys

sys.path.insert(0, "tool_system")

import pytest
import api_graph_planner  # noqa: E402

from organ.graph import state_text, step_head
from organ.graph.trace import NULL_TURN  # noqa: E402

TOOL = {"type": "function", "function": {"name": "area", "parameters": {
    "type": "object", "properties": {"base": {"type": "number"}}, "required": ["base"]}}}
CALL = [{"role": "assistant", "content": "ZZ-1", "tool_calls": [{"id": "1", "function": {"name": "area", "arguments": '{"base": 3}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": '{"area": 9}'}]


@pytest.fixture
def plan(monkeypatch):
    seen = []

    def install(outcome):
        def fake(graph, tools, seen_=None, **_k):
            seen.append(state_text.write(graph).text)
            return outcome
        monkeypatch.setattr(step_head, "plan", fake)
        return seen
    return install


def _user(text):
    return {"role": "user", "content": text}


def test_the_call_carries_its_values(plan):
    plan(step_head.Outcome([step_head.Step("area", {"base": 10}, {})], "wait"))
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [_user("area with base 10")]}, NULL_TURN)
    assert json.loads(got["tool_calls"][0]["function"]["arguments"]) == {"base": 10} and got["status"] == "call"


def test_what_a_tool_brought_is_read_from_the_graph_and_no_reply_is(plan):
    seen = plan(step_head.Outcome([], step_head.FINISH))
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [_user("area of 3"), *CALL]}, NULL_TURN)
    assert got["status"] == "finish" and got["content"] == '{"area": 9}'
    assert seen == ["area of 3 | now area with base 3; gave area 9"]


def test_a_new_message_stands_on_the_turns_before(plan):
    seen = plan(step_head.Outcome([], step_head.FINISH))
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [_user("area of 3"), *CALL, _user("double it")]}, NULL_TURN)
    assert got is None and seen == ["double it | before asked: area of 3 | before area with base 3; gave area 9"]


def test_what_only_the_person_knows_is_asked(plan):
    plan(step_head.Outcome([], step_head.ASK, ("area", ("base",))))
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [_user("the area please")]}, NULL_TURN)
    assert got["status"] == "ask" and "base" in got["content"] and not got["tool_calls"]


def test_two_things_asked_go_out_together_and_both_results_are_read(plan):
    seen = plan(step_head.Outcome([step_head.Step("area", {"base": b}, {}) for b in (3, 4)], "wait"))
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [_user("area of 3 and of 4")]}, NULL_TURN)
    assert [json.loads(c["function"]["arguments"])["base"] for c in got["tool_calls"]] == [3, 4]
    assert len({c["id"] for c in got["tool_calls"]}) == 2
    back = [{"role": "assistant", "content": "", "tool_calls": got["tool_calls"]},
            *({"role": "tool", "tool_call_id": c["id"], "content": '{"area": %d}' % n} for c, n in zip(got["tool_calls"], (9, 16)))]
    api_graph_planner.handle({"tools": [TOOL], "messages": [_user("area of 3 and of 4"), *back]}, NULL_TURN)
    assert "base 3; gave area 9" in seen[1] and "base 4; gave area 16" in seen[1]
