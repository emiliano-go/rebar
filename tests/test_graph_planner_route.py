import json
import sys

sys.path.insert(0, "tool_system")

import pytest
import api_graph_planner  # noqa: E402

from organ.graph.trace import NULL_TURN  # noqa: E402

TOOL = {"type": "function", "function": {"name": "area", "parameters": {
    "type": "object", "properties": {"base": {"type": "number"}}, "required": ["base"]}}}



@pytest.fixture(autouse=True)
def _the_loop_alone(monkeypatch):
    monkeypatch.setenv("REBAR_CALL_HEAD", "0")   # these tests inject a fake model into the loop


def test_the_call_carries_argument_values(monkeypatch):
    def run_turn(model, state, request, tools, execute, **kw):
        execute("area", {"base": 10})

    monkeypatch.setattr(api_graph_planner, "_model", lambda: None)
    monkeypatch.setattr("organ.graph.loop_planner.run_turn", run_turn)
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [
        {"role": "user", "content": "area with base 10"}]}, NULL_TURN)
    assert json.loads(got["tool_calls"][0]["function"]["arguments"]) == {"base": 10}


def test_a_request_that_lacked_something_is_read_again_with_the_next_message(monkeypatch):
    from organ.graph import call_head
    monkeypatch.setenv("REBAR_CALL_HEAD", "1")
    read = []

    def calls(request, tools, graph, origins, lacks):
        read.append(request)
        return [("area", {"base": 3})] if "\n" in request else []
    monkeypatch.setattr(call_head, "calls", calls)
    chat = [{"role": "user", "content": "work out the area"}, {"role": "assistant", "content": "?"}, {"role": "user", "content": "3"}]
    req = {"tools": [TOOL], "messages": chat}
    assert api_graph_planner.handle(req, NULL_TURN)["more"]
    assert api_graph_planner.handle(req, NULL_TURN, attempt=2)["tool_calls"]
    assert read == ["3", "work out the area\n3"]
    assert api_graph_planner.handle({**req, "messages": chat[-1:]}, NULL_TURN) is None      # nothing is open
