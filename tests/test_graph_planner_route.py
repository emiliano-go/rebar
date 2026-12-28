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

    monkeypatch.setenv("REBAR_GRAPH_PLANNER", "1")
    monkeypatch.setattr(api_graph_planner, "_model", lambda: None)
    monkeypatch.setattr("organ.graph.loop_planner.run_turn", run_turn)
    got = api_graph_planner.handle({"tools": [TOOL], "messages": [
        {"role": "user", "content": "area with base 10"}]}, NULL_TURN)
    assert json.loads(got["tool_calls"][0]["function"]["arguments"]) == {"base": 10}
