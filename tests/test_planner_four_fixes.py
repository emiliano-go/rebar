"""The four planner fixes, with a deterministic fake ranker (no weights needed)."""
import json
import sys

import numpy as np

sys.path.insert(0, "tool_system")

import pytest
import api_graph_planner  # noqa: E402

from organ.graph import loop_planner as lp  # noqa: E402
from organ.graph.trace import NULL_TURN  # noqa: E402
from organ.internal.next_step import FINISH, Done, State  # noqa: E402



@pytest.fixture(autouse=True)
def _the_loop_alone(monkeypatch):
    monkeypatch.setenv("REBAR_CALL_HEAD", "0")   # these tests inject a fake model into the loop


def fn(name, props, required=()):
    return {"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


WEATHER = fn("get_weather", {"city": {"type": "string"},
             "units": {"type": "string", "enum": ["c", "f"]}}, ["city"])
TIMER = fn("set_timer", {"minutes": {"type": "integer"}, "label": {"type": "string"}}, ["minutes"])
CONVERT = fn("convert_units", {"value": {"type": "number"}, "from_unit": {"type": "string"},
             "to_unit": {"type": "string"}}, ["value", "from_unit", "to_unit"])
TOOLS = [WEATHER, TIMER, CONVERT]
FLAT = [t["function"] for t in TOOLS]  # the planner works on the flat form


class FakeModel:
    """Scores: a tool is up when its name appears in the text and it has not run yet;
    `value` picks the first candidate; `asks` is always yes."""

    def __init__(self, fit=True):  # fit=False: nothing fits, finish is the top
        self.fit = fit

    def __call__(self, text, cands, head):
        if head == "asks":
            return np.ones(len(cands), np.float32)
        if head == "value":
            return np.eye(len(cands), dtype=np.float32)[0]
        scores = []
        for c in cands:
            if c.startswith("finish"):
                scores.append(-4.0)
            else:
                wanted = c.split("(")[0].split()[-1]
                words = [w for w in wanted.split("_") if len(w) > 3]
                named = any(w in text.lower() for w in words)
                scores.append(5.0 if named and "already" not in c and self.fit else -6.0)
        return np.array(scores, np.float32)


def req_for(messages, tools=TOOLS):
    return {"tools": tools, "messages": messages}


def calls_of(out):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in (out or {}).get("tool_calls") or []]


# fix 1: argument values come from the binder, checked against the schema
def test_units_and_numbers_come_from_the_request_span():
    state = State(requests=["Convert 12.5 kilometers to miles"])
    state.focus = state.requests[-1]
    args, missing = lp.bind(FakeModel(), state, FLAT[2])
    assert missing == "" and args["value"] == 12.5


def test_optional_argument_is_not_filled_when_the_request_does_not_state_it():
    state = State(requests=["What is the weather in Lisbon"])
    state.focus = state.requests[-1]
    args, missing = lp.bind(FakeModel(), state, FLAT[0])
    assert missing == ""
    assert "units" not in args  # the request does not state units: never filled from the enum


def test_missing_required_argument_is_reported_not_guessed():
    state = State(requests=["Set a timer"])
    state.focus = state.requests[-1]
    args, missing = lp.bind(FakeModel(), state, FLAT[1])
    assert args == {} and missing == "minutes"


# fix 2: several calls per reply, and the multi-turn path still works
def test_request_asking_for_two_things_returns_two_calls(monkeypatch):
    monkeypatch.setenv("REBAR_GRAPH_PLANNER", "1")
    monkeypatch.setattr(api_graph_planner, "_MODEL", [FakeModel()])
    got = api_graph_planner.handle(req_for([{"role": "user", "content":
        "what is the weather in Oslo and set timer for 5 minutes"}]), NULL_TURN)
    names = [n for n, _ in calls_of(got)]
    assert sorted(names) == ["get_weather", "set_timer"]  # both asked for, in either order
    assert got["status"] == "call"


def test_calls_are_not_repeated_in_a_batch(monkeypatch):
    monkeypatch.setenv("REBAR_GRAPH_PLANNER", "1")
    monkeypatch.setattr(api_graph_planner, "_MODEL", [FakeModel()])
    got = api_graph_planner.handle(req_for([{"role": "user", "content":
        "weather in Oslo"}]), NULL_TURN)
    assert [n for n, _ in calls_of(got)] == ["get_weather"]


def test_multi_turn_resumes_after_all_results_come_back(monkeypatch):
    monkeypatch.setenv("REBAR_GRAPH_PLANNER", "1")
    monkeypatch.setattr(api_graph_planner, "_MODEL", [FakeModel()])
    messages = [
        {"role": "user", "content": "weather in Oslo and set timer for 5 minutes"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_weather",
             "arguments": json.dumps({"city": "Oslo"})}},
            {"id": "b", "type": "function", "function": {"name": "set_timer",
             "arguments": json.dumps({"minutes": 5})}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Oslo: 3 C, cloudy"},
        {"role": "tool", "tool_call_id": "b", "content": "timer set for 5 minutes"},
    ]
    got = api_graph_planner.handle(req_for(messages), NULL_TURN)
    assert got["status"] == "finish"
    assert got["content"] == "timer set for 5 minutes"


# fix 4: "does a tool fit" is decided apart from "am I finished"
def test_no_tool_fits_means_no_call():
    state = State(requests=["tell me a joke about cats"])
    state.focus = state.requests[-1]
    ranked = lp.choose_tool(FakeModel(fit=False), state, FLAT, made_in_part=0)
    assert ranked[0][1] == FINISH
    assert {n for _, n in ranked} == {FINISH}


def test_finish_does_not_outrank_a_fitting_tool_before_any_call():
    state = State(requests=["weather in Oslo"])
    state.focus = state.requests[-1]
    model = FakeModel(fit=True)
    ranked = lp.choose_tool(model, state, FLAT, made_in_part=0)
    assert ranked[0][1] == "get_weather"
    assert [n for _, n in ranked][-1] == FINISH


def test_finish_can_win_after_a_call_when_nothing_is_left():
    state = State(requests=["weather in Oslo"])
    state.focus = state.requests[-1]
    state.done.append(Done("get_weather", {"city": "Oslo"}, "3 C", False))
    ranked = lp.choose_tool(FakeModel(fit=True), state, FLAT[:1], made_in_part=1)
    assert ranked[0][1] == FINISH
