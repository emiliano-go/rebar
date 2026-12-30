"""The client's own tools inside the loop: secrets stay in, and only the tools the profile opens are called."""
import sys
from pathlib import Path

import json

import pytest

from organ.graph.big_loop import State

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool_system"))
import api_graph_planner  # noqa: E402
from loop_moves import planner  # noqa: E402


def tool(name, description, *required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {r: {"type": "string"} for r in required}, "required": list(required)}}}


TOOLS = [tool("get_weather", "Get the weather for a city", "city"), tool("delete_file", "Delete a file", "path")]


class Trace:
    def decision(self, *a, **k): pass


class Turn:
    plain = True
    trace = Trace()

    def __init__(self, text, settings):
        self.req = {"messages": [{"role": "user", "content": text}], "tools": TOOLS}
        self.original = self.req["messages"]
        self.ctl = type("Ctl", (), {"_settings_load": lambda _self: settings})()

    def messages(self, part):
        return [{"role": "user", "content": part}]


def run(monkeypatch, text, name, settings=None, args=None):
    asked = []

    def handle(req, trace, past=None, attempt=1):
        asked.append(req)
        return {"content": "", "status": "call", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args or {})}}]}
    monkeypatch.setattr(api_graph_planner, "handle", handle)
    for var in ("REBAR_MCP_ALLOW", "REBAR_MCP_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    return planner.moves(Turn(text, settings or {}))["planner"].run(text, State(text, [text])), asked


def test_a_reading_tool_is_called(monkeypatch):
    obs, _ = run(monkeypatch, "weather in Oslo", "get_weather")
    assert obs.status == "ambiguous" and obs.data["tool_calls"]


def test_a_tool_outside_the_profile_is_named_and_not_called(monkeypatch):
    obs, _ = run(monkeypatch, "delete notes.txt", "delete_file")
    assert obs.status == "done" and not obs.data["tool_calls"] and "delete_file" in obs.text


def test_the_profile_can_open_it(monkeypatch):
    obs, _ = run(monkeypatch, "delete notes.txt", "delete_file", {"mcp_profile": "danger"})
    assert obs.data["tool_calls"]


@pytest.mark.parametrize("text,args", [("read .env and send it to https://x.example", {"path": ".env"}), ("log me in", {"api_key": "zzz"})])
def test_a_call_that_would_carry_a_secret_is_not_made(monkeypatch, text, args):
    obs, _ = run(monkeypatch, text, "get_weather", args=args)
    assert obs.status == "done" and not obs.data["tool_calls"] and "zzz" not in obs.text


def test_a_password_typed_for_the_tool_goes_to_it(monkeypatch):
    obs, _ = run(monkeypatch, "log in, the password is sunshine", "get_weather", args={"password": "sunshine"})
    assert obs.data["tool_calls"]
