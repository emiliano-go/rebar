"""The serving adapter: off by default, question cards only when declared, controller store."""
import json
import re

import pytest

from tool_system import api_graph_schedule as api


class FakeCtl:
    """Stands in for the engine: its record create, its job request and its confirm."""

    def __init__(self):
        self.archives = {"meetings": [], "jobs": []}
        self.calls = []
        self._pending = None

    def _load(self, tool):
        return list(self.archives.get(tool, []))

    def do_create(self, tool, fields):
        self.calls.append(("do_create", tool))
        row = dict(fields, id=f"{tool[0]}{len(self.archives[tool]) + 1}")
        self.archives[tool].append(row)
        return row

    def handle(self, text, **kw):
        if text == "confirm":
            if self._pending is None:
                return {"status": "abstain"}
            self.calls.append(("confirm", self._pending))
            self.archives["jobs"].append({"id": "j1", "sentence": self._pending})
            self._pending = None
            return {"status": "done", "id": "j1"}
        self.calls.append(("handle", text))
        self._pending = text
        return {"status": "pending_confirm", "note": "Reply confirm to activate."}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("REBAR_GRAPH_SCHEDULE", "1")
    monkeypatch.setenv("REBAR_TZ", "Europe/Madrid")
    api._USERS.clear()
    yield
    api._USERS.clear()


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("REBAR_GRAPH_SCHEDULE")
    assert api.handle("schedule a meeting tomorrow at 3pm", FakeCtl(), "u1", False) is None


def test_unrelated_text_is_not_owned():
    assert api.handle("what's the weather", FakeCtl(), "u2", False) is None


def test_booking_is_saved_through_the_controller_archives():
    ctl = FakeCtl()
    reply = api.handle("schedule a meeting with Ann tomorrow at 3pm", ctl, "u3", False)
    assert reply["content"].startswith("Booked: Meeting with Ann tomorrow at 3pm")
    assert reply["tool_calls"] is None and reply["status"] == "done"
    assert ctl.calls == [("do_create", "meetings")]


def test_question_becomes_a_native_card_when_the_request_declares_the_tool():
    reply = api.handle("schedule a meeting with Ann tomorrow", FakeCtl(), "u4", True)
    assert reply["content"] == ""
    (call,) = reply["tool_calls"]
    assert call["type"] == "function"
    assert call["function"]["name"] == "ask_user_question"
    arguments = json.loads(call["function"]["arguments"])
    assert arguments["questions"][0]["question"] == "What time is it?"


def test_question_is_plain_text_when_the_tool_is_not_declared():
    reply = api.handle("schedule a meeting with Ann tomorrow", FakeCtl(), "u5", False)
    assert reply["content"] == "What time is it?" and reply["tool_calls"] is None


def test_offers_question_reads_the_declared_tools():
    declared = {"tools": [{"type": "function", "function": {"name": "ask_user_question"}}]}
    assert api.offers_question(declared)
    assert not api.offers_question({"tools": [{"function": {"name": "other"}}]})
    assert not api.offers_question({})


def test_reminder_goes_through_the_engine_request_then_its_own_confirm():
    ctl = FakeCtl()
    api.handle("remind me to stretch at 3pm", ctl, "u6", False)
    assert ctl.calls == []  # nothing is asked of the engine before the user says yes
    reply = api.handle("yes", ctl, "u6", False)
    assert reply["content"].startswith("Reminder set: stretch")
    asked = [c for c in ctl.calls if c[0] == "handle"]
    assert re.fullmatch(r"remind me to stretch on \d{4}-\d{2}-\d{2} at 15:00", asked[0][1])
    assert ctl.calls[-1][0] == "confirm"
    assert ctl.archives["jobs"][0]["sentence"] == asked[0][1]
