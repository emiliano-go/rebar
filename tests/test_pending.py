import sys

sys.path.insert(0, "tool_system")

import pytest  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import api_graph_business  # noqa: E402
import api_graph_memory  # noqa: E402
import api_input_act  # noqa: E402
import conversation_state  # noqa: E402
import api_pending  # noqa: E402
from core_py.shared import DROP_PENDING  # noqa: E402


class Ctl:
    def __init__(self):
        self.said = []

    def turn(self, text, **kw):
        self.said.append((text, kw.get("session_id")))


ORGANS = [(api_graph_business._WAITING, "slot"), (api_graph_memory._WAITING, "slot"), (api_input_act._PENDING, "pair")]


def key(kind, chat):
    return ("u", chat) if kind == "pair" else conversation_state.slot("u", chat)


@pytest.mark.parametrize("table,kind", ORGANS)
def test_a_message_drops_what_its_own_chat_waits_for_and_no_other(monkeypatch, table, kind):
    for chat in ("one", "two"):
        monkeypatch.setitem(table, key(kind, chat), "plan")
    for text in ("yes", "no", "help"):
        api_pending.new_turn("u", "one", text)
    assert key(kind, "one") in table
    api_pending.new_turn("u", "one", "what is 2% of 50?")
    assert key(kind, "one") not in table and key(kind, "two") in table


@pytest.mark.parametrize("table,kind", ORGANS)
def test_only_the_chat_that_was_asked_is_waiting(monkeypatch, table, kind):
    monkeypatch.setitem(table, key(kind, "one"), "plan")
    ctl = SimpleNamespace(pending=None)
    assert api_pending.waits(ctl, "u", "one") and not api_pending.waits(ctl, "u", "two") and not api_pending.waits(ctl, "v", "one")


def test_the_record_engine_is_told_in_the_session_that_asked():
    ctl = Ctl()
    api_pending.answered_elsewhere(ctl, "yes", "ann", "s1")
    api_pending.answered_elsewhere(ctl, "what is 2% of 50?", "ann", "s1")
    assert ctl.said == [(DROP_PENDING, "s1")]
