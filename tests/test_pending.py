import sys

sys.path.insert(0, "tool_system")

import api_graph_business  # noqa: E402
import api_pending  # noqa: E402
from core_py.shared import DROP_PENDING  # noqa: E402


class Ctl:
    def __init__(self):
        self.said = []

    def turn(self, text, **kw):
        self.said.append((text, kw.get("session_id")))


def test_any_other_turn_drops_what_was_waiting_and_an_answer_keeps_it():
    api_graph_business._WAITING["u"] = "plan"
    for text in ("yes", "no", "help"):
        api_pending.new_turn("u", text)
    assert "u" in api_graph_business._WAITING
    api_pending.new_turn("u", "what is 2% of 50?")
    assert "u" not in api_graph_business._WAITING


def test_the_record_engine_is_told_in_the_session_that_asked():
    ctl = Ctl()
    api_pending.answered_elsewhere(ctl, "yes", "ann", "s1")
    api_pending.answered_elsewhere(ctl, "what is 2% of 50?", "ann", "s1")
    assert ctl.said == [(DROP_PENDING, "s1")]
