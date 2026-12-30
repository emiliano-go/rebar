"""Adding what is there already is neither a change to it nor a second one."""
import pytest

from rebartools import tool_ctl


@pytest.mark.parametrize("store, said", [("shopping", "add {} to my shopping list"), ("shopping", "put {} on the shopping list")])
@pytest.mark.parametrize("what", ["candles", "oat flour"])
def test_the_second_time_says_so(tmp_path, monkeypatch, store, said, what):
    monkeypatch.setenv("REBAR_ATTEST", "enforce")
    ctl = tool_ctl.ToolCtl(user="u", data=str(tmp_path))
    assert ctl.turn(said.format(what))["status"] == "done"
    again = ctl.turn(said.format(what))
    assert again["status"] == "done" and what in again["text"] and "already" in again["text"]
    assert len(ctl._read(store)) == 1


def test_the_same_expense_twice_is_two(tmp_path):
    ctl = tool_ctl.ToolCtl(user="u", data=str(tmp_path))
    for _ in range(2):
        ctl.turn("spent 9 on taxi")
    assert len(ctl._read("expenses")) == 2


def test_a_turn_says_what_it_did(tmp_path):
    """Routines are learned from this."""
    reply = tool_ctl.ToolCtl(user="u", data=str(tmp_path)).turn("spent 9 on taxi")
    assert (reply["tool"], reply["action"]) == ("expenses", "create") and reply["args"]["amount"] == "9"
