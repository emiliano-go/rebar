"""Going on from earlier loops, with the head's reading given: what code does with it."""
import json
from types import SimpleNamespace

import pytest

from core_py import attest
from organ.graph import act, carry_on, chat_graph
from organ.graph.turn_graph import TurnGraph
from organ.graph.understand import Request, Tool

LOANS = Tool("loans", "", {"title": "text", "amount": "money", "place": "text"}, ("create",))


@pytest.fixture(autouse=True)
def book():
    held = attest.start()
    yield
    attest.stop(held)


def past(*changes):
    turns = []
    for store, key, before, after, applied in changes:
        graph = TurnGraph()
        graph.stage(graph.request("said"), store, key, before, after, "input")
        if applied:
            graph.mark("n1", "fulfilled", "")
            graph.written()
        turns.append({"asked": "said", "commits": json.loads(json.dumps(graph.commits))})
    return chat_graph.steps(chat_graph.join(turns))


def ctl(*rows):
    return SimpleNamespace(_read=lambda store: list(rows))


SAW, SAW2 = {"id": "l1", "title": "saw", "amount": 12}, {"id": "l2", "title": "saw", "amount": 30}


def test_undo_is_for_that_entry_not_one_of_the_same_name():
    steps = past(("loans", "l1", None, SAW, True), ("loans", "l2", None, SAW2, True))
    reply = carry_on.undo(ctl(SAW, SAW2), steps[0], LOANS, "x")
    assert reply.status == "confirm" and reply.pending.record == SAW and reply.pending.action == "delete"
    assert carry_on.undo(ctl(SAW2), steps[0], LOANS, "x").pending is None       # gone already


def test_undoing_an_edit_puts_back_what_was_there():
    after = {**SAW, "amount": 15}
    step, = past(("loans", "l1", SAW, after, True))
    assert carry_on.undo(ctl(after), step, LOANS, "x").pending.fields == {"amount": 12}


def test_a_change_keeps_only_what_differs():
    step, = past(("loans", "l1", None, SAW, True))
    made = carry_on.change(ctl(SAW), step, LOANS, "x", Request("loans", "edit", {"title": "that", "amount": "15"}))
    assert made.pending.fields == {"amount": 15} and made.pending.record == SAW
    assert carry_on.change(ctl(SAW), step, LOANS, "x", Request("loans", "edit", {"amount": "12"})) is None


def test_what_was_not_written_did_not_happen_and_a_removed_entry_is_not_there():
    assert past(("loans", "l1", None, SAW, False)) == []
    steps = past(("loans", "l1", None, SAW, True), ("loans", "l1", SAW, None, True))
    assert [s.did for s in steps] == ["delete"]


def test_figures_are_over_those_entries_only():
    steps = past(("tools", "t1", None, {"id": "t1", "title": "x", "amount": 99}, True),
                 ("loans", "l1", None, SAW, True), ("loans", "l2", None, SAW2, True))
    assert carry_on.entries(steps) == ("loans", [SAW, SAW2])
    said = {f: carry_on.work(steps, LOANS, "x", f).text for f in carry_on.FIGURES}
    assert "42" in said["sum"] and "21" in said["average"] and "18" in said["difference"] and "99" not in str(said)
    assert "30" in said["highest"] and "12" in said["lowest"] and "2" in said["count"]
    assert carry_on.work(steps[:2], LOANS, "x", "sum") is None         # one entry is no sum
    assert carry_on.work(steps, LOANS, "x", "yearly") is None


def test_the_head_reads_data_not_bookkeeping():
    step, = past(("loans", "l1", None, {**SAW, "owner": "me", "acl": []}, True))
    assert step.line == "create: title saw, amount 12"
