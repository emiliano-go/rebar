"""A result that ignores what was stated does not end the turn."""
from datetime import datetime

from organ.graph import big_loop as B, reading

NOW = datetime(2030, 3, 4, 9, 0).astimezone()


def lacks(text, said, changes=()):
    return reading.unused(reading.read(text, NOW), said, list(changes))


def test_every_stated_figure_must_be_kept():
    assert lacks("i paid gas 61 and water 17", "I recorded 17 for water.") == ["61"]
    assert lacks("i paid gas 61 and water 17", "Saved gas 61.00 and water 17.00.") == []


def test_figures_that_say_when_are_the_days_business():
    assert lacks("call the vet in 2 hours", "I will remind you at 11:00.", [("+", "jobs", {"at": "2030-03-04T11:00"})]) == []


def test_a_stated_day_must_be_the_one_used():
    assert lacks("what did i spend today", "1 entry: Mar 1, 2030") == ["2030-03-04"]
    assert lacks("what did i spend today", "1 entry: Mar 4, 2030") == []


def test_a_store_reply_that_ignores_a_figure_is_undone_and_others_get_the_part():
    def reply(text, store):
        return lambda part, state: B.Obs("done", text, data={"store": True} if store else {})

    moves = [B.Move("records", reply("Altogether that is 4.", True), writes=lambda p: True),
             B.Move("sum", reply("That is 12.", False))]
    res = B.run("four more like the 37 one", moves)
    assert res.move == "sum"
    assert [e["unused"] for e in res.state.log if "unused" in e] == [["37"]]


def test_a_bare_time_states_no_day_and_the_time_must_be_kept():
    assert reading.read("move lunch to 6pm", NOW).day is None
    assert lacks("move lunch to 6pm", "Updated lunch.", [("~", "meetings", {"time": "18:00"})]) == []
    assert lacks("move lunch to 6pm", "Updated lunch.") == ["18:00"]


def test_ids_and_stamps_do_not_count_and_rows_do():
    assert lacks("add 41", "Saved.", [("+", "x", {"id": "41", "created": "41"})]) == ["41"]
    assert reading.unused(reading.read("show my last 3 expenses", NOW), "three rows", [], (3,)) == []


def test_a_refusal_is_final_and_an_undone_proposal_leaves_nothing_to_confirm():
    held = []

    def ask(part, state):
        held.append("armed")
        return B.Obs("ambiguous", "Save it?", data={"store": True, "result": {"status": "confirm"}})

    def no(part, state):
        return B.Obs("failed", "I don't store secrets.", data={"store": True, "result": {"status": "abstain"}})

    B.run("save gas 61", [B.Move("input", ask, writes=lambda p: True, snapshot=lambda: held.clear)])
    assert held == []
    assert "secrets" in B.run("remember my pin 4421", [B.Move("records", no, writes=lambda p: True)]).text


def test_a_lookup_that_lists_rows_without_the_thing_asked_about_does_not_answer():
    from types import SimpleNamespace

    from tool_system.loop_moves import records

    def reply(text):
        got = {"status": "done", "action": "query", "tool": "travel"}
        ctl = SimpleNamespace(loop_lane=lambda name, part: got, tools={"travel": {"name": "travel"}})
        return records._asked_for(ctl, text, got)

    assert reply("whats the cap on travel reimbursement") == "reimbursement"
    assert reply("show my travel") == ""

    def listed(part, state):
        return B.Obs("done", "Kyoto, May 2", data={"store": True, "asked": "reimbursement"})

    res = B.run("whats the cap on reimbursement", [B.Move("records", listed)])
    assert [e["unused"] for e in res.state.log if "unused" in e] == [["reimbursement"]]
