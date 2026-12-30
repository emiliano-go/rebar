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
