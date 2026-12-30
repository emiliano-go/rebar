"""Nothing said is lost in silence: what no field of a store takes is kept word for word."""
import random
import re

from organ.graph import act
from organ.graph.leftover import ALSO, rest
from organ.graph.understand import Request, Tool

STORE = Tool("spendings", "Money spent.", {"item": "keyword", "amount": "money", "date": "date"}, ("create", "query"))


def test_the_part_no_field_takes_is_kept_as_it_was_said():
    known = ("spendings", "spent")
    assert rest("spent 14 on a kettle at Moor & Daughters", ["14", "kettle"], known) == "at Moor & Daughters"
    assert rest("at the mill I spent 3 on flour", ["3", "flour"], known) == "at the mill I spent"
    assert rest("kettle 14, a present for Ines", ["14", "kettle"], known) == "a present for Ines"
    assert rest("please put down a kettle for 14", ["14", "kettle"], known) == ""
    assert rest("spent 14 on two kettles", ["14", "kettle"], known) == "on two"
    assert rest("spent 14 on a kettle on Friday", ["14", "kettle", "Friday"], known) == ""


def test_every_word_of_any_message_is_in_a_value_kept_or_known():
    rng = random.Random(2)
    things, more = "kettle rope lamp soil bread".split(), "Moor Daughters garage neighbour harvest birthday".split()
    for _ in range(500):
        value, amount = rng.choice(things), str(rng.randint(2, 99))
        tail = " ".join(rng.choice(["at", "for", "with", "from"]) + " the " + rng.choice(more) for _ in range(rng.randint(0, 3)))
        text = "spent %s on a %s %s" % (amount, value, tail)
        kept = rest(text, [amount, value], ("spendings", "spent"))
        assert all(w in kept for w in more if w in text.split()), (text, kept)
        assert all(piece in text for piece in kept.split(", "))        # word for word, nothing made up


class Ctl:
    tools: dict = {}

    def __init__(self):
        self.rows = []

    def _read(self, _tool):
        return self.rows

    def do_create(self, _tool, fields):
        self.rows.append(dict(fields))


def test_it_is_saved_said_and_found_again():
    ctl = Ctl()
    for item, shop in (("kettle", "at Moor & Daughters"), ("rope", "at the harbour, for Ines")):
        got = act.act(ctl, Request("spendings", "create", {"item": item, "amount": "14"}, 1.0, "x", also=shop), STORE, save=True)
        assert got.status == "done" and shop in got.text
    assert ctl.rows[0][ALSO] == "at Moor & Daughters"
    got = act.act(ctl, Request("spendings", "query", {}, 1.0, "what did I spend at Moor & Daughters?"), STORE)
    assert "kettle" in got.text and "rope" not in got.text
    assert act.kept_with(ctl.rows, "what was for Ines?") and not act.kept_with(ctl.rows, "what did I buy at the mill?")


def test_an_entry_without_leftovers_is_as_before():
    ctl = Ctl()
    act.act(ctl, Request("spendings", "create", {"item": "kettle", "amount": "14"}, 1.0, "x"), STORE, save=True)
    assert ctl.rows == [{"item": "kettle", "amount": 14}]
    assert not re.search("None|also", act._shown(ctl.rows[0], STORE))
