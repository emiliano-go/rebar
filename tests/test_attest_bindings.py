"""A worded line is bound to the values that filled it, and shown arithmetic is checked."""
import pytest

from core_py import attest
from core_py.voice_lines import say


def lines_book():
    attest.read("asked", "save lunch 14")
    attest.read("record", [{"item": "lunch", "amount": "14"}, {"item": "dinner", "amount": "30"}])
    attest.read("table", ["expenses", "text"])


def test_a_rendered_line_is_bound_to_the_values_it_was_filled_with():
    token = attest.start()
    try:
        lines_book()
        line = say({"ask": "save lunch 14"}, "act.saved", kind="expenses", what="lunch, 14")
        assert line in attest.ledger().lines
        assert attest.check(line)
        for bad in (line.replace("lunch", "dinner"), line.replace("lunch", "ghost")):
            with pytest.raises(attest.Unattested):
                attest.check(bad)
    finally:
        attest.stop(token)


def test_a_word_dropped_from_a_rendered_line_is_not_rebuilt_from_reads():
    token = attest.start()
    try:
        lines_book()
        line = say({"ask": "save lunch 14"}, "act.saved", kind="expenses", what="lunch, 14")
        with pytest.raises(attest.Unattested):
            attest.check(line.replace("lunch", ""))
        with pytest.raises(attest.Unattested):
            attest.check(line.replace("Saved ", ""))
    finally:
        attest.stop(token)


def test_a_value_in_a_rendered_line_still_needs_a_source():
    token = attest.start()
    try:
        line = say(None, "act.saved", kind="expenses", what="ghost, 99")
        with pytest.raises(attest.Unattested):
            attest.check(line)
    finally:
        attest.stop(token)


def test_a_rendered_line_crosses_the_process_boundary():
    token = attest.start()
    try:
        lines_book()
        line = say({"ask": "save lunch 14"}, "act.saved", kind="expenses", what="lunch, 14")
        data = attest.packed()
    finally:
        attest.stop(token)
    token = attest.start()
    try:
        attest.unpack(data)
        assert attest.check(line)
    finally:
        attest.stop(token)


def test_every_shown_equation_must_hold():
    token = attest.start()
    try:
        attest.read("asked", "what is 45 * 12")
        attest.read("table", ["45", "12", "540"])
        attest.work(("45", "12", "*"))
        assert attest.check("45 * 12 = 540")
        with pytest.raises(attest.Unattested, match="equation"):
            attest.check("45 * 12 = 12")
        with pytest.raises(attest.Unattested, match="equation"):
            attest.check("5 + 5 = 11")
        # A page's own text is untouched: an equality that is not a plain sum is not judged here.
        assert attest.equations_ok("E = mc^2")
        assert not attest.equations_ok("36 = 100")
        assert attest.equations_ok("(30 - 20) / 20 * 100 = 50%")
    finally:
        attest.stop(token)
