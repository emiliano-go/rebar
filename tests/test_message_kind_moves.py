"""The kind of a message picks its moves, and a question never saves."""
import datetime
from decimal import Decimal

import pytest

from organ.graph import big_loop as B
from organ.internal import record_facts, steps, think

TODAY = datetime.date(2026, 12, 30)


class Txn:
    def __init__(self):
        self.staged = []

    def savepoint(self):
        return len(self.staged)

    def changes(self, point):
        return self.staged[point:]

    def rollback(self, point):
        del self.staged[point:]


def pick(kind, saves):
    return lambda part, moves: ({"kind": kind, "sure": 1.0, "saves": saves, "free": ()}, list(moves))


def writer(txn):
    def run(_part, _state):
        txn.staged.append(("shopping", "1", None, {"item": "rope"}))
        return B.Obs("done", "Saved rope.")
    return B.Move("records", run)


def test_a_question_that_would_save_is_undone_and_others_are_asked():
    txn = Txn()
    other = B.Move("documents", lambda p, s: B.Obs("done", "It is on the shelf."))
    got = B.run("where is the rope", [writer(txn), other], txn=txn, pick=pick("ask", False))
    assert (got.move, got.text, txn.staged) == ("documents", "It is on the shelf.", [])


def test_a_change_is_kept():
    txn = Txn()
    got = B.run("rope for the shed", [writer(txn)], txn=txn, pick=pick("change", True))
    assert got.move == "records" and len(txn.staged) == 1


def test_the_kind_is_logged_once_for_the_part():
    got = B.run("hello", [B.Move("a", lambda p, s: B.Obs("done", "Hi."))], pick=pick("chat", False))
    assert [e["kind"] for e in got.state.log if "kind" in e] == ["chat"]


def moves():
    from loop_moves import kinds
    names = {*kinds.ALWAYS, *kinds.LAST, *(n for v in kinds.FOR.values() for n in v)}
    return kinds, [B.Move(n, lambda p, s: None, lambda p: True) for n in sorted(names)]


def test_every_name_a_kind_lists_is_a_move_the_loop_builds():
    import loop_moves
    kinds, listed = moves()
    assert {m.name for m in listed} <= set(loop_moves.PLAIN + loop_moves.ENGINE_PLAIN)


def test_only_a_change_may_write():
    kinds, listed = moves()
    info, chosen = kinds.picker(lambda p: [("ask", 0.9), ("change", 0.1)])("x", listed)
    assert not any(m.writes("x") for m in chosen if m.name not in kinds.ALWAYS) and not info["saves"]
    info, chosen = kinds.picker(lambda p: [("change", 0.9), ("ask", 0.1)])("x", listed)
    assert info["saves"] and any(m.name == "records" and m.writes("x") for m in chosen)


def test_an_unsure_change_is_not_saved_at_once():
    kinds, listed = moves()
    _, chosen = kinds.picker(lambda p: [("change", 0.5), ("ask", 0.4)])("x", listed)
    assert "records" not in [m.name for m in chosen] and "input" in [m.name for m in chosen]


def test_a_missing_move_is_an_error():
    kinds, listed = moves()
    with pytest.raises(ValueError):
        kinds.picker(lambda p: [("chat", 0.9)])("x", listed[:3])


def fact(store, nouns, fields, record):
    return record_facts.of_record(store, nouns, fields, record)


SPEND = {"item": "keyword", "amount": "money", "date": "date"}
FACTS = record_facts.Facts([], lambda: [
    fact("expenses", "expense", SPEND, {"id": 1, "item": "taxi", "amount": 18, "date": "2026-12-20"}),
    fact("expenses", "expense", SPEND, {"id": 2, "item": "museum", "amount": 11.5, "date": "2026-12-21"}),
    fact("travel", "trip", {"title": "keyword", "date": "date"}, {"id": 3, "title": "oslo", "date": "2027-01-09"}),
    fact("facts", "", {"title": "keyword", "value": "value"}, {"id": 4, "title": "birthday", "value": "3 march 1988"})])
WORLD = steps.World(statements=FACTS, today=TODAY)


def test_a_calculation_reads_an_amount_from_a_record():
    ran = steps.run("divide", {"a": "the taxi", "b": "4"}, WORLD, "split the taxi 4 ways")
    assert ran.value == Decimal("4.5")


def test_a_countdown_reads_a_date_from_a_record_and_names_it():
    ran = steps.run("until", {"event": "my trip"}, WORLD, "how many days to my trip")
    assert ran.text.startswith("10 days") and "oslo" in ran.text


def test_a_birthday_comes_round_again():
    assert think._next(datetime.date(1988, 3, 3), TODAY) == datetime.date(2027, 3, 3)
    assert think._next(datetime.date(1988, 2, 29), TODAY) == datetime.date(2027, 3, 1)
    assert steps.run("until", {"event": "my birthday"}, WORLD, "days to my birthday").text.startswith("63 days")


def test_two_records_of_one_name_and_different_amounts_are_not_guessed():
    two = record_facts.Facts([], lambda: [fact("expenses", "expense", SPEND, {"id": i, "item": "taxi", "amount": i})
                                          for i in (4, 9)])
    assert steps.run("divide", {"a": "the taxi", "b": "2"}, steps.World(statements=two, today=TODAY),
                     "split the taxi in 2").status == "missing"


def test_more_than_names_a_subtraction_whatever_the_head_picked():
    from organ.graph import reason_route
    ran, _ = reason_route.answer("how much more was the taxi than the museum", FACTS, lambda a: [], TODAY,
                                 lambda q: [("add", 0.8, {"a": "the taxi", "b": "the museum"})])
    assert ran.value == Decimal("6.5")
