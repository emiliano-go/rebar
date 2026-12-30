"""A read that finds nothing goes on to the other moves; nothing else changes."""
from organ.graph import big_loop as B
from tool_system.api_input_act import _outcome


def move(name, obs, writes=False):
    return B.Move(name, lambda part, state: obs, lambda _p: writes)


MISS = B.Obs("missing", "no expenses", data={"read_miss": True})


def test_a_read_miss_leaves_later_moves_their_turn_even_from_a_writer():
    res = B.run("show batteries", [move("input", MISS, writes=True),
                                   move("docs", B.Obs("done", "page 3"), writes=True)])
    assert (res.move, res.text) == ("docs", "page 3")


def test_a_read_miss_nobody_fills_is_the_reply():
    res = B.run("show batteries", [move("input", MISS, writes=True), move("b", None)])
    assert (res.status, res.text) == ("missing", "no expenses")


def test_a_miss_that_is_not_a_read_still_ends_a_writers_turn():
    res = B.run("drop the bus", [move("input", B.Obs("missing", "need the amount"), writes=True),
                                 move("b", B.Obs("done", "B"))])
    assert res.text == "need the amount"


def test_one_status_for_several_requests():
    assert _outcome(["done", "missing"])["status"] == "done"
    assert _outcome(["missing", "ask"])["status"] == "ask"
    assert _outcome(["done", "confirm"])["status"] == "confirm"
    assert _outcome(["missing"]) == {"status": "missing", "read_miss": True}


class _Web:
    def web_allowed(self, _part):
        return True

    def web_look(self, *_a):
        return {"status": "abstain", "reason": "none"}


def test_a_miss_in_their_own_records_is_not_searched_for_unasked():
    """"anything on tomorrow?" has no "my" in it: only the miss says it is about their records."""
    from types import SimpleNamespace

    from tool_system.loop_moves import web

    look = web.moves(SimpleNamespace(ctl=_Web()))["web"].run
    state = B.State("anything on tomorrow?", ["anything on tomorrow?"], misses=[("input", MISS)])
    assert look("anything on tomorrow?", state) is None
    state.misses = [("input", B.Obs("missing", "nothing"))]
    assert look("anything on tomorrow?", state) is not None
