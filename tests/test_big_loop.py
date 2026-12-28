"""The big loop: reopening on a miss, figures passed on, and writes that are never retried."""
from organ.graph import big_loop as B


def move(name, answers, writes=False, seen=None):
    def run(part, state):
        if seen is not None:
            seen.append((name, part))
        got = answers(part)
        return got
    return B.Move(name, run, lambda _p: writes)


def test_the_first_done_wins_in_order():
    res = B.run("what is it", [move("a", lambda p: None), move("b", lambda p: B.Obs("done", "B")),
                              move("c", lambda p: B.Obs("done", "C"))])
    assert (res.move, res.text) == ("b", "B")
    assert [s.status for s in res.state.steps] == ["pass", "done"]


def test_a_miss_reopens_for_the_next_read_move():
    res = B.run("q", [move("a", lambda p: B.Obs("missing", "need x")), move("b", lambda p: B.Obs("done", "B"))])
    assert (res.status, res.text) == ("done", "B")


def test_a_miss_nobody_fills_keeps_the_first_organs_words():
    res = B.run("q", [move("a", lambda p: B.Obs("missing", "need x")), move("b", lambda p: None)])
    assert (res.status, res.text, res.move) == ("missing", "need x", "a")


def test_no_write_after_another_move_claimed():
    seen = []
    B.run("q", [move("a", lambda p: B.Obs("missing", "need x")),
                move("w", lambda p: B.Obs("done", "saved"), writes=True, seen=seen)])
    assert seen == []


def test_a_write_ends_the_turn_even_when_it_misses():
    seen = []
    res = B.run("q", [move("w", lambda p: B.Obs("missing", "which one?"), writes=True),
                      move("b", lambda p: B.Obs("done", "B"), seen=seen)])
    assert res.text == "which one?" and seen == []


def test_a_figure_from_one_organ_feeds_another():
    seen = []
    records = move("records", lambda p: B.Obs("done", "Invoice 5 totals 200 euros.", value="200")
                   if "invoice" in p else None)
    math = move("math", lambda p: B.Obs("done", "242") if "VAT" in p else None, seen=seen)
    res = B.run("what is the total of invoice 5 and then add 21% VAT to that", [records, math])
    assert res.status == "done" and res.text.endswith("242")
    assert seen[-1][1] == "add 21% VAT to 200"


def test_half_a_chain_is_not_answered_and_nothing_is_written():
    seen = []
    res = B.run("what is the total of invoice 5 and then add 21% VAT to that",
                [move("w", lambda p: B.Obs("done", "saved"), writes=True, seen=seen),
                 move("records", lambda p: B.Obs("done", "no figure here") if "invoice" in p else None)])
    assert res.status == "pass" and res.text == "" and seen == []


def test_the_judge_can_reopen_a_claimed_answer():
    judge = lambda part, name, obs, state: B.CONTINUE if name == "a" else B.ANSWER
    res = B.run("q", [move("a", lambda p: B.Obs("done", "weak")), move("b", lambda p: B.Obs("done", "B"))], judge)
    assert res.text == "B"
