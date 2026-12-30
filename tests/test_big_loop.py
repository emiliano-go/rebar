"""The big loop: reopening on a miss, figures passed on, and writes that are never retried."""
import pytest

from organ.graph import big_loop as B
from organ.graph.heads import Decision, HeadError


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


def test_half_a_chain_is_not_answered_and_the_request_is_taken_whole():
    asked = "what is the total of invoice 5 and then add 21% VAT to that"
    seen = []
    res = B.run(asked, [move("w", lambda p: B.Obs("done", "whole answer"), writes=True, seen=seen),
                        move("records", lambda p: B.Obs("done", "no figure here") if "invoice" in p else None)])
    assert res.text == "whole answer" and [p for _, p in seen] == [asked]      # no part was written


def test_the_head_can_revert_a_claimed_answer_and_it_stays_on_record():
    class Head(B.RuleHead):
        def decide(self, view):
            if view.observations[-1]["move"] == "a":
                return Decision("repair", reason="weak")
            return super().decide(view)

    res = B.run("q", [move("a", lambda p: B.Obs("done", "weak")), move("b", lambda p: B.Obs("done", "B"))], Head())
    g = res.state.graph
    assert res.text == "B" and g.can_finish()
    assert any(n["data"].get("text") == "weak" for n in g.nodes(live_only=False).values())
    assert all(n["data"].get("text") != "weak" for n in g.nodes().values())


def test_a_miss_is_never_judged_finished():
    class Eager:
        def decide(self, view):
            return Decision("finish")

    res = B.run("q", [move("a", lambda p: B.Obs("missing", "need x"))], Eager())
    assert (res.status, res.text) == ("missing", "need x") and not res.state.graph.can_finish()


class Says:
    def __init__(self, action):
        self.action = action

    def decide(self, view):
        return Decision(self.action)


def test_a_head_that_never_finishes_still_gets_a_reply():
    res = B.run("q", [move("a", lambda p: B.Obs("done", "half of it"))], Says("continue"))
    assert (res.status, res.text) == ("partial", "half of it") and not res.state.graph.can_finish()


def test_what_was_rolled_back_is_never_said():
    for action in ("repair", "abstain"):
        res = B.run("q", [move("a", lambda p: B.Obs("done", "wrong"))], Says(action))
        assert (res.status, res.text) == ("failed", B.CANNOT)


def test_a_rolled_back_search_is_not_answered_with_a_records_miss():
    class RejectsWhatWasFound:
        def decide(self, view):
            return Decision("repair" if view.observations[-1]["status"] == "done" else "continue")

    res = B.run("q", [move("records", lambda p: B.Obs("missing", "ask me to search")),
                      move("web", lambda p: B.Obs("done", "wrong", data={"looked": True}))], RejectsWhatWasFound())
    assert (res.status, res.text) == ("failed", B.CANNOT)


def test_not_yet_keeps_going_and_uses_what_was_found():
    class TwoSteps:
        def decide(self, view):
            found = [o for o in view.observations if o["status"] == "done"]
            return Decision("finish" if any(o["move"] == "second" for o in found) else "continue")

    def second(part, state):
        known = [n for n in state.graph.nodes().values() if n["data"].get("text") == "Ana directed it"]
        return B.Obs("done", "Ana was born in Lugo") if known else None

    res = B.run("where was the director born", [B.Move("second", second),
                B.Move("first", lambda p, s: B.Obs("done", "Ana directed it"))], TwoSteps())
    assert res.text == "Ana was born in Lugo" and res.state.graph.can_finish()


def test_a_move_that_passes_costs_nothing():
    res = B.run("q", [move("p%d" % i, lambda p: None) for i in range(20)] + [move("b", lambda p: B.Obs("done", "B"))])
    assert res.text == "B"


def test_a_chain_that_breaks_is_rolled_back_and_taken_whole():
    asked = "what is the total of invoice 5 and then add 21% VAT to that"
    res = B.run(asked, [move("math", lambda p: B.Obs("done", "242") if p == asked else None)])
    g = res.state.graph
    assert (res.text, res.status) == ("242", "done") and g.can_finish()
    assert len(g.requests()) == 1 and len([n for n in g.nodes(live_only=False).values() if n["kind"] == "request"]) == 3


def test_a_round_of_misses_is_not_repeated():
    seen = []
    B.run("q", [move("a", lambda p: B.Obs("missing", "need x"), seen=seen),
                move("b", lambda p: B.Obs("failed", "nothing"), seen=seen)])
    assert [n for n, _ in seen] == ["a", "b"]


class Saver:
    def __init__(self):
        self.rows, self.held = [], []

    def savepoint(self):
        return len(self.rows)

    def changes(self, point):
        return [["notes", str(i), None, r] for i, r in enumerate(self.rows[point:], point)]

    def rollback(self, point):
        del self.rows[point:]

    def move(self, name, text="saved"):
        def run(part, state):
            self.rows.append(name)
            return B.Obs("done", text)

        def snapshot():
            was = list(self.held)
            return lambda: self.held.__setitem__(slice(None), was)
        return B.Move(name, run, lambda _p: True, snapshot)


def test_a_head_that_keeps_going_never_saves_twice():
    class Open:
        def decide(self, view):
            return Decision("continue")

    txn = Saver()
    B.run("save it", [txn.move("a"), txn.move("b"), B.Move("c", lambda p, s: B.Obs("done", "look"))], Open(), txn)
    assert txn.rows == ["a"]


def test_a_rollback_keeps_what_was_already_waiting():
    class Head:
        def decide(self, view):
            return Decision("repair")

    txn = Saver()
    txn.held = ["a question from last turn"]

    def run(part, state):
        txn.held.clear()
        return B.Obs("done", "x")

    move_ = B.Move("m", run, snapshot=lambda: (lambda was=list(txn.held): txn.held.extend(was)))
    B.run("q", [move_], Head(), txn)
    assert txn.held == ["a question from last turn"]


def test_an_answer_is_never_returned_as_a_question():
    res = B.run("q", [move("a", lambda p: B.Obs("done", "the answer"))], Says("clarify"))
    assert res.status == "partial"


def test_a_miss_that_wants_a_search_reaches_the_web_move_even_from_a_writing_move():
    def engine(part, state):
        return B.Obs("missing", "not in your documents", data={"wants": "web"})

    web = B.Move("web", lambda part, state: B.Obs("done", "a quoted page sentence"))
    res = B.run("look up the tallest tower", [B.Move("engine", engine, writes=lambda p: True), web])
    assert res.status == "done" and res.text == "a quoted page sentence" and res.move == "web"


def test_a_failed_search_leaves_the_document_miss_as_the_reply():
    def engine(part, state):
        return B.Obs("missing", "not in your documents", data={"wants": "web"})

    web = B.Move("web", lambda part, state: B.Obs("missing", "the web did not say either"))
    res = B.run("how tall is it?", [B.Move("engine", engine), web])
    assert res.status == "missing" and res.text == "not in your documents"


def test_an_inner_question_that_asks_back_leaves_nothing_waiting():
    waiting = []

    def docs(part, state):
        if part.startswith("Which"):
            waiting.append("armed")
            return B.Obs("ambiguous", "do you mean A or B?")
        return B.Obs("missing", "nothing states it")

    move_ = B.Move("docs", docs, snapshot=lambda: (lambda n=len(waiting): waiting.__delitem__(slice(n, None))))
    res = B.run("How tall is the tower that Gustave Eiffel built?", [move_], value_of=lambda q, t: "x")
    assert res.status == "missing" and waiting == []


def test_a_save_is_kept_without_asking_the_head():
    txn = Saver()
    res = B.run("save it", [txn.move("a")], Says("repair"), txn)
    assert res.status == "done" and txn.rows == ["a"]


def test_a_did_you_mean_does_not_stop_the_split():
    dropped = []

    def ask(part, state):
        if part.startswith("How heavy is the ferry that"):
            return B.Obs("ambiguous", "did you mean?")
        if part.startswith("Which ferry"):
            return B.Obs("done", "Ana is the captain of the Blue Heron.")
        return B.Obs("done", "The Blue Heron weighs 4,200 tonnes.") if "Blue Heron" in part else None

    moves = [B.Move("docs", ask, snapshot=lambda: lambda: dropped.append(1))]
    got = B.run("How heavy is the ferry that Ana is the captain of?", moves,
                       value_of=lambda q, text: "the Blue Heron")
    assert got.status == "done" and "4,200" in got.text and dropped


def test_an_unsure_answer_to_a_reading_is_not_thrown_away():
    class Unsure:
        def decide(self, view):
            return Decision("continue", reason="fairly sure")

    def docs(part, state):
        return B.Obs("done", "6,900 tonnes") if part == "How heavy is the Amber Gull?" else B.Obs("missing", "no")

    got = B.run("And the Amber Gull?", [B.Move("docs", docs)], head=Unsure(),
                readings=lambda part: ["How heavy is the Amber Gull?"] if part.startswith("And") else [])
    assert got.text == "6,900 tonnes"


def test_a_nested_turns_reply_is_shown_as_it_was_worded():
    from api_core import render
    assert "Which one?" in render({"status": "missing", "text": "Which one?", "move": "input"})
