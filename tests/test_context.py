"""Follow-up questions read against the turns before them."""
from organ.graph import big_loop as B
from organ.graph.context import meanings

EARLIER = [("Who commands the Meridian Star?", ["Ana Ruiz commands the Meridian Star."])]


def test_a_pronoun_takes_what_the_last_turn_named():
    assert meanings("How heavy is it?", EARLIER)[0] == "How heavy is the Meridian Star?"
    assert meanings("Where does she live?", EARLIER)[0] == "Where does Ana Ruiz live?"      # she: the answer


def test_and_what_about_repeats_the_question_for_another_thing():
    assert meanings("And the Blue Heron?", EARLIER) == ["Who commands the Blue Heron?"]


def test_a_question_that_names_its_subject_is_left_alone():
    assert meanings("How heavy is the Blue Heron?", EARLIER) == []
    assert meanings("delete it", EARLIER) == []
    assert meanings("How heavy is it?", []) == []


def test_the_loop_tries_readings_until_one_is_answered():
    def docs(part, state):
        return B.Obs("done", "1990") if part == "When was Ana Ruiz born?" else B.Obs("missing", "nothing")

    res = B.run("When was she born?", [B.Move("docs", docs)],
                readings=lambda part: meanings(part, EARLIER))
    assert res.status == "done" and res.text == "1990"


def test_half_a_message_is_kept_only_when_the_reply_asks_about_the_rest():
    class Txn:
        """Counts what is written; a rollback empties it."""
        def __init__(self): self.rows = []
        def savepoint(self): return len(self.rows)
        def rollback(self, point): del self.rows[point:]
        def changes(self, point): return [("shopping", str(n), None, {"item": r}) for n, r in enumerate(self.rows[point:])]

    for status, kept in (("ambiguous", ["stapler"]), ("done", [])):
        txn = Txn()

        def save(part, state, status=status, txn=txn):
            txn.rows.append("stapler")
            return B.Obs(status, "Saved: stapler.", data={"lost": True})
        try:
            B.run("add a stapler and the thing", [B.Move("input", save, lambda _part: True)], txn=txn)
        except AttributeError as err:       # the real transaction's names, if they ever change
            raise AssertionError("stand-in out of date: %s" % err) from err
        assert txn.rows == kept, status


def test_the_clients_tools_read_the_whole_request_whatever_kind_it_is():
    seen, asked = [], []

    def tools(part, state):
        seen.append(part)
        return B.Obs("ambiguous", "", data={"tool_calls": [1, 2]}) if "book" in part else None

    def pick(part, moves):
        asked.append(part)
        return {"kind": "lookup", "sure": 1.0, "saves": False, "free": ()}, list(moves)
    moves = [B.Move("planner", tools, lambda _part: True, whole=True), B.Move("docs", lambda part, state: B.Obs("done", "42"))]
    both = B.run("book a table for two and book a taxi", moves, pick=pick)
    assert both.data["tool_calls"] == [1, 2] and seen == ["book a table for two and book a taxi"] and not asked
    assert B.run("How deep is it?", moves, pick=pick).text == "42" and asked     # none of them fits: the loop goes on
