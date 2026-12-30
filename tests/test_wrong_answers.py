"""The shapes behind answering about something else."""
from types import SimpleNamespace

from organ.graph import act, big_loop as B, context
from organ.graph.understand import Request, Tool

MEETINGS = Tool("meetings", "", {"title": "keyword", "date": "date"}, ("query",))


def read(text, when=None):
    rows = [{"title": "dentist", "date": "2027-01-05"}]
    ctl = SimpleNamespace(_read=lambda _name: rows)
    return act.act(ctl, Request("meetings", "query", sure=1, text=text, when=when or {}), MEETINGS)


def test_a_read_about_a_thing_no_record_mentions_finds_nothing():
    assert read("when is my recital").status == "missing"
    assert read("when is my dentist").status == "done"
    assert read("show my meetings").status == "done"


def test_a_read_keeps_to_the_day_asked_about():
    assert read("what is on then", {"date": "2027-02-01"}).status == "missing"


def test_an_ordinary_word_is_not_a_name():
    assert context.names("I'm not sure. If you like, ask again.") == []
    assert context.names("We asked Ana Ruiz. I'm told Sam knows.") == ["Ana Ruiz", "Sam"]


def test_an_unnamed_possessive_is_not_known_to_anyone_outside():
    assert context.unnamed("and its capital?") and context.unnamed("and her email?")
    assert not context.unnamed("what is Iceland and its capital?")


def test_the_reference_step_and_the_check_run_inside_the_loop():
    seen = []

    def run(part, state):
        seen.append(part)
        return B.Obs("done", "raw")

    res = B.run("delete it", [B.Move("a", run)], prepare=lambda t: "delete the milk",
                check=lambda o: B.Obs("done", "checked"))
    assert seen == ["delete the milk"] and res.text == "checked"
    assert res.state.log[0] == {"part": 0, "move": "prepare", "outcome": "changed"}


def test_their_own_subject_can_be_searched():
    assert not context.unnamed("how do bees make their honey")
    assert context.unnamed("where does she live")


def test_the_stores_own_words_and_dates_are_not_a_subject():
    rows = [{"title": "dentist", "date": "2027-01-05"}]
    ctl = SimpleNamespace(_read=lambda _n: rows, tools={"meetings": {"name": "meetings", "nouns": {"generic": ["appointment"]}}})
    for text in ("when is my next appointment", "show my tomorrow"):
        assert act.act(ctl, Request("meetings", "query", sure=1, text=text), MEETINGS).status == "done"


def test_the_forget_signal_is_never_run_as_words():
    from core_py.shared import DROP_PENDING
    from tool_system import api_big_loop

    ctl = SimpleNamespace(pending={"a": 1}, plan=[1], data="", converse=lambda *a: None)
    got = api_big_loop.turn({"messages": [{"role": "user", "content": DROP_PENDING}]}, ctl, "u",
                            SimpleNamespace(turn_id="t"))
    assert got["move"] == "drop_pending" and ctl.pending is None and ctl.plan is None
