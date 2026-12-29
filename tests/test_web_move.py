"""The web move: the finder's quoted answer, or a miss. The finder is replaced."""
import pytest

from loop_moves import web
from organ import web_research


@pytest.fixture
def finder():
    """The tool server's web run, replaced: answers with what the test installed."""
    class Ctl:
        def install(self, got):
            self.got = got

        def __call__(self, got):
            self.install(got)

        def web_look(self, question, seconds, token=None):
            return self.got
    return Ctl()


def test_the_finders_answer_is_the_observation(finder):
    finder({"status": "done", "tool": "research", "action": "query",
            "value": "The tower is 828 metres tall.",
            "sources": [{"url": "https://a.example/t"}]})
    obs = web.web_answer("how tall is the tower?", finder)
    assert obs.status == "done" and "828 metres" in obs.text and "https://a.example/t" in obs.text


def test_nothing_found_is_a_miss_with_no_page_text(finder):
    finder({"status": "abstain", "tool": "research", "reason": "web_unreachable"})
    obs = web.web_answer("how tall is the tower?", finder)
    assert obs.status == "missing" and "http" not in obs.text


def test_the_web_run_is_made_by_the_tool_server_and_traced_when_asked(monkeypatch, tmp_path):
    import json

    from core_py import registry_api

    got = {"status": "abstain", "diagnostics": {"web_loop": [{"step": "judge", "took": 0.4, "rank": 0.1}]}}
    monkeypatch.setattr(web_research, "run_find_research", lambda q, **kw: got)
    owner = next(c for c in vars(registry_api).values() if isinstance(c, type) and "web_look" in vars(c))
    monkeypatch.setenv("REBAR_OBSERVE", "info,web=debug")
    monkeypatch.setenv("REBAR_OBSERVE_DIR", str(tmp_path))
    assert owner.web_look(None, "who?", 9.0) is got
    row = json.loads((tmp_path / "web.jsonl").read_text())
    assert row["steps"][0]["rank"] == 0.1 and "q" not in row       # the question only at trace


class _Ctl:
    def __init__(self, got):
        self.got, self.asked = got, []

    def web_look(self, question, seconds, token=None):
        self.asked.append(question)
        return self.got

    def web_allowed(self, question):
        return True


def test_one_web_run_for_one_question_in_a_turn():
    from types import SimpleNamespace

    from organ.graph.big_loop import State


    ctl = _Ctl({"status": "abstain", "reason": "no_answer_in_sources"})
    move = web.moves(SimpleNamespace(ctl=ctl))["web"]
    state = State("How tall is it?", ["How tall is it?"])
    state.wanted[0] = "how tall is it"
    first = move.run("How tall is it?", state)
    state.wanted[0] = "how tall is that tower"       # another wording for the same question
    assert move.run("How tall is it?", state) is first
    assert len(ctl.asked) == 1 and first.data["looked"]


def test_once_the_web_looked_the_reply_is_not_worded_about_the_users_records():
    from organ.graph import big_loop as B

    records = B.Move("engine", lambda _p, _s: B.Obs("missing", "Nothing in your shopping list."))
    looked = B.Move("web", lambda _p, _s: B.Obs("missing", "I found no page.", data={"looked": True}))
    assert B.run("How do you cook rice?", [records, looked]).text == "I found no page."
    assert B.run("How do you cook rice?", [records]).text == "Nothing in your shopping list."


def test_a_refused_search_is_taken_up_again_where_it_stopped(monkeypatch):
    from organ.graph import big_loop
    from tool_system.loop_moves import web

    class Ctl(_Ctl):
        def web_look(self, question, seconds, token=None):
            self.asked.append(token)
            if token is None:
                return {"status": "abstain", "more": True, "token": "t1"}
            return {"status": "done", "value": "It is 828 metres tall.", "sources": []}

    other = []
    ctl = Ctl(None)
    turn = type("T", (), {"ctl": ctl})()

    def wants(part, state):         # an organ that asks for the search, once
        state.wanted[state.part] = part

    result = big_loop.run("How tall is Burj Khalifa?", [
        big_loop.Move("other", lambda p, s: other.append(1)), big_loop.Move("wants", wants),
        web.moves(turn)["web"]])
    assert ctl.asked == [None, "t1"] and "828" in result.text
    assert len(other) == 1          # only the organ that asked for another try got one
