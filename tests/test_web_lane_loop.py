"""The web lane retries only what the first pass leaves unanswered."""
import pytest

from organ import web_research


@pytest.fixture
def lane(monkeypatch):
    calls = []

    def install(first, again=None):
        def once(query, user, timeout_s, found):
            calls.append("again" if found == "LOOP" else "first")
            return dict(again if found == "LOOP" else first)
        monkeypatch.setattr(web_research, "_find_once", once)
        monkeypatch.setattr(web_research, "_loop_found", lambda q, t=None: "LOOP")
        return calls
    return install


def test_an_answer_on_the_first_pass_stops_there(lane):
    calls = lane({"status": "done", "value": "a"})
    assert web_research.run_find_research("q?")["value"] == "a" and calls == ["first"]


def test_a_miss_goes_round_again(lane):
    calls = lane({"status": "abstain", "reason": "no_answer_in_sources"}, {"status": "done", "value": "b"})
    assert web_research.run_find_research("q?")["value"] == "b" and calls == ["first", "again"]


def test_two_misses_keep_the_first_reason(lane):
    lane({"status": "abstain", "reason": "no_answer_in_sources"}, {"status": "abstain", "reason": "conflict"})
    assert web_research.run_find_research("q?")["reason"] == "no_answer_in_sources"


def test_an_unreachable_web_is_not_retried(lane):
    calls = lane({"status": "abstain", "reason": "web_unreachable"})
    web_research.run_find_research("q?")
    assert calls == ["first"]
