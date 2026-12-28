"""The web move: the finder's quoted answer, or a miss. The finder is replaced."""
import pytest

import api_big_loop
from organ import web_research


@pytest.fixture
def finder(monkeypatch):
    def install(got):
        monkeypatch.setattr(web_research, "run_find_research", lambda q, **kw: got)
    return install


def test_the_finders_answer_is_the_observation(finder):
    finder({"status": "done", "tool": "research", "action": "query",
            "value": "The tower is 828 metres tall.",
            "sources": [{"url": "https://a.example/t"}]})
    obs = api_big_loop.web_answer("how tall is the tower?")
    assert obs.status == "done" and "828 metres" in obs.text and "https://a.example/t" in obs.text


def test_nothing_found_is_a_miss_with_no_page_text(finder):
    finder({"status": "abstain", "tool": "research", "reason": "web_unreachable"})
    obs = api_big_loop.web_answer("how tall is the tower?")
    assert obs.status == "missing" and "http" not in obs.text
