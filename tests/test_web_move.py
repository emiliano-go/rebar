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

        def web_look(self, question, seconds):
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
    monkeypatch.setenv("REBAR_WEB_TRACE", str(tmp_path / "web.jsonl"))
    assert owner.web_look(None, "who?", 9.0) is got
    assert json.loads((tmp_path / "web.jsonl").read_text())["steps"][0]["rank"] == 0.1
