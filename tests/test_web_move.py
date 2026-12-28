"""The web move: page sentences with their source, or a miss. The search is replaced."""
import sys
import types

import pytest

import api_big_loop


@pytest.fixture
def search(monkeypatch):
    def install(status, facts=()):
        module = types.ModuleType("organ.web_loop")
        module.run = lambda q, budget=None, journal=None: types.SimpleNamespace(
            status=status, facts=list(facts), reason="", steps=[])
        import organ
        monkeypatch.setitem(sys.modules, "organ.web_loop", module)
        monkeypatch.setattr(organ, "web_loop", module, raising=False)
    return install


def test_facts_are_quoted_verbatim_with_their_address(search):
    search("facts", [{"text": "The tower is 828 metres tall.", "url": "https://a.example/t", "title": "Towers"}])
    obs = api_big_loop.web_answer("how tall is the tower?")
    assert obs.status == "done"
    assert "The tower is 828 metres tall." in obs.text and "https://a.example/t" in obs.text


def test_nothing_found_is_a_miss_with_no_page_text(search):
    search("failed")
    obs = api_big_loop.web_answer("how tall is the tower?")
    assert obs.status == "missing" and "http" not in obs.text
