"""Tests for organ/web_search.py (pluggable backend) with a fake backend and a fake HTTP reply."""
import io
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tool_system")))

from organ import web_search  # noqa: E402


class FakeBackend(web_search.Backend):
    name = "fake"

    def __init__(self, rows):
        self.rows = rows
        self.queries = []

    def search(self, query, timeout):
        self.queries.append(query)
        return list(self.rows)


def test_search_passes_query_to_backend_only():
    fake = FakeBackend([{"url": "https://a.example/x", "title": "A", "snippet": "s"}])
    rows = web_search.search("who wrote it", 5.0, backend=fake)
    assert fake.queries == ["who wrote it"]
    assert rows[0]["url"] == "https://a.example/x"


def test_unknown_backend_is_loud(monkeypatch):
    monkeypatch.setenv("REBAR_SEARCH_BACKEND", "nope")
    with pytest.raises(ValueError):
        web_search.configured()


def test_json_backend_needs_placeholder(monkeypatch):
    monkeypatch.setenv("REBAR_SEARCH_BACKEND", "json")
    monkeypatch.setenv("REBAR_SEARCH_JSON_URL", "https://api.example/search")
    with pytest.raises(ValueError):
        web_search.configured()


def test_json_backend_parses_and_encodes_query(monkeypatch):
    seen = {}
    payload = {"results": [{"url": "https://b.example/p", "title": "B", "content": "c"},
                           {"title": "no url"}, "junk"]}

    def fake_open(req, timeout=None):
        seen["url"] = req.full_url
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(web_search.urllib.request, "urlopen", fake_open)
    backend = web_search.JsonBackend("https://api.example/s?q={query}", "results")
    rows = backend.search("Berlin Wall & fall", 3.0)
    assert seen["url"] == "https://api.example/s?q=Berlin+Wall+%26+fall"
    assert rows == [{"url": "https://b.example/p", "title": "B", "snippet": "c"}]


def test_json_backend_failure_raises(monkeypatch):
    def boom(req, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(web_search.urllib.request, "urlopen", boom)
    with pytest.raises(OSError):
        web_search.JsonBackend("https://api.example/s?q={query}", "results").search("x", 1.0)


def test_json_backend_bad_shape_raises(monkeypatch):
    monkeypatch.setattr(web_search.urllib.request, "urlopen",
                        lambda req, timeout=None: io.BytesIO(b'{"hits": []}'))
    with pytest.raises(ValueError):
        web_search.JsonBackend("https://api.example/s?q={query}", "results").search("x", 1.0)


def web(monkeypatch, pages, rows):
    """A fake web behind the plug-in backend."""
    from tool_system import web_fetch

    class Fake(web_search.Backend):
        name = "fake"

        def __init__(self):
            self.queries = []

        def search(self, query, timeout):
            self.queries.append(query)
            return rows

    fake = Fake()
    monkeypatch.setenv("REBAR_SEARCH_BACKEND", "json")
    monkeypatch.setenv("REBAR_WEB_FIND_CE", "0")
    monkeypatch.setattr(web_search, "configured", lambda: fake)
    monkeypatch.setattr(web_fetch, "_fetch_page", lambda url: pages.get(url, ""))
    return fake


def page(sentence):
    return "<html><body><p>%s</p></body></html>" % sentence


def sites(n):
    return [{"url": "https://s%d.example/x" % i, "title": "Ada %d" % i, "snippet": ""} for i in range(n)]


QUESTION = "In what year did Ada Lovelace publish the first algorithm?"
TRUE = "Ada Lovelace published the first algorithm in 1843, in notes on the Analytical Engine."


def test_the_judge_decides_and_sees_verbatim_sentences(monkeypatch):
    from organ import web_loop

    web(monkeypatch, {r["url"]: page(TRUE) for r in sites(2)}, sites(2))
    res = web_loop.run(QUESTION, judge=lambda q, top: {"value": top[0].text})
    assert res.status == "answered" and res.answer["value"] == TRUE
    assert [s["step"] for s in res.steps] == ["search", "read", "judge"]


def test_a_refusal_sends_the_loop_to_read_further(monkeypatch):
    from organ import web_loop
    from organ import web_find

    rows = sites(web_find.MAX_PAGES + 1)
    pages = {r["url"]: page("Ada Lovelace was born in London in 1815 and studied mathematics there.") for r in rows}
    pages[rows[-1]["url"]] = page(TRUE)
    web(monkeypatch, pages, rows)

    def judge(q, top):
        return {"value": TRUE} if any(p.text == TRUE for p in top) else None

    res = web_loop.run(QUESTION, judge=judge)
    assert res.status == "answered"
    assert [s["outcome"] for s in res.steps if s["step"] == "judge"] == ["refused", "accepted"]


def test_a_name_no_page_mentions_is_never_answered(monkeypatch):
    from organ import web_loop

    web(monkeypatch, {r["url"]: page("The first algorithm was published in 1843 by someone.") for r in sites(2)}, sites(2))
    res = web_loop.run("In what year did Zorblax Quimby publish the first algorithm?", judge=lambda q, t: {"value": "x"})
    assert res.status == "failed" and res.reason == "entity_missing"


def test_web_loop_search_failure_is_a_recorded_failure(monkeypatch):
    from organ import web_loop

    class Broken(web_search.Backend):
        def search(self, query, timeout):
            raise RuntimeError("engine down")

    monkeypatch.setenv("REBAR_SEARCH_BACKEND", "json")
    monkeypatch.setattr(web_search, "configured", lambda: Broken())
    res = web_loop.run("Who wrote Hamlet?")
    assert res.status == "failed" and res.reason == "web_unreachable"
    assert any(s.get("outcome") == "failed" and "engine down" in s.get("error", "") for s in res.steps)


def test_the_second_hop_reads_passages_in_the_judges_order(monkeypatch):
    from organ import web_loop
    from organ import web_find

    def rank(passages, question, diag, count=0):
        passages.sort(key=lambda p: "Zed" not in p.text)

    monkeypatch.setattr(web_find, "_ce_rerank", rank)
    state = web_loop._Run("Who wrote Hamlet?", dict(web_loop.DEFAULT_BUDGET), None)
    state.passages = [web_find.Passage(t, "https://a.com", "a", None) for t in
                      ("Hamlet was written by Ann Other.", "Hamlet was staged by Zed Person.", "nothing named here")]
    state.top()
    assert "Zed" in state.passages[0].text and len(state.passages) == 3


def test_model_files_are_found_from_any_working_directory(monkeypatch, tmp_path):
    import os

    from organ import web_passage_reranker

    monkeypatch.delenv("REBAR_WEB_PASSAGE_RERANKER_CKPT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert os.path.isabs(web_passage_reranker._ckpt_path())
