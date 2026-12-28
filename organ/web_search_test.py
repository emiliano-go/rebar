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


def test_web_loop_runs_on_a_fake_backend(monkeypatch):
    """The loop takes its search from the backend; facts are verbatim sentences of the fetched page."""
    from organ import web_loop
    from tool_system import web_fetch

    page = ("<html><body><p>Ada Lovelace wrote the first published algorithm in 1843 for the "
            "Analytical Engine designed by Charles Babbage.</p></body></html>")
    fake = FakeBackend([{"url": "https://c.example/ada", "title": "Ada", "snippet": ""},
                        {"url": "https://d.example/ada", "title": "Ada two", "snippet": ""}])
    monkeypatch.setattr(web_search, "configured", lambda: fake)
    monkeypatch.setattr(web_fetch, "_fetch_page", lambda url: page)
    res = web_loop.run("In what year did Ada Lovelace publish the first algorithm?")
    assert res.status in ("facts", "conflict", "failed")
    for f in res.facts:
        assert f["text"] in web_fetch._main_text(page) or f["text"] in page
    assert fake.queries and fake.queries[0].startswith("In what year")
    assert res.steps and res.steps[0]["step"] == "search"


def test_web_loop_search_failure_is_a_recorded_failure(monkeypatch):
    from organ import web_loop

    class Broken(web_search.Backend):
        def search(self, query, timeout):
            raise RuntimeError("engine down")

    monkeypatch.setattr(web_search, "configured", lambda: Broken())
    res = web_loop.run("Who wrote Hamlet?")
    assert res.status == "failed"
    assert any(s.get("outcome") == "failed" and "engine down" in s.get("error", "") for s in res.steps)
