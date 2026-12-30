"""Offline tests for the shared search backend chain.

No test reaches the network: ``_open`` is the one guarded transport, and it is
replaced with fixtures here. The live check lives in ``web_live_test.py``.
"""
import json
import os
import unittest
from contextlib import contextmanager
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from tool_system import search_backend, web_fetch


@contextmanager
def env(**values):
    """Temporarily set (or with None unset) environment variables."""
    old = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _Response:
    def __init__(self, payload, headers=None):
        self.payload = payload
        self.headers = headers or {}

    def read(self, _n=-1):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _open_returning(routes):
    """Fake _open: routes maps host to bytes, a dict payload or an exception."""
    calls = []

    def fake_open(req, timeout, host):
        calls.append((req.full_url, timeout, host))
        route = routes[host]
        if isinstance(route, Exception):
            raise route
        if isinstance(route, dict):
            route = json.dumps(route).encode()
        return _Response(route)

    fake_open.calls = calls
    return fake_open


def _payload(*urls):
    return {"results": [
        {"title": "Title %d" % i, "url": url, "content": "Snippet %d" % i}
        for i, url in enumerate(urls)
    ]}


class TestTimeRange(unittest.TestCase):
    def test_cues(self):
        with env(REBAR_SEARCH_TIME_RANGE=None):
            cases = {
                "latest rust release": "month",
                "today's weather in montevideo": "day",
                "news about the euro": "month",
                "this year in football": "year",
                "who won the 2022 world cup": None,
                "capital of france": None,
            }
            for query, expected in cases.items():
                self.assertEqual(
                    search_backend.infer_time_range(query), expected, query)

    def test_override(self):
        with env(REBAR_SEARCH_TIME_RANGE="day"):
            self.assertEqual(
                search_backend.infer_time_range("capital of france"), "day")
        with env(REBAR_SEARCH_TIME_RANGE=""):
            self.assertIsNone(
                search_backend.infer_time_range("latest rust release"))


class TestBackendUrls(unittest.TestCase):
    def test_default_chain_is_searxng_then_freesearch(self):
        with env(REBAR_SEARCH_URLS=None, REBAR_SEARX_URL=None,
                 REBAR_FREESEARCH_URL=None):
            self.assertEqual(search_backend.backend_urls(), [
                "http://localhost:8888",
                "http://127.0.0.1:8899/searxng",
            ])

    def test_explicit_list_wins_and_deduplicates(self):
        with env(REBAR_SEARCH_URLS="http://a:1/, http://b:2,http://a:1"):
            self.assertEqual(search_backend.backend_urls(),
                             ["http://a:1", "http://b:2"])

    def test_legacy_searx_url_stays_first(self):
        with env(REBAR_SEARCH_URLS=None, REBAR_SEARX_URL="http://old:7"):
            self.assertEqual(search_backend.backend_urls()[0], "http://old:7")


class TestSearch(unittest.TestCase):
    def test_failover_to_second_backend(self):
        routes = {
            "first": OSError("connection refused"),
            "second": _payload("https://example.org/a", "https://example.org/b"),
        }
        with env(REBAR_SEARCH_URLS="http://first:1,http://second:2"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(routes)) as opener:
                data = search_backend.search("capital of france")
        self.assertEqual(len(data["results"]), 2)
        self.assertEqual(data["_backend"], "second:2")
        self.assertEqual([call[2] for call in opener.calls],
                         ["first", "second"])

    def test_empty_backend_does_not_win(self):
        routes = {
            "first": {"results": [], "unresponsive_engines": [["x", "timeout"]]},
            "second": _payload("https://example.org/a"),
        }
        with env(REBAR_SEARCH_URLS="http://first:1,http://second:2"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(routes)):
                data = search_backend.search("q")
        self.assertEqual([r["url"] for r in data["results"]],
                         ["https://example.org/a"])

    def test_all_empty_returns_the_last_explanation(self):
        routes = {
            "first": {"results": []},
            "second": {"results": [],
                       "unresponsive_engines": [["brave", "429"]]},
        }
        with env(REBAR_SEARCH_URLS="http://first:1,http://second:2"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(routes)):
                data = search_backend.search("q")
        self.assertEqual(data["results"], [])
        self.assertEqual(data["unresponsive_engines"], [["brave", "429"]])

    def test_all_failed_raises_with_causes(self):
        routes = {"first": OSError("refused"), "second": ValueError("bad")}
        with env(REBAR_SEARCH_URLS="http://first:1,http://second:2"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(routes)):
                with self.assertRaises(RuntimeError) as ctx:
                    search_backend.search("q")
        self.assertIn("refused", str(ctx.exception))

    def test_language_and_time_range_are_forwarded(self):
        routes = {"host": _payload("https://example.org/a")}
        with env(REBAR_SEARCH_URLS="http://host:9", REBAR_SEARX_LANG="en"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(routes)) as opener:
                search_backend.search("latest rust", time_range="month")
        query = parse_qs(urlsplit(opener.calls[0][0]).query)
        self.assertEqual(query["q"], ["latest rust"])
        self.assertEqual(query["time_range"], ["month"])
        self.assertEqual(query["language"], ["en"])
        self.assertEqual(query["format"], ["json"])

    def test_extract_reads_content_and_fails_closed(self):
        routes = {"127.0.0.1": {"content": "# Page\n\ntext"}}
        with env(REBAR_EXTRACT_URL="http://127.0.0.1:8899"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(routes)):
                self.assertEqual(search_backend.extract(
                    "https://example.org/page"), "# Page\n\ntext")
        with env(REBAR_EXTRACT_URL="http://127.0.0.1:8899"):
            with mock.patch.object(search_backend, "_open",
                                   _open_returning(
                                       {"127.0.0.1": OSError("down")})):
                with self.assertRaises(OSError):
                    search_backend.extract("https://example.org/page")
        self.assertEqual(search_backend.extract("not-a-url"), "")


class TestCallers(unittest.TestCase):
    def test_web_fetch_delegates_to_the_chain(self):
        fixture = {"results": [{"title": "t", "url": "https://e.org",
                                "content": "c"}]}
        with mock.patch.object(search_backend, "search",
                               return_value=fixture) as search:
            self.assertIs(web_fetch._fetch("q"), fixture)
        search.assert_called_once()

    def test_web_fetch_uses_extract_when_page_text_is_thin(self):
        web_fetch._PAGE_CACHE.clear()
        thin = "<html><body><script>x</script><p>hi</p></body></html>"
        rich = ("A long readable page. " * 40).strip()
        with mock.patch.object(web_fetch, "_fetch_page", return_value=thin):
            with mock.patch.object(search_backend, "extract",
                                   return_value=rich):
                text = web_fetch._page_text(
                    {"url": "https://example.org/a", "snippet": "s"})
        self.assertEqual(text, rich)

    def test_web_fetch_keeps_the_snippet_when_extract_fails(self):
        web_fetch._PAGE_CACHE.clear()
        with mock.patch.object(web_fetch, "_fetch_page",
                               side_effect=OSError("blocked")):
            with mock.patch.object(search_backend, "extract") as extract:
                text = web_fetch._page_text(
                    {"url": "https://example.org/b", "snippet": "snippet"})
        self.assertEqual(text, "snippet")
        extract.assert_not_called()

    def test_web_fetch_rejects_a_binary_page_body(self):
        response = _Response(b"%PDF-1.4 binary", {
            "Content-Type": "application/pdf"})
        with mock.patch.object(web_fetch.net_guard, "open_url",
                               return_value=response):
            self.assertEqual(
                web_fetch._fetch_page("https://example.org/paper.pdf"), "")

    def test_markdown_url_keeps_balanced_parentheses(self):
        self.assertEqual(web_fetch._md_url("https://e.org/Bash_(Unix_shell)"),
                         "https://e.org/Bash_(Unix_shell)")
        self.assertIn("%28", web_fetch._md_url("https://e.org/Bash_(Unix_shell"))


if __name__ == "__main__":
    unittest.main()
