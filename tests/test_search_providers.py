"""Offline tests for the search provider abstraction.

The provider layer is transport-agnostic; these tests use a guarded-transport
stub so no request leaves the machine.
"""
import json
import os
import unittest
from unittest import mock

from tool_system import search_backend
from tool_system.search_providers import (
    BraveProvider,
    SearchCapabilities,
    SearchChain,
    SearchProvider,
    TavilyProvider,
)


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def read(self, _n=-1):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _transport(payload, seen=None):
    def fake(req, timeout, host):
        if seen is not None:
            seen.append((req, timeout, host))
        return _Response(payload)
    return fake


class _Provider(SearchProvider):
    name = "fake"
    capabilities = SearchCapabilities()

    def __init__(self, name, payload=None, error=None):
        self.name = name
        self.payload = payload
        self.error = error

    def search(self, query, *, language=None, time_range=None, timeout=8.0):
        if self.error is not None:
            raise self.error
        if self.payload is not None:
            return dict(self.payload)
        return {"query": query, "results": []}


class TestSearchChain(unittest.TestCase):
    def test_first_non_empty_provider_wins(self):
        chain = SearchChain([
            _Provider("empty", {"results": []}),
            _Provider("winner", {"results": [{"url": "https://e.org"}]}),
            _Provider("later", {"results": [{"url": "https://later.org"}]}),
        ])
        data = chain.search("q")
        self.assertEqual(data["_backend"], "winner")
        self.assertEqual(data["results"][0]["url"], "https://e.org")

    def test_empty_answers_return_last_explanation(self):
        chain = SearchChain([
            _Provider("first", {"results": []}),
            _Provider("second", {
                "results": [],
                "unresponsive_engines": [["brave", "429"]],
            }),
        ])
        data = chain.search("q")
        self.assertEqual(data["results"], [])
        self.assertEqual(data["unresponsive_engines"], [["brave", "429"]])
        self.assertEqual(data["_backend"], "second")

    def test_all_fail_raises_with_provider_names(self):
        chain = SearchChain([
            _Provider("first", error=OSError("refused")),
            _Provider("second", error=ValueError("bad response")),
        ])
        with self.assertRaises(RuntimeError) as ctx:
            chain.search("q")
        self.assertIn("first: refused", str(ctx.exception))

    def test_empty_query_is_not_sent(self):
        chain = SearchChain([_Provider("p", {"results": [{"url": "u"}]})])
        self.assertEqual(chain.search("  ")["_backend"], "none")


class TestProviderAdapters(unittest.TestCase):
    def test_brave_normalizes_web_results(self):
        seen = []
        provider = BraveProvider(
            "key", transport=_transport({"web": {"results": [
                {"title": "T", "url": "https://e.org", "description": "D"}]}},
                seen))
        data = provider.search("q")
        self.assertEqual(data["results"][0]["content"], "D")
        self.assertEqual(data["_backend"], "brave")
        self.assertEqual(seen[0][2], "api.search.brave.com")

    def test_tavily_normalizes_results(self):
        seen = []
        provider = TavilyProvider(
            "key", transport=_transport({"results": [
                {"title": "T", "url": "https://e.org", "content": "C"}]},
                seen))
        data = provider.search("q")
        self.assertEqual(data["results"][0]["content"], "C")
        self.assertEqual(data["_backend"], "tavily")
        self.assertEqual(seen[0][2], "api.tavily.com")


class TestProviderConfiguration(unittest.TestCase):
    def test_provider_list_selects_brave_and_tavily(self):
        values = {
            "REBAR_SEARCH_PROVIDERS": "searxng,brave,tavily",
            "REBAR_BRAVE_API_KEY": "brave-key",
            "REBAR_TAVILY_API_KEY": "tavily-key",
        }
        with mock.patch.dict(os.environ, values, clear=False):
            providers = search_backend.build_providers(
                transport=_transport({"results": []}))
        self.assertEqual([p.name for p in providers],
                         ["searxng", "brave", "tavily"])
        self.assertIsInstance(providers[1], BraveProvider)
        self.assertIsInstance(providers[2], TavilyProvider)

    def test_registered_provider_can_answer_search(self):
        class Added(SearchProvider):
            name = "added"
            capabilities = SearchCapabilities()

            def search(self, query, *, language=None, time_range=None,
                       timeout=8.0):
                return {"query": query,
                        "results": [{"url": "https://added.example"}]}

        search_backend.register_provider(
            "added-test", lambda _transport: Added())
        try:
            with mock.patch.dict(
                    os.environ, {"REBAR_SEARCH_PROVIDERS": "added-test"},
                    clear=False):
                data = search_backend.search("q")
        finally:
            search_backend._PROVIDER_FACTORIES.pop("added-test", None)
        self.assertEqual(data["_backend"], "added")
        self.assertEqual(data["results"][0]["url"], "https://added.example")


if __name__ == "__main__":
    unittest.main()
