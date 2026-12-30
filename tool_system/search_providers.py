"""Provider abstraction for web search.

Search is a capability, not a particular service.  A provider translates a
query into the normalized SearXNG-shaped mapping used by every Rebar web path::

    {"query": str, "results": [{"title", "url", "content"}],
     "unresponsive_engines": [[name, reason], ...]}

Callers ask a :class:`SearchChain`; they do not know whether the answer came
from a local SearXNG, FreeSearch, Brave, Tavily, or a provider registered by a
deployment.  A provider owns only transport and response normalization; the
chain owns ordering, empty-answer fallback, and error reporting.
"""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

_LOG = logging.getLogger(__name__)

UA = "rebar-model/1.0 (local research engine)"
MAX_BYTES = 512 * 1024

# A transport has the shape of search_backend._open:
#     (request, timeout, allowed_host) -> context manager with .read(n)
Transport = Callable[[urllib.request.Request, float, str], Any]


@dataclass(frozen=True)
class SearchCapabilities:
    """What a provider understands; callers can negotiate before asking."""

    supports_language: bool = True
    supports_time_range: bool = True
    requires_api_key: bool = False
    formats: tuple[str, ...] = ("json",)


class SearchProvider(ABC):
    """One search service behind the common normalized result shape."""

    name: str = "provider"
    capabilities: SearchCapabilities = SearchCapabilities()

    @abstractmethod
    def search(self, query: str, *, language: str | None = None,
               time_range: str | None = None, timeout: float = 8.0) -> dict:
        """Return normalized results; raise on an unavailable provider."""


class SearxProvider(SearchProvider):
    """Any SearXNG-compatible JSON endpoint, including FreeSearch."""

    capabilities = SearchCapabilities()

    def __init__(self, base_url: str, *, name: str | None = None,
                 transport: Transport | None = None, user_agent: str = UA,
                 max_bytes: int = MAX_BYTES):
        if not base_url:
            raise ValueError("SearxProvider needs a base URL")
        if transport is None:
            raise ValueError("SearxProvider needs a guarded transport")
        self.base_url = base_url.rstrip("/")
        self.name = name or self.base_url
        self.transport = transport
        self.user_agent = user_agent
        self.max_bytes = max_bytes

    def _endpoint(self) -> str:
        if self.base_url.endswith("/search"):
            return self.base_url
        return self.base_url + "/search"

    def search(self, query: str, *, language: str | None = None,
               time_range: str | None = None, timeout: float = 8.0) -> dict:
        params: dict[str, str] = {"q": query, "format": "json"}
        if language:
            params["language"] = language
        if time_range:
            params["time_range"] = str(time_range)
        url = self._endpoint() + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        with self.transport(req, timeout, host) as response:
            raw = response.read(self.max_bytes)
        data = json.loads(raw.decode("utf-8", "replace"))
        if not isinstance(data, dict):
            raise ValueError("provider returned %s, not an object"
                             % type(data).__name__)
        data.setdefault("results", [])
        data.setdefault("unresponsive_engines", [])
        data["_backend"] = self.name
        return data


class BraveProvider(SearchProvider):
    """Brave Search API (official API key, not the scraping engine)."""

    name = "brave"
    capabilities = SearchCapabilities(requires_api_key=True)

    def __init__(self, api_key: str, *, transport: Transport | None = None,
                 base_url: str = "https://api.search.brave.com/res/v1/web/search",
                 results_per_page: int = 10, user_agent: str = UA,
                 max_bytes: int = MAX_BYTES):
        if not api_key:
            raise ValueError("BraveProvider needs an API key")
        if transport is None:
            raise ValueError("BraveProvider needs a guarded transport")
        self.api_key = api_key
        self.transport = transport
        self.base_url = base_url
        self.results_per_page = results_per_page
        self.user_agent = user_agent
        self.max_bytes = max_bytes

    def search(self, query: str, *, language: str | None = None,
               time_range: str | None = None, timeout: float = 8.0) -> dict:
        params: dict[str, str | int] = {
            "q": query,
            "count": max(1, min(int(self.results_per_page), 20)),
        }
        url = self.base_url + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
            "User-Agent": self.user_agent,
        })
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        with self.transport(req, timeout, host) as response:
            raw = response.read(self.max_bytes)
        payload = json.loads(raw.decode("utf-8", "replace"))
        web = payload.get("web") if isinstance(payload, dict) else {}
        items = web.get("results") if isinstance(web, dict) else []
        results = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": (item.get("description")
                            or item.get("snippet") or ""),
            })
        return {"query": query, "results": results, "_backend": self.name,
                "unresponsive_engines": []}


class TavilyProvider(SearchProvider):
    """Tavily search API (an LLM-oriented provider with its own schema)."""

    name = "tavily"
    capabilities = SearchCapabilities(requires_api_key=True,
                                      supports_time_range=False)

    def __init__(self, api_key: str, *, transport: Transport | None = None,
                 base_url: str = "https://api.tavily.com/search",
                 max_results: int = 10, user_agent: str = UA,
                 max_bytes: int = MAX_BYTES):
        if not api_key:
            raise ValueError("TavilyProvider needs an API key")
        if transport is None:
            raise ValueError("TavilyProvider needs a guarded transport")
        self.api_key = api_key
        self.transport = transport
        self.base_url = base_url
        self.max_results = max_results
        self.user_agent = user_agent
        self.max_bytes = max_bytes

    def search(self, query: str, *, language: str | None = None,
               time_range: str | None = None, timeout: float = 8.0) -> dict:
        body = json.dumps({
            "api_key": self.api_key,
            "query": query,
            "max_results": max(1, min(int(self.max_results), 20)),
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base_url, data=body,
            headers={"Accept": "application/json",
                     "Content-Type": "application/json",
                     "User-Agent": self.user_agent},
            method="POST")
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        with self.transport(req, timeout, host) as response:
            raw = response.read(self.max_bytes)
        payload = json.loads(raw.decode("utf-8", "replace"))
        items = payload.get("results") if isinstance(payload, dict) else []
        results = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content") or item.get("snippet") or "",
            })
        return {"query": query, "results": results, "_backend": self.name,
                "unresponsive_engines": []}


class SearchChain:
    """Ordered providers with empty-answer fallback and error collection."""

    def __init__(self, providers: Sequence[SearchProvider]):
        self.providers = list(providers)

    def search(self, query: str, *, language: str | None = None,
               time_range: str | None = None,
               timeout: float | None = None) -> dict:
        q = (query or "").strip()
        if not q:
            return {"query": q, "results": [], "_backend": "none"}
        if timeout is None:
            timeout = 8.0
        last: dict | None = None
        errors: list[str] = []
        for provider in self.providers:
            try:
                data = provider.search(
                    q, language=language, time_range=time_range,
                    timeout=timeout)
            except Exception as exc:
                _LOG.error("search provider %s failed: %r", provider.name, exc)
                errors.append("%s: %s" % (
                    provider.name, str(exc) or exc.__class__.__name__))
                continue
            if not isinstance(data, dict):
                errors.append("%s: returned %s, not an object" % (
                    provider.name, type(data).__name__))
                continue
            data.setdefault("results", [])
            data.setdefault("unresponsive_engines", [])
            data["_backend"] = provider.name
            last = data
            if data["results"]:
                return data
        if last is not None:
            return last
        raise RuntimeError("no search backend answered (%s)"
                           % "; ".join(errors[:3]))
