"""One search entry point for every Rebar web path.

Search providers are pluggable (``search_providers.SearchProvider``): local
SearXNG/FreeSearch endpoints, API-backed services, or deployment-registered
providers all produce the same normalized result shape.  Callers in
``web_fetch``, ``web_research``, ``research_loop`` and the BFCL v4 adapter do
not depend on a particular search vendor.

Providers are tried in order and the first one with results wins: a blocked or
dead provider costs one timeout, not the whole lookup.  Nothing here invents a
result; an empty answer stays empty and the caller decides how to abstain.

Configuration (all optional)::

    REBAR_SEARCH_URLS      comma separated SearXNG-compatible bases, in order
    REBAR_SEARCH_PROVIDERS comma separated provider names, in order
                           (searxng, freesearch, brave/braveapi, tavily,
                           url:<base>, or a name added by register_provider)
                           When unset, the URL chain above is used.
    REBAR_FREESEARCH_URL   FreeSearch base (default http://127.0.0.1:8899)
    REBAR_SEARX_URL        legacy single SearXNG base (kept for old setups)
    REBAR_SEARX_LANG       language forwarded to the backend (default en)
    REBAR_SEARCH_TIMEOUT   seconds for one backend request (default 8)
    REBAR_SEARCH_TIME_RANGE  day|month|year forces recency; empty disables
    REBAR_BRAVE_API_KEY    Brave Search API key for the ``brave`` provider
    REBAR_TAVILY_API_KEY   Tavily API key for the ``tavily`` provider
    REBAR_EXTRACT_URL      FreeSearch base for /extract (default: the
                           FreeSearch backend in the chain)

Without configuration the chain is SearXNG on :8888, with FreeSearch on
:8899 behind it.
"""
from __future__ import annotations
from core_py.secret_call import searchable
from core_py.loud import fell_back as _fell_back

import json
import os
import re
import urllib.parse
import urllib.error
import urllib.request
from typing import Any, Callable

try:  # imported as tool_system.search_backend
    from . import net_guard
    from . import search_providers
except ImportError:  # imported flat with tool_system/ on sys.path
    import net_guard
    import search_providers

UA = "rebar-model/1.0 (local research engine)"
MAX_BYTES = 512 * 1024
DEFAULT_FREESEARCH = "http://127.0.0.1:8899"
DEFAULT_SEARXNG = "http://localhost:8888"

_AUTO = object()

_PROVIDER_FACTORIES: dict[str, Callable[[Any], search_providers.SearchProvider]] = {}

# Recency is only narrowed when the question asks for it.  A year in a
# historical question ("2022 world cup") is a topic, not a freshness cue, so it
# is deliberately not matched here.
_DAY_CUE = re.compile(
    r"\b(?:today|right now|breaking|last 24 hours|last twenty four hours)\b",
    re.I)
_MONTH_CUE = re.compile(
    r"\b(?:latest|most recent|recent|recently|news|headlines|this week|"
    r"last week|this month|last month)\b",
    re.I)
_YEAR_CUE = re.compile(r"\b(?:this year|year to date|ytd)\b", re.I)


def infer_time_range(query: str) -> str | None:
    """Recency window the question asks for, or None.

    ``REBAR_SEARCH_TIME_RANGE`` overrides the inference: a non-empty value is
    used verbatim (``day``/``month``/``year``), and an explicitly empty value
    disables narrowing for every query.
    """
    override = os.environ.get("REBAR_SEARCH_TIME_RANGE")
    if override is not None:
        value = override.strip().lower()
        return value if value in ("day", "month", "year") else None
    q = query or ""
    if _DAY_CUE.search(q):
        return "day"
    if _MONTH_CUE.search(q):
        return "month"
    if _YEAR_CUE.search(q):
        return "year"
    return None


def backend_urls() -> list[str]:
    """Search bases to try, in order, without duplicates."""
    raw = (os.environ.get("REBAR_SEARCH_URLS") or "").strip()
    if raw:
        urls = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        urls = []
        legacy = (os.environ.get("REBAR_SEARX_URL") or "").strip()
        if legacy:
            urls.append(legacy)
        free = (os.environ.get("REBAR_FREESEARCH_URL")
                or DEFAULT_FREESEARCH).strip()
        urls.append(DEFAULT_SEARXNG)
        urls.append(free.rstrip("/") + "/searxng")
    out: list[str] = []
    for url in urls:
        url = url.rstrip("/")
        if url and url not in out:
            out.append(url)
    return out


def backend_label(base: str) -> str:
    """Short stable name for reports: freesearch, searxng or host:port."""
    parts = urllib.parse.urlsplit(base)
    free = urllib.parse.urlsplit(
        os.environ.get("REBAR_FREESEARCH_URL") or DEFAULT_FREESEARCH)
    if (parts.hostname, parts.port) == (free.hostname, free.port):
        return "freesearch"
    searx = urllib.parse.urlsplit(DEFAULT_SEARXNG)
    if (parts.hostname, parts.port) == (searx.hostname, searx.port):
        return "searxng"
    return parts.netloc or base


def register_provider(name: str,
                      factory: Callable[[Any], search_providers.SearchProvider]) -> None:
    """Register an added provider factory for ``REBAR_SEARCH_PROVIDERS``.

    The factory receives the guarded transport used by the built-in providers
    and returns a :class:`search_providers.SearchProvider`.
    """
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("provider name must not be empty")
    _PROVIDER_FACTORIES[key] = factory


def _provider_from_spec(spec: str, transport: Any) -> search_providers.SearchProvider:
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("empty search provider name")
    name, _, arg = raw.partition(":")
    key = name.strip().lower()
    if key in ("brave", "braveapi"):
        return search_providers.BraveProvider(
            (os.environ.get("REBAR_BRAVE_API_KEY") or "").strip(),
            transport=transport)
    if key == "tavily":
        return search_providers.TavilyProvider(
            (os.environ.get("REBAR_TAVILY_API_KEY") or "").strip(),
            transport=transport)
    if key == "freesearch":
        base = ((os.environ.get("REBAR_FREESEARCH_URL")
                 or DEFAULT_FREESEARCH).strip().rstrip("/") + "/searxng")
        return search_providers.SearxProvider(
            base, name=backend_label(base), transport=transport)
    if key == "searxng":
        base = (os.environ.get("REBAR_SEARX_URL")
                or DEFAULT_SEARXNG).strip().rstrip("/")
        return search_providers.SearxProvider(
            base, name=backend_label(base), transport=transport)
    if key == "url":
        base = arg.strip().rstrip("/")
        if not base:
            raise ValueError("url provider needs a base URL")
        return search_providers.SearxProvider(
            base, name=backend_label(base), transport=transport)
    factory = _PROVIDER_FACTORIES.get(key)
    if factory is not None:
        provider = factory(transport)
        if not hasattr(provider, "search") or not hasattr(provider, "name"):
            raise TypeError("provider factory %r did not return a provider"
                            % key)
        return provider
    raise ValueError("unknown search provider %r; configure one of "
                     "searxng, freesearch, brave, tavily, url:<base>, "
                     "or register_provider()" % key)


def build_providers(transport: Any = None) -> list[search_providers.SearchProvider]:
    """Providers for this call, in configured order."""
    transport = transport or _open
    raw = (os.environ.get("REBAR_SEARCH_PROVIDERS") or "").strip()
    if raw:
        specs = [part.strip() for part in raw.split(",") if part.strip()]
        if not specs:
            raise ValueError("REBAR_SEARCH_PROVIDERS has no provider names")
        return [_provider_from_spec(spec, transport) for spec in specs]
    return [
        search_providers.SearxProvider(
            base, name=backend_label(base), transport=transport)
        for base in backend_urls()
    ]


def _open(req, timeout: float, host: str):
    """Guarded open: exactly the configured backend host is allowed."""
    return net_guard.open_url(
        req, timeout=timeout,
        allow_address=lambda ip, name: name == host)


def _endpoint(base: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith("/search") else base + "/search"


def search(query: str, *, language: str | None = None,
           time_range: object = _AUTO, timeout: float | None = None) -> dict:
    """Query the configured provider chain and return normalized JSON.

    The returned mapping carries ``_backend`` with the name of the provider
    that answered.  A provider that answers with zero results does not win:
    the next one is tried, and if every provider is empty the last empty
    answer is returned (its ``unresponsive_engines`` still explains why).
    When no provider answers at all, ``RuntimeError`` carries each failure.
    """
    q = (query or "").strip()
    if not q:
        return {"query": q, "results": [], "_backend": "none"}
    if not searchable(q):
        raise ValueError("a query holds a secret: it is not sent")
    if time_range is _AUTO:
        time_range = infer_time_range(q)
    if timeout is None:
        try:
            timeout = float(os.environ.get("REBAR_SEARCH_TIMEOUT", "8"))
        except ValueError:
            timeout = 8.0
    lang = language
    if lang is None:
        lang = os.environ.get("REBAR_SEARX_LANG", "en").strip()
    from core_py.web_cache import frozen
    return frozen("chain", (q, lang, time_range), lambda: search_providers.SearchChain(
        build_providers()).search(q, language=lang, time_range=time_range, timeout=timeout))


def extract_base() -> str:
    """Base URL of the page-extraction service."""
    raw = (os.environ.get("REBAR_EXTRACT_URL") or "").strip()
    if raw:
        return raw.rstrip("/")
    for base in backend_urls():
        if backend_label(base) == "freesearch":
            parts = urllib.parse.urlsplit(base)
            return "%s://%s" % (parts.scheme, parts.netloc)
    return DEFAULT_FREESEARCH


def extract(url: str, *, timeout: float | None = None) -> str:
    """Clean Markdown of one page from the extraction service, or "".

    This is a fallback for a page that the caller already reached but could
    not read (JavaScript shell, boilerplate-only HTML).  The caller is
    responsible for the original URL passing ``net_guard``; this request
    only leaves for the configured local service.
    """
    target = (url or "").strip()
    if not target.startswith(("http://", "https://")):
        return ""
    base = extract_base()
    if timeout is None:
        try:
            timeout = float(os.environ.get("REBAR_EXTRACT_TIMEOUT", "10"))
        except ValueError:
            timeout = 10.0
    endpoint = base + "/extract?" + urllib.parse.urlencode({"url": target})
    try:
        req = urllib.request.Request(endpoint, headers={"User-Agent": UA})
        host = urllib.parse.urlsplit(base).hostname or ""
        with _open(req, timeout, host) as response:
            data = json.loads(response.read(MAX_BYTES).decode(
                "utf-8", "replace"))
        content = data.get("content") if isinstance(data, dict) else ""
        return (content or "").strip()
    except urllib.error.HTTPError as error:
        if error.code == 503:       # the extractor itself is not working
            raise
        return ""                   # it has nothing for this page
