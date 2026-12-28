"""Pluggable search backend for the web loop: one call, query -> rows.

    search(query, timeout) -> [{"url": str, "title": str, "snippet": str}, ...]   (best first)

The backend is chosen by REBAR_SEARCH_BACKEND:
  "default"  the configured SearXNG-compatible engines (tool_system/search_backend.py,
             REBAR_SEARCH_URLS / REBAR_FREESEARCH_URL / REBAR_SEARX_URL), fused by web_find
  "json"     any HTTP API: REBAR_SEARCH_JSON_URL with the placeholder {query} (URL-encoded),
             results read from the JSON key REBAR_SEARCH_JSON_RESULTS (default "results"),
             each item's url, title and content/snippet
Any other value, or a failing backend, raises. There is no silent fallback to another engine.
Only the query is sent to the backend; no user or session data is added to a request.
A new backend: subclass Backend, implement search(), and add it to BACKENDS.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Dict, List

from tool_system import search_backend


class Backend:
    name = "base"

    def search(self, query: str, timeout: float) -> List[Dict[str, str]]:  # pragma: no cover - interface
        raise NotImplementedError


class DefaultBackend(Backend):
    name = "default"

    def search(self, query: str, timeout: float) -> List[Dict[str, str]]:
        from organ import web_find

        diag: dict = {}
        rows = web_find.search_all([query], timeout, diag)
        return [{"url": r["url"], "title": r.get("title", ""), "snippet": r.get("snippet", "")} for r in rows]


class JsonBackend(Backend):
    name = "json"

    def __init__(self, template: str, results_key: str):
        if "{query}" not in template:
            raise ValueError("REBAR_SEARCH_JSON_URL must contain the placeholder {query}")
        self.template = template
        self.results_key = results_key

    def search(self, query: str, timeout: float) -> List[Dict[str, str]]:
        url = self.template.replace("{query}", urllib.parse.quote_plus(query))
        req = urllib.request.Request(url, headers={"User-Agent": search_backend.UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # loud: errors propagate
            data = json.loads(resp.read(search_backend.MAX_BYTES).decode("utf-8", "replace"))
        items = data.get(self.results_key) if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("search backend returned no %r list" % self.results_key)
        out = []
        for it in items:
            if not isinstance(it, dict) or not it.get("url"):
                continue
            out.append({"url": str(it["url"]), "title": str(it.get("title") or ""),
                        "snippet": str(it.get("content") or it.get("snippet") or "")})
        return out


BACKENDS = {"default": lambda: DefaultBackend(),
            "json": lambda: JsonBackend(os.environ.get("REBAR_SEARCH_JSON_URL", ""),
                                        os.environ.get("REBAR_SEARCH_JSON_RESULTS", "results"))}


def configured() -> Backend:
    name = os.environ.get("REBAR_SEARCH_BACKEND", "default").strip().lower()
    if name not in BACKENDS:
        raise ValueError("REBAR_SEARCH_BACKEND must be one of %s, got %r" % (sorted(BACKENDS), name))
    return BACKENDS[name]()


def search(query: str, timeout: float, backend: Backend | None = None) -> List[Dict[str, str]]:
    return (backend or configured()).search(query, timeout)
