"""Small disk cache for web search and page-fetch observations.

Web results drift between runs, which makes a 200-row benchmark hard to
compare.  The benchmark harness can set REBAR_WEB_CACHE_DIR to freeze the
search and fetch observations once and then replay them deterministically.
The cache is opt-in; production callers that do not set the environment
variable keep their normal live behaviour.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, List


def _key(*parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class WebCache:
    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "WebCache | None":
        directory = os.environ.get("REBAR_WEB_CACHE_DIR", "").strip()
        if not directory:
            return None
        return cls(directory)

    def _path(self, kind: str, key: str) -> Path:
        return self.directory / kind / (key + ".json")

    def _read(self, kind: str, key: str) -> Any:
        path = self._path(kind, key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))      # a corrupt entry raises

    def _write(self, kind: str, key: str, value: Any) -> None:
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def search(self, query: str, snippets: bool, timeout_s: float,
               fn: Callable[[], List[dict]]) -> List[dict]:
        key = _key("search", query, bool(snippets), round(float(timeout_s), 3))
        cached = self._read("search", key)
        if cached is not None:
            return cached
        value = list(fn() or [])
        self._write("search", key, value)
        return value

    def fetch(self, url: str, timeout_s: float,
              fn: Callable[[], str]) -> str:
        key = _key("fetch", url, round(float(timeout_s), 3))
        cached = self._read("fetch", key)
        if cached is not None:
            return str(cached)
        value = fn()
        self._write("fetch", key, value)
        return value


def frozen(kind: str, parts: tuple, fn: Callable[[], Any]) -> Any:
    """`fn()`, or what it returned before when REBAR_WEB_CACHE_DIR is set. A failure is not kept."""
    cache = WebCache.from_env()
    if cache is None:
        return fn()
    key = _key(kind, *parts)
    kept = cache._read(kind, key)
    if kept is None:
        kept = fn()
        cache._write(kind, key, kept)
    return kept


__all__ = ["WebCache", "frozen"]
