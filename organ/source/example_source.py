"""A small read-only folder source that speaks rebar.source/v1. A reference for integrators.

It serves three tools: a catalogue of one folder, a search over its text files, and a read
of one file. It never writes, it never follows symbolic links, and every locator must stay
inside its root. Files it cannot search are listed in the scope as skipped, with a reason.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from organ.source.conformance import Probe, SourceSpec
from organ.source.contract import SourceError, ToolDeclaration

TOOL_CATALOGUE = "folder_catalogue"
TOOL_SEARCH = "folder_search"
TOOL_READ = "folder_read"
SEARCHABLE_SUFFIXES = (".md", ".txt", ".csv", ".json")
MAX_FILE_BYTES = 1_000_000
PAGE_SIZE = 5
SNIPPET_CHARS = 200
EPOCH = "1970-01-01T00:00:00+00:00"


@dataclass(frozen=True)
class _Doc:
    rel: str
    digest: str
    text: str
    size: int
    mtime: float
    mtime_ns: int


def declarations() -> tuple[ToolDeclaration, ...]:
    """The declarations for the three tools. Search is level 3, read is level 1."""
    return (
        ToolDeclaration(name=TOOL_CATALOGUE, operation="catalogue", access="read", level=3,
                        guarantees=("sources", "total", "truncated", "cursor", "scope")),
        ToolDeclaration(name=TOOL_SEARCH, operation="search", access="read", level=3,
                        guarantees=("hits", "total", "truncated", "cursor", "scope")),
        ToolDeclaration(name=TOOL_READ, operation="read", access="read", level=1,
                        guarantees=("locator", "digest", "content")),
    )


def _only(arguments: Mapping[str, Any], allowed: set[str], required: set[str]) -> None:
    unknown = set(arguments) - allowed
    if unknown:
        raise SourceError("bad_arguments", f"unknown arguments {sorted(unknown)}")
    missing = required - set(arguments)
    if missing:
        raise SourceError("bad_arguments", f"missing arguments {sorted(missing)}")


def _text_arg(arguments: Mapping[str, Any], name: str) -> str:
    value = arguments[name]
    if not isinstance(value, str) or not value.strip():
        raise SourceError("bad_arguments", f"{name} must be a non-empty string")
    return value


def _iso(seconds: float) -> str:
    return _dt.datetime.fromtimestamp(seconds, tz=_dt.timezone.utc).isoformat()


class FolderSource:
    """Read-only view of one folder. `call(tool, arguments)` is the transport."""

    def __init__(self, root: Path, max_file_bytes: int = MAX_FILE_BYTES) -> None:
        resolved = Path(root).resolve()
        if not resolved.is_dir():
            raise SourceError("bad_root", f"{root} is not a directory")
        self._root = resolved
        self._max = max_file_bytes

    def call(self, tool: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if tool == TOOL_CATALOGUE:
            _only(arguments, set(), set())  # one page, one source: no scope or cursor
            return self._catalogue()
        if tool == TOOL_SEARCH:
            _only(arguments, {"query", "mode", "cursor"}, {"query"})
            return self._search(arguments)
        if tool == TOOL_READ:
            _only(arguments, {"locator"}, {"locator"})
            return self._read(_text_arg(arguments, "locator"))
        raise SourceError("unknown_tool", f"no tool {tool!r}")

    def _docs(self) -> tuple[list[_Doc], dict[str, str]]:
        """Searchable files in sorted order, and the files skipped with their reasons."""
        docs: list[_Doc] = []
        skipped: dict[str, str] = {}
        for path in sorted(self._root.rglob("*")):
            rel = path.relative_to(self._root).as_posix()
            if path.is_symlink():
                skipped[rel] = "symlink"
            elif not path.is_file():
                continue
            elif path.suffix.lower() not in SEARCHABLE_SUFFIXES:
                skipped[rel] = "unsupported_type"
            else:
                stat = path.stat()
                if stat.st_size > self._max:
                    skipped[rel] = "too_large"
                    continue
                raw = path.read_bytes()
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    skipped[rel] = "not_utf8"
                    continue
                digest = "sha256:" + hashlib.sha256(raw).hexdigest()
                docs.append(_Doc(rel, digest, text, stat.st_size, stat.st_mtime,
                                 stat.st_mtime_ns))
        return docs, skipped

    def _freshness(self, docs: list[_Doc]) -> str:
        return _iso(max(d.mtime for d in docs)) if docs else EPOCH

    def _scope(self, docs: list[_Doc], skipped: dict[str, str]) -> dict[str, Any]:
        return {"searched": [self._root.name],
                "skipped": [{"locator": rel, "reason": reason}
                            for rel, reason in skipped.items()],
                "freshness": self._freshness(docs)}

    def _catalogue(self) -> dict[str, Any]:
        docs, skipped = self._docs()
        fresh = self._freshness(docs)
        source = {"id": self._root.name, "title": self._root.name,
                  "size": sum(d.size for d in docs), "freshness": fresh, "searchable": True}
        return {"sources": [source], "total": 1, "truncated": False, "cursor": None,
                "scope": self._scope(docs, skipped)}

    def _search(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = _text_arg(arguments, "query")
        mode = arguments.get("mode", "exact")
        if mode not in ("exact", "term"):
            raise SourceError("unsupported_mode", f"this source does not support {mode!r}")
        offset = _offset(arguments.get("cursor"))
        needles = [query.lower()] if mode == "exact" else query.lower().split()
        docs, skipped = self._docs()
        matches = [d for d in docs if _matches(d.text.lower(), mode, needles)]
        page = matches[offset:offset + PAGE_SIZE]
        end = offset + len(page)
        truncated = end < len(matches)
        hits = []
        for doc in page:
            line, snippet = _first_line(doc.text, needles)
            hits.append({"locator": doc.rel, "digest": doc.digest,
                         "snippet": snippet, "line": line})
        return {"hits": hits, "total": len(matches), "truncated": truncated,
                "cursor": f"offset:{end}" if truncated else None,
                "scope": self._scope(docs, skipped)}

    def _read(self, locator: str) -> dict[str, Any]:
        self._resolve(locator)
        docs, skipped = self._docs()
        for doc in docs:
            if doc.rel == locator:
                return {"locator": doc.rel, "digest": doc.digest, "content": doc.text,
                        "version": f"mtime_ns:{doc.mtime_ns}"}
        if locator in skipped:
            raise SourceError("not_readable", f"{locator} was skipped: {skipped[locator]}")
        raise SourceError("not_found", f"no file {locator!r}")

    def _resolve(self, locator: str) -> Path:
        """Return the path for a locator, or raise if it leaves the root."""
        if locator.startswith("/"):
            raise SourceError("outside_source", "locators are relative to the source root")
        candidate = (self._root / locator).resolve()
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            raise SourceError("outside_source", "locator leaves the source root") from exc
        return candidate


def _offset(cursor: object) -> int:
    if cursor is None:
        return 0
    if not isinstance(cursor, str) or not cursor.startswith("offset:"):
        raise SourceError("bad_cursor", "cursor was not issued by this source")
    digits = cursor[len("offset:"):]
    if not digits.isdigit():
        raise SourceError("bad_cursor", "cursor was not issued by this source")
    return int(digits)


def _matches(text: str, mode: str, needles: list[str]) -> bool:
    if not needles:
        return False
    if mode == "exact":
        return needles[0] in text
    return all(needle in text for needle in needles)


def _first_line(text: str, needles: list[str]) -> tuple[int | None, str]:
    for number, line in enumerate(text.splitlines(), start=1):
        lowered = line.lower()
        if any(needle in lowered for needle in needles):
            return number, line.strip()[:SNIPPET_CHARS]
    return None, ""


def make_spec(root: Path, exact_query: str, absent_query: str) -> SourceSpec:
    """A conformance spec for a folder: the kit probes it with a planted and an absent string."""
    source = FolderSource(root)
    probe = Probe(exact_query=exact_query, absent_query=absent_query)
    return SourceSpec(declarations=declarations(), call=source.call, probe=probe)
