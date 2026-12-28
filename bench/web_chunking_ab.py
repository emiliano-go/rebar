#!/usr/bin/env python3
"""A/B measure DOM chunking against the legacy page cleaner.

The corpus is self-contained (no network): each page has the same target
fact inside a clean main region plus navigation, cookie banner and footer
noise.  The script reports target retention, boilerplate leakage and text
size for the legacy tag stripper vs betterhtmlchunking, and for the two
web_fetch evidence paths.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tool_system"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from organ import web_research  # noqa: E402
from tool_system import web_fetch  # noqa: E402

FILLER = ("This background paragraph explains the document context and contains "
          "enough words for the reader to keep the main region. ") * 2
PAGES = [
    ("capital", "What is the capital of France?",
     "The capital of France is Paris.", "Paris"),
    ("table", "Who won the 2024 race?",
     None, "Team A"),
    ("code", "How do I install rebar?",
     "Install rebar with pip install rebar.", "pip install rebar"),
    ("history", "Which treaty ended the war in 1919?",
     "The Treaty of Versailles ended the war in 1919.", "Versailles"),
    ("bio", "Who wrote the 1818 novel Frankenstein?",
     "Mary Shelley wrote the 1818 novel Frankenstein.", "Mary Shelley"),
]


def page_html(content, table=False, code=False):
    main = f"<main><h1>Reference article</h1><p>{FILLER}</p>"
    if table:
        main += ("<table><tr><th>Year</th><th>Winner</th></tr>"
                 "<tr><td>2024</td><td>Team A</td></tr></table>")
    elif code:
        main += "<pre>pip install rebar</pre>"
    else:
        main += f"<p>{content}</p>"
    main += "</main>"
    return (f"<html><body><nav>Navigation menu Home About Contact</nav>"
            f"<div class='cookie'>Accept all cookies. Privacy policy.</div>"
            f"{main}<footer>Footer links and all rights reserved.</footer>"
            f"<script>tracking()</script></body></html>")


def rows():
    return [(name, query, target, marker) for name, query, target, marker in PAGES]


def measure_research():
    out = {}
    for mode in ("legacy", "chunked"):
        old_env = os.environ.get("REBAR_WEB_BHC_TEXT")
        os.environ["REBAR_WEB_BHC_TEXT"] = "0" if mode == "legacy" else "1"
        try:
            hits = leaks = chars = 0
            for name, query, target, marker in PAGES:
                html = page_html(target, table=name == "table",
                                 code=name == "code")
                text = web_research.clean_html_to_text(html)
                chars += len(text)
                hits += 1 if marker in text else 0
                leaks += 1 if any(x in text for x in (
                    "Navigation menu", "Accept all cookies", "Footer links")) else 0
            out[mode] = {"target_retention": hits / len(PAGES),
                         "boilerplate_leak_rate": leaks / len(PAGES),
                         "avg_chars": round(chars / len(PAGES), 1)}
        finally:
            if old_env is None:
                os.environ.pop("REBAR_WEB_BHC_TEXT", None)
            else:
                os.environ["REBAR_WEB_BHC_TEXT"] = old_env
    return out


def measure_fetch():
    out = {}
    old_fetch = web_fetch._fetch_page
    old_chunk = web_fetch._page_chunk_records
    old_enabled = web_fetch._page_fetch_enabled
    old_cache = web_fetch._PAGE_CACHE.copy()
    old_chunks = web_fetch._PAGE_CHUNKS.copy()
    pages = {}
    for name, query, target, marker in PAGES:
        pages[name] = (page_html(target, table=name == "table",
                                 code=name == "code"), query, marker)
    try:
        web_fetch._fetch_page = lambda url: pages[url.rsplit("/", 1)[-1]][0]
        web_fetch._page_fetch_enabled = lambda: True
        for mode in ("legacy", "chunked"):
            web_fetch._page_chunk_records = (
                (lambda html, max_length=None: []) if mode == "legacy"
                else old_chunk)
            web_fetch._PAGE_CACHE.clear()
            web_fetch._PAGE_CHUNKS.clear()
            hits = leaks = units_n = chars = 0
            for name, (html, query, marker) in pages.items():
                row = {"url": "https://example.org/" + name,
                       "title": "Reference article"}
                units = web_fetch._row_units_for_query(row, query)
                text = " ".join(t for _k, t in units)
                chars += len(text)
                units_n += len(units)
                hits += 1 if marker in text else 0
                leaks += 1 if any(x in text for x in (
                    "Navigation menu", "Accept all cookies", "Footer links")) else 0
            out[mode] = {"target_retention": hits / len(pages),
                         "boilerplate_leak_rate": leaks / len(pages),
                         "avg_units": round(units_n / len(pages), 2),
                         "avg_chars": round(chars / len(pages), 1)}
    finally:
        web_fetch._fetch_page = old_fetch
        web_fetch._page_chunk_records = old_chunk
        web_fetch._page_fetch_enabled = old_enabled
        web_fetch._PAGE_CACHE.clear()
        web_fetch._PAGE_CACHE.update(old_cache)
        web_fetch._PAGE_CHUNKS.clear()
        web_fetch._PAGE_CHUNKS.update(old_chunks)
    return out


def main():
    result = {"research_cleaner": measure_research(),
              "web_fetch_selection": measure_fetch()}
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
