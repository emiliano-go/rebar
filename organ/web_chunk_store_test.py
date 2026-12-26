#!/usr/bin/env python3
"""Unit tests for organ/web_chunk_store.py and its wiring."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from organ.web_chunk_store import (  # noqa: E402
    ChildChunk,
    PageChunkStore,
    build_page_children,
    expand_node,
    read_node,
)
from organ.web_ircot import ExtractiveQAReader  # noqa: E402
from organ.web_reasoning import Passage, _page_passages  # noqa: E402

HTML = """<html><body>
<h1>Alpha Systems</h1>
<p>Alpha Systems was founded in 1992 in Ohio. It builds industrial robots
for warehouses across the Midwest region of the United States.</p>
<table>
  <tr><th>Year</th><th>CEO</th></tr>
  <tr><td>2024</td><td>John Roe</td></tr>
</table>
<dl><dt>HQ</dt><dd>Belgium (Mechelen, Belgium)</dd></dl>
</body></html>"""

URL = "https://example.org/alpha"
TITLE = "Alpha Systems - About"

fails = 0


def check(name: str, ok: bool) -> None:
    global fails
    if ok:
        print("PASS %s" % name)
    else:
        fails += 1
        print("FAIL %s" % name)


def test_build_page_children() -> None:
    children = build_page_children(HTML, URL, TITLE)
    kinds = {c.kind for c in children}
    check("title child", any(c.kind == "title" and c.text == TITLE
                             for c in children))
    prose = [c for c in children if c.kind == "prose"]
    founded = [c for c in prose if "founded in 1992" in c.text]
    check("prose child present", bool(founded))
    check("prose parent context",
          founded and "industrial robots" in founded[0].parent_text)
    check("prose paths", all(c.path.startswith("page/") for c in prose))
    check("table child", any(c.kind == "table" and "John Roe" in c.text
                             for c in children))
    check("dd child", any(c.kind == "dd" and "Mechelen" in c.text
                          for c in children))
    check("kinds", {"prose", "table", "dd", "title"} <= kinds)
    check("dedup by path", len({c.path for c in children}) == len(children))


def test_node_helpers() -> None:
    children = build_page_children(HTML, URL, TITLE)
    target = next(c for c in children if c.kind == "prose"
                  and "founded in 1992" in c.text)
    check("read_node", read_node(children, target.path) == target.text)
    check("expand_node",
          expand_node(children, target.path) == target.parent_text)
    store = PageChunkStore(URL, TITLE).build(HTML)
    check("store read", store.read(target.path) == target.text)
    check("store expand", store.expand(target.path) == target.parent_text)
    check("store kind", store.kind("page/title") == "title")


def test_page_passages_children() -> None:
    hit = {"url": URL, "title": TITLE, "snippet": ""}
    passages = _page_passages(hit, hop=1, rank=0,
                              fetch_fn=lambda url, t: HTML, timeout_s=1.0)
    check("children returned", bool(passages))
    check("prose passage parent",
          any(p.kind == "prose" and "founded in 1992" in p.text
              and "industrial robots" in p.parent_text for p in passages))
    check("table passage",
          any(p.kind == "table" and "John Roe" in p.text
              for p in passages))
    check("dd passage",
          any(p.kind == "dd" and "Mechelen" in p.text for p in passages))
    check("title passage",
          any(p.kind == "title" and p.text == TITLE for p in passages))
    check("snippet mode unchanged", _page_passages(
        {"url": URL, "title": TITLE, "snippet": "Alpha builds robots today."},
        hop=1, rank=0, fetch_fn=None, timeout_s=1.0)[0].parent_text == "")


def test_qa_contexts_use_parent() -> None:
    reader = ExtractiveQAReader()
    p = Passage(text="It builds industrial robots.",
                url=URL, title=TITLE, hop=1, rank=0,
                parent_text="Alpha Systems was founded in 1992 in Ohio. "
                            "It builds industrial robots for warehouses.",
                kind="prose")
    contexts = reader._contexts([p])
    check("qa context is child",
          contexts and contexts[0][0] == "It builds industrial robots.")
    check("parent stays attached", p.parent_text.startswith("Alpha Systems"))
    titles = [Passage(text="T%d" % i, url=URL, title=TITLE, hop=1, rank=i,
                      kind="title") for i in range(4)]
    tcontexts = reader._contexts(titles)
    n_title_ctx = sum(1 for c, p in tcontexts if p.kind == "title")
    check("qa excludes non-prose", n_title_ctx == 0)


def main() -> int:
    test_build_page_children()
    test_node_helpers()
    test_page_passages_children()
    test_qa_contexts_use_parent()
    print("WEB-CHUNK-STORE-TESTS %s fails=%d" % (
        "PASS" if fails == 0 else "FAIL", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
