"""Hierarchical parent/child chunk store for fetched web pages.

Children (single sentences, table rows, ``<dd>`` values, page titles) are the
retrieval units; each child carries its parent chunk text so the reader sees
the surrounding paragraph.  Node ids are filesystem-like paths:

    page/<chunk>/<sentence>        e.g. page/003/p/12
    page/extra/table/<i>
    page/extra/dd/<i>
    page/title

Why this exists: BFCL web evidence often lives in a table row or a ``<dd``
that sentence splitting drops (Inside Out 2 rows, Mechelen in a ``<dl``>), and
single sentences lose the context MiniLM needs.  Small chunks fix recall;
parent text fixes extraction; the previous fix (titles/tables only when QA
returned None) kept recall flat.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from organ.web_reasoning import (
    _CITATION_MARK_RE,
    _html_extra_lines,
    _readable_extra,
    _readable_sentence,
    norm_space,
    sentences,
)

def _roi_flag() -> int:
    try:
        from organ.web_roi import roi_flag
        return roi_flag()
    except Exception:
        return 0


MAX_PROSE = 40        # prose children per page (matches the old sentence cap)
MAX_TABLE = 12        # table-row children per page
MAX_DD = 8            # definition-value children per page
PARENT_CAP = 900      # max parent context characters kept on the child


@dataclass
class ChildChunk:
    """One small retrieval unit with its parent context."""

    text: str            # the child: a sentence, table row, or dd value
    parent_text: str     # paragraph/section context for the reader
    kind: str            # prose | table | dd | title
    url: str
    title: str
    path: str            # filesystem-like node id
    roi_path: str = ""   # coarse DOM region id (REBAR_WEB_ROI>=1)
    roi_text: str = ""   # coarse DOM region text
    roi_index: int = -1


def _page_chunks(html: str) -> List[str]:
    """DOM-aware chunks when betterhtmlchunking is available, else lines."""
    from organ import web_research

    chunks = web_research.clean_html_chunks(html)
    if chunks:
        return [norm_space(c) for c in chunks if norm_space(c)]
    # Legacy stream: the DOM text path is opt-in (REBAR_WEB_BHC_TEXT) or the
    # page has no DOM regions.  Missing functions raise; nothing is swallowed.
    text = web_research.clean_html_to_text(html)
    return [norm_space(line) for line in text.split("\n")
            if norm_space(line)]


def build_page_children(html: str, url: str, title: str,
                        max_children: int = 61) -> List[ChildChunk]:
    """Build child chunks for one fetched page.

    Prose children are the legacy sentence set: sentence-split the JOINED
    DOM-chunk text (cross-boundary sentences stay whole) with citation marks
    stripped, each carrying its containing chunk as parent context.  Table
    rows and ``<dd>`` values come from the raw HTML; the page title is a
    first-class child so title-only answers stay reachable.
    """
    children: List[ChildChunk] = []
    page_title = norm_space(title or "")
    if page_title:
        children.append(ChildChunk(
            text=page_title, parent_text=page_title, kind="title",
            url=url, title=page_title, path="page/title"))

    n_prose = 0
    chunks = _page_chunks(html)
    # Sentence-split the JOINED chunk text, not per-chunk: sentences that
    # span a chunk boundary come out whole (per-chunk splitting corrupted
    # "Espach was born in Trumbull, Connecticut ..." and the guard lost
    # row 4).  This reproduces the legacy sentence set exactly, including
    # citation-mark stripping, while each child keeps its parent chunk.
    joined = "\n".join(chunks)
    for si, sent in enumerate(sentences(joined)):
        sent = norm_space(_CITATION_MARK_RE.sub("", sent))
        if not _readable_sentence(sent):
            continue
        parent = ""
        head = sent[:60]
        parent_idx = 0
        for ci, chunk in enumerate(chunks):
            if head and head in chunk:
                parent = chunk[:PARENT_CAP]
                parent_idx = ci
                break
        if not parent:
            parent = sent
        children.append(ChildChunk(
            text=sent, parent_text=parent, kind="prose",
            url=url, title=page_title,
            path="page/%03d/p/%02d" % (parent_idx, si)))
        n_prose += 1
        if n_prose >= MAX_PROSE:
            break

    n_table = 0
    n_dd = 0
    for line in _html_extra_lines(html):
        line = norm_space(line)
        if not _readable_extra(line):
            continue
        if " | " in line:
            if n_table >= MAX_TABLE:
                continue
            n_table += 1
            kind = "table"
            path = "page/extra/table/%02d" % n_table
        else:
            if n_dd >= MAX_DD:
                continue
            n_dd += 1
            kind = "dd"
            path = "page/extra/dd/%02d" % n_dd
        children.append(ChildChunk(
            text=line, parent_text=line[:PARENT_CAP], kind=kind,
            url=url, title=page_title, path=path))
    if _roi_flag() >= 1:
        try:
            from organ.web_roi import attach_rois, build_page_rois
            attach_rois(children, build_page_rois(html, url, page_title))
        except Exception:
            pass
    return children[:max_children]


def read_node(children: List[ChildChunk], path: str) -> str:
    """Child text at a filesystem-like path."""
    for child in children:
        if child.path == path:
            return child.text
    return ""


def expand_node(children: List[ChildChunk], path: str) -> str:
    """Parent context at a filesystem-like path."""
    for child in children:
        if child.path == path:
            return child.parent_text
    return ""


class PageChunkStore:
    """Per-page chunk tree with path-keyed read/expand for later phases."""

    def __init__(self, url: str, title: str) -> None:
        self.url = url
        self.title = title
        self.children: List[ChildChunk] = []
        self._by_path: Dict[str, ChildChunk] = {}

    def build(self, html: str) -> "PageChunkStore":
        self.children = build_page_children(html, self.url, self.title)
        self._by_path = {child.path: child for child in self.children}
        return self

    def search_lines(self) -> List[str]:
        return [child.text for child in self.children]

    def read(self, path: str) -> str:
        child = self._by_path.get(path)
        return child.text if child else ""

    def expand(self, path: str) -> str:
        child = self._by_path.get(path)
        return child.parent_text if child else ""

    def kind(self, path: str) -> Optional[str]:
        child = self._by_path.get(path)
        return child.kind if child else None


__all__ = [
    "ChildChunk",
    "PageChunkStore",
    "build_page_children",
    "expand_node",
    "read_node",
]
