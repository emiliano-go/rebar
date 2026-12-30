"""Web answers, follow-ups on them, and saving a source to the archive.

organ.web_loop looks until the models accept page sentences as the answer (run_find_research).
The pages of the last answer are kept per user, so ``summarize #1``, ``compare #1 and #2``,
``what did #2 say about <topic>?`` and ``save #1 to archive`` work.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html import unescape as _html_unescape
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _jaccard(a: set, b: set) -> float:
    from organ.non_generative_pipeline import _jaccard as jaccard

    return jaccard(a, b)


def _morph_stems(text: str) -> set:
    from organ.non_generative_pipeline import _morph_stems as stems

    return stems(text)


from betterhtmlchunking import chunk_html as _better_chunk_html  # type: ignore

_HTML_CHUNK_FILTER_TAGS = [
    "/head", "/nav", "/header", "/footer", "/aside", "/form",
    "/script", "/style", "/svg", "/iframe", "/template", "/noscript",
]


UA = "rebar-model/1.0 (local research engine)"
PAGE_MAX_BYTES = 256 * 1024

# HTML stripping patterns
_STRIP_BLOCKS_RE = re.compile(
    r"<(?P<tag>script|style|noscript|svg|nav|footer|header|aside|form|iframe)"
    r"\b[^>]*>.*?</(?P=tag)\s*>",
    re.I | re.S,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_BLOCK_END_RE = re.compile(
    r"</?(?:p|div|section|article|main|li|ul|ol|h[1-6]|br|tr|td|th|blockquote|pre)\b[^>]*>",
    re.I,
)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:skip to (?:main )?content|cookie(?:s)? (?:policy|settings|preferences)|"
    r"accept all cookies|sign in|log in|subscribe|share this|follow us|"
    r"all rights reserved|privacy policy|terms of (?:use|service)|"
    r"table of contents|jump to navigation|back to top)\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_ISO_DATE_RE = re.compile(r"\b(20[0-3]\d-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))\b")
_METRIC_NUM_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(%|percent|million|billion|thousand|ms|seconds?|gb|mb|tb|km|miles|usd|\$)\b",
    re.I,
)

# Command / routing patterns
_RESEARCH_CMD_RE = re.compile(
    r"^\s*(?:research|deep\s+search|deep\s+research)\s+(.+?)\s*$",
    re.I,
)
_SUMMARIZE_NUM_RE = re.compile(
    r"^\s*(?:summarize|summary\s+of|summarise)\s+#?(\d+)\s*\??\s*$",
    re.I,
)
_COMPARE_NUM_RE = re.compile(
    r"^\s*compare\s+#?(\d+)\s+(?:and|vs\.?|versus|with)\s+#?(\d+)\s*\??\s*$",
    re.I,
)
_WHAT_DID_NUM_RE = re.compile(
    r"^\s*what\s+(?:did|does)\s+#?(\d+)\s+say\s+about\s+(.+?)\s*\??\s*$",
    re.I,
)
_SAVE_ARCHIVE_RE = re.compile(
    r"^\s*(?:save(?:\s+result|\s+source|\s+page)?\s+#?(\d+)\s+to\s+archive"
    r"|archive\s+(?:result\s+|source\s+|page\s+)?#?(\d+))\s*$",
    re.I,
)


@dataclass
class FetchedPage:
    index: int
    title: str
    url: str
    text: str
    chunks: List[str] = field(default_factory=list)
    snippet: str = ""
    published_date: Optional[str] = None
    fetched_at: float = field(default_factory=time.time)


@dataclass
class ResearchSessionEntry:
    query: str
    pages: List[FetchedPage]
    markdown: str
    created_at: float = field(default_factory=time.time)


_CACHE_LOCK = threading.Lock()
_SESSION_WEB_CACHE: Dict[str, ResearchSessionEntry] = {}


def get_session_cache(user: str = "default") -> Optional[ResearchSessionEntry]:
    """Return the most recent cached research session for ``user``."""
    with _CACHE_LOCK:
        return _SESSION_WEB_CACHE.get(user or "default")


def clear_session_cache(user: Optional[str] = None) -> None:
    """Clear cached web research for ``user`` (or all users if ``None``)."""
    with _CACHE_LOCK:
        if user is None:
            _SESSION_WEB_CACHE.clear()
        else:
            _SESSION_WEB_CACHE.pop(user, None)


def _clean_text_lines(text: str) -> str:
    lines: List[str] = []
    seen: set[str] = set()
    for raw in (text or "").splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if len(line) < 20 and not line.endswith((".", "!", "?")):
            # short table/data/code lines are answers, not boilerplate
            if not (re.search(r"\d", line) or "|" in line
                    or line.startswith(("pip ", "python ", "npm ", "git ", "$ "))):
                continue
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        norm = line.lower()
        if norm in seen:
            continue
        seen.add(norm)
        lines.append(line)
    return "\n".join(lines)


def clean_html_chunks(html_str: str, max_chars: int = 550) -> List[str]:
    """DOM-aware readable chunks; empty unless the opt-in text path is on.

    The legacy tag stripper is the default sentence source (Phase 1/2 gates
    were measured on it).  Installing betterhtmlchunking must not silently
    change that stream: only REBAR_WEB_BHC_TEXT=1 turns this on.
    """
    if os.environ.get("REBAR_WEB_BHC_TEXT", "0").strip().lower() in (
            "0", "false", "off", "no", ""):
        return []
    if not html_str:
        return []
    raw_chunks = _better_chunk_html(
        html_str, max_length=max_chars, by="text",
        tag_list_to_filter_out=_HTML_CHUNK_FILTER_TAGS)
    out: List[str] = []
    for chunk in raw_chunks:
        text = _clean_text_lines(str(getattr(chunk, "text", "") or ""))
        html = str(getattr(chunk, "html", "") or "")
        extra: List[str] = []
        for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, re.I | re.S):
            cells = []
            for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row,
                                   re.I | re.S):
                value = _html_unescape(re.sub(r"<[^>]+>", " ", cell))
                value = re.sub(r"\s+", " ", value).strip()
                if value:
                    cells.append(value)
            if len(cells) >= 2:
                extra.append(" | ".join(cells))
        for block in re.findall(r"<pre\b[^>]*>(.*?)</pre>", html,
                                re.I | re.S):
            code = _html_unescape(re.sub(r"<[^>]+>", "", block)).strip()
            if code:
                extra.append(code)
        parts = [part for part in [text] + extra if part]
        merged = _clean_text_lines("\n".join(parts))
        if merged:
            out.append(merged)
    return out


def clean_html_to_text(html_str: str) -> str:
    """Strip scripts, styles, nav/footer boilerplate and tags into clean text.

    betterhtmlchunking is the primary cleaner when installed: it preserves
    semantic DOM regions and filters nav/footer/scripts before text extraction.
    The original tag stripper remains the model-free fallback.
    """
    if not html_str:
        return ""
    chunks = clean_html_chunks(html_str)
    if chunks:
        return "\n".join(chunks)
    s = _HTML_COMMENT_RE.sub(" ", html_str)
    s = _STRIP_BLOCKS_RE.sub("\n", s)
    s = _BLOCK_END_RE.sub("\n", s)
    s = _ANY_TAG_RE.sub(" ", s)
    s = _html_unescape(s)
    return _clean_text_lines(s)


def chunk_page_text(text: str, max_chars: int = 550) -> List[str]:
    """Split cleaned page text into coherent sentence-aligned chunks."""
    if not text or not text.strip():
        return []
    chunks: List[str] = []
    buf: List[str] = []
    used = 0
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if s.strip()]
        for sent in sents:
            if len(sent) < 20:
                continue
            if used + len(sent) + 1 > max_chars and buf:
                chunks.append(" ".join(buf))
                buf = []
                used = 0
            buf.append(sent)
            used += len(sent) + 1
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def _fetch_page_html(url: str, timeout_s: float = 8.0) -> str:
    from core_py.web_cache import frozen
    return frozen("page", (url,), lambda: _fetch_page_live(url, timeout_s))


def _fetch_page_live(url: str, timeout_s: float) -> str:
    """Fetch raw HTML for a single URL using ``net_guard`` when available."""
    from tool_system import net_guard

    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with net_guard.open_url(req, timeout=timeout_s) as resp:
        ctype = (resp.headers.get("Content-Type") or "") if getattr(resp, "headers", None) else ""
        raw = resp.read(PAGE_MAX_BYTES)
    if ctype and not re.match(
            r"(?:text/(?:html|plain)|application/xhtml\+xml)\b", ctype, re.I):
        # Binary bodies (PDF, images) are not readable prose; the caller
        # falls back to the search snippet or the extraction service.
        return ""
    return raw.decode("utf-8", "replace")


def _detect_conflicts_or_dates(pages: Sequence[FetchedPage]) -> Optional[str]:
    """Detect cross-source date or numeric disagreements and emit a concise note."""
    if len(pages) < 2:
        return None

    # 1. Check publication / mentioned years across sources
    source_years: List[Tuple[int, str]] = []
    for p in pages:
        if p.published_date:
            yr = p.published_date[:4]
            source_years.append((p.index, yr))

    distinct_years = sorted({yr for _, yr in source_years})
    if len(distinct_years) >= 2:
        parts = [f"[{idx}] ({yr})" for idx, yr in source_years]
        return (
            f"Sources span different dates ({', '.join(parts)}); "
            f"verify the most recent figure if timelines matter."
        )

    # 2. Check conflicting numeric metrics with the same unit across different sources
    by_unit: Dict[str, List[Tuple[int, str]]] = {}
    for p in pages:
        for num, unit in _METRIC_NUM_RE.findall(p.text[:2000]):
            u = unit.lower().rstrip("s")
            by_unit.setdefault(u, []).append((p.index, f"{num} {unit}"))
    for unit, items in by_unit.items():
        by_src: Dict[int, str] = {}
        for idx, val in items:
            by_src.setdefault(idx, val)
        if len(by_src) >= 2 and len(set(by_src.values())) >= 2:
            desc = ", ".join(f"[{idx}] reports {val}" for idx, val in sorted(by_src.items()))
            return f"Sources report differing figures ({desc})."

    return None


_PICK_STOP = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "be", "do", "does", "did", "the", "a", "an",
    "of", "in", "on", "at", "to", "for", "and", "or", "by", "with", "from",
    "it", "its", "this", "that", "year", "name", "tell", "me", "about",
}


def _span_page_index(sp: Any) -> int:
    meta = getattr(sp, "metadata", None)
    if isinstance(meta, dict) and "page_index" in meta:
        return int(meta["page_index"])
    src = str(getattr(sp, "source", "") or "")
    m = re.match(r"^web-(\d+)$", src)
    if m:
        return int(m.group(1))
    sid = str(getattr(sp, "span_id", "") or "")
    m2 = re.match(r"^src-(\d+)-", sid)
    if m2:
        return int(m2.group(1))
    return 1


def _mmr_select_findings(
    query: str,
    ranked_spans: Sequence[Any],
    max_findings: int = 5,
    max_per_source: int = 2,
) -> List[Tuple[str, int, str]]:
    """Select 3-5 non-redundant cited sentences across sources via MMR."""
    q_stems = _morph_stems(query)
    pool: List[Tuple[str, set[str], float, int, str]] = []
    seen_norm: set[str] = set()

    for item in ranked_spans:
        if isinstance(item, tuple) and len(item) == 2:
            sp, sp_score = item[0], float(item[1])
        else:
            sp, sp_score = item, float(getattr(item, "retrieval_score", 0.5))
        page_idx = _span_page_index(sp)
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(sp.text) if s.strip()]
        for s_idx, sent in enumerate(sents):
            if len(sent) < 25:
                continue
            norm = re.sub(r"\s+", " ", sent.lower()).strip(" .,:;")
            if not norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            s_stems = _morph_stems(sent)
            q_ov = (len(q_stems & s_stems) / max(1, len(q_stems))) if q_stems else 0.5
            pos_bonus = 0.08 if s_idx == 0 else 0.0
            rel = 0.55 * q_ov + 0.37 * min(1.0, max(0.0, sp_score)) + pos_bonus
            pool.append((sent, s_stems, rel, page_idx, sp.text))

    if not pool:
        return []

    selected: List[Tuple[str, set[str], float, int, str]] = []
    per_src: Dict[int, int] = {}
    remaining = list(pool)
    lam = 0.72

    while remaining and len(selected) < max_findings:
        best_item = None
        best_mmr = -1e9
        for item in remaining:
            sent, s_stems, rel, page_idx, _ = item
            if per_src.get(page_idx, 0) >= max_per_source:
                continue
            max_sim = max((_jaccard(s_stems, sel[1]) for sel in selected), default=0.0)
            if max_sim >= 0.72:
                continue
            # Slight diversity bonus for covering a not-yet-cited source
            src_bonus = 0.12 if per_src.get(page_idx, 0) == 0 else 0.0
            mmr = lam * (rel + src_bonus) - (1.0 - lam) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_item = item
        if best_item is None:
            break
        selected.append(best_item)
        per_src[best_item[3]] = per_src.get(best_item[3], 0) + 1
        remaining.remove(best_item)

    return [(sent, page_idx, ev) for sent, _, _, page_idx, ev in selected]


def run_grounded_research(query: str, timeout_s: float = 8.0, user: str = "default") -> Dict[str, Any]:
    """The web lane under the name the engine calls it by. There is one lane."""
    return run_find_research(query, user=user, timeout_s=timeout_s)


def _answer_first(quoted: Sequence[Any]) -> str:
    """Each quoted sentence on its own line, with the page's name, site and date under it."""
    blocks = []
    for p in quoted:
        host = (urllib.parse.urlsplit(p.url).hostname or "").removeprefix("www.")
        where = ", ".join(x for x in (host, p.date) if x)
        blocks.append("\u201c%s\u201d\n\u2014 %s (%s)" % (p.text, p.title or host, where))
    return "\n\n".join(dict.fromkeys(blocks))


def run_find_research(query: str, user: str = "default",
                      timeout_s: Optional[float] = None, found: Any = None,
                      hold: Optional[dict] = None) -> Dict[str, Any]:
    """The web lane: organ.web_loop looks until the models accept sentences as the answer, and
    quotes them. `found` judges passages the caller already has (evaluation).

    No generator writes a claim here. Each quoted line is a sentence of a fetched page, and the
    source is its page title and URL. A search that reaches no engine is an abstention with
    reason "web_unreachable".
    """
    from organ import web_find, web_loop
    from organ.grounded import engine

    q = (query or "").strip()
    if not q:
        return {"status": "abstain", "tool": "research", "reason": "empty_query",
                "detail": "Please provide a topic to research."}
    if found is None:           # a forecast is data, not a sentence on a page
        from organ import web_weather

        ask = web_weather.asked(q)
        if ask is not None:
            try:
                return web_weather.answer(ask)
            except web_find.Unreachable as exc:
                return {"status": "abstain", "tool": "research", "reason": "web_unreachable",
                        "detail": f"Web research unavailable right now ({exc}).", "diagnostics": {}}
    reason = "no_answer_in_sources"
    if found is None:
        budget = {"seconds": timeout_s} if timeout_s else None
        if hold is None:
            got = web_loop.run(q, budget=budget)
        else:               # one try: the caller keeps `hold` and asks again
            run = hold.get("run") or web_loop.start(q, budget)
            seen = len(run.steps)
            got = web_loop.step(run)
            got.steps = run.steps[seen:]
            if got.status == "again":
                hold["run"] = run
                return {"status": "abstain", "tool": "research", "reason": "not_yet", "more": True,
                        "diagnostics": {"web_loop": got.steps}}
        out, reason = got.answer or {"status": "abstain"}, got.reason or reason
        found = web_find.FindResult(passages=got.passages, confidence=1.0 if got.answer else 0.0,
                                    abstain=not got.answer, diagnostics={"web_loop": got.steps})
    elif found.abstain or not found.passages:
        out = {"status": "abstain"}
    else:
        out = engine.from_spans(q, [(p.text, p.title or p.url) for p in found.passages])
    if out["status"] != "done":
        return {"status": "abstain", "tool": "research", "reason": reason,
                "detail": f"Web research unavailable right now ({reason})." if reason == "web_unreachable"
                          else f"The sources I read do not state an answer to: {q}",
                "confidence": found.confidence, "diagnostics": found.diagnostics}

    said = [e["text"] for e in out.get("evidence") or []]
    # in the order the judge quoted them, best first: the headline is the one that answers
    quoted = sorted((p for p in found.passages if p.text in said and p.text in out["value"]),
                    key=lambda p: out["value"].index(p.text))
    by_url: Dict[str, FetchedPage] = {}
    for p in sorted(found.passages, key=lambda p: p not in quoted):     # quoted pages come first
        page = by_url.get(p.url)
        if page is None:
            page = by_url[p.url] = FetchedPage(index=len(by_url) + 1, title=p.title or p.url,
                                               url=p.url, text="", published_date=p.date)
        page.chunks.append(p.text)
    pages = list(by_url.values())
    for page in pages:
        page.text = "\n".join(page.chunks)
    cited = {p.url for p in quoted} or set(by_url)
    sources = [{"index": pg.index, "title": pg.title, "url": pg.url, "date": pg.published_date}
               for pg in pages if pg.url in cited]
    # the sentences first, each with where it is from; a sum is shown as the judge laid it out
    value = out["value"] if out.get("grounded") == "computed" or not quoted else _answer_first(quoted)
    with _CACHE_LOCK:
        _SESSION_WEB_CACHE[user or "default"] = ResearchSessionEntry(
            query=q, pages=pages, markdown=value)
    return {"status": "done", "tool": "research", "query": q, "value": value,
            "sources": sources, "confidence": found.confidence,
            "diagnostics": found.diagnostics, "kept_texts": [p.text for p in found.passages]}


def _find_page(entry: ResearchSessionEntry, index: int) -> Optional[FetchedPage]:
    for p in entry.pages:
        if p.index == index:
            return p
    return None


def handle_web_followup(query: str, user: str = "default") -> Optional[Dict[str, Any]]:
    """Handle follow-ups over the session's cached web research pages.

    Supports:
    - ``summarize #1``
    - ``compare #1 and #2``
    - ``what did #2 say about <topic>?``
    """
    q = (query or "").strip()
    if not q:
        return None

    m_sum = _SUMMARIZE_NUM_RE.match(q)
    m_cmp = _COMPARE_NUM_RE.match(q) if not m_sum else None
    m_ask = _WHAT_DID_NUM_RE.match(q) if not (m_sum or m_cmp) else None
    if not (m_sum or m_cmp or m_ask):
        return None

    entry = get_session_cache(user)
    if entry is None or not entry.pages:
        return None

    if m_sum:
        idx = int(m_sum.group(1))
        page = _find_page(entry, idx)
        if page is None:
            return {
                "status": "abstain",
                "tool": "research",
                "reason": "invalid_source_index",
                "detail": f"Source #{idx} is not in the current research results (1–{len(entry.pages)}).",
            }
        # MMR summary over this single page's chunks
        sp_list = [
            type("_S", (), {"text": ch, "retrieval_score": 0.8 - 0.05 * i, "metadata": {"page_index": page.index}})()
            for i, ch in enumerate(page.chunks[:8])
        ]
        pts = _mmr_select_findings(entry.query, sp_list, max_findings=4, max_per_source=4)
        bullets = [f"- {s} [{page.index}]" for s, _, _ in pts] or [f"- {page.chunks[0][:300]} [{page.index}]"]
        md = "\n".join(
            [
                f"**Summary of [{page.index}] {page.title}**",
                "",
                *bullets,
                "",
                "**Source**",
                f"[{page.index}] {page.title} — {page.url}",
            ]
        )
        return {"status": "done", "tool": "research", "value": md, "source_index": page.index}

    if m_cmp:
        idx_a, idx_b = int(m_cmp.group(1)), int(m_cmp.group(2))
        pa = _find_page(entry, idx_a)
        pb = _find_page(entry, idx_b)
        if pa is None or pb is None:
            return {
                "status": "abstain",
                "tool": "research",
                "reason": "invalid_source_index",
                "detail": f"Cannot compare #{idx_a} and #{idx_b}; available sources are 1–{len(entry.pages)}.",
            }
        sp_a = [
            type("_S", (), {"text": ch, "retrieval_score": 0.8, "metadata": {"page_index": pa.index}})()
            for ch in pa.chunks[:6]
        ]
        sp_b = [
            type("_S", (), {"text": ch, "retrieval_score": 0.8, "metadata": {"page_index": pb.index}})()
            for ch in pb.chunks[:6]
        ]
        pts_a = _mmr_select_findings(entry.query, sp_a, max_findings=2, max_per_source=2)
        pts_b = _mmr_select_findings(entry.query, sp_b, max_findings=2, max_per_source=2)
        stems_a = _morph_stems(pa.text)
        stems_b = _morph_stems(pb.text)
        shared_terms = sorted((stems_a & stems_b) - {"http", "https", "www", "com", "org"})[:8]
        conflict = _detect_conflicts_or_dates([pa, pb])

        lines = [
            f"**Comparison: [{pa.index}] {pa.title} vs [{pb.index}] {pb.title}**",
            "",
            f"**[{pa.index}] {pa.title}**",
            *[f"- {s} [{pa.index}]" for s, _, _ in pts_a],
            "",
            f"**[{pb.index}] {pb.title}**",
            *[f"- {s} [{pb.index}]" for s, _, _ in pts_b],
        ]
        if shared_terms:
            lines.extend(["", f"**Shared focus**: {', '.join(shared_terms)}"])
        if conflict:
            lines.extend(["", f"**Note**: {conflict}"])
        lines.extend(
            [
                "",
                "**Sources**",
                f"[{pa.index}] {pa.title} — {pa.url}",
                f"[{pb.index}] {pb.title} — {pb.url}",
            ]
        )
        return {"status": "done", "tool": "research", "value": "\n".join(lines)}

    # m_ask: "what did #2 say about <topic>?"
    idx = int(m_ask.group(1))
    topic = m_ask.group(2).strip()
    page = _find_page(entry, idx)
    if page is None:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "invalid_source_index",
            "detail": f"Source #{idx} is not in the current research results (1–{len(entry.pages)}).",
        }
    t_stems = _morph_stems(topic)
    scored: List[Tuple[float, str]] = []
    for ch in page.chunks:
        for sent in _SENT_SPLIT_RE.split(ch):
            sent = sent.strip()
            if len(sent) < 20:
                continue
            ov = len(t_stems & _morph_stems(sent)) / max(1, len(t_stems))
            if ov > 0.0:
                scored.append((ov, sent))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        md = (
            f"Source [{page.index}] ({page.title}) does not appear to mention **{topic}**.\n\n"
            f"**Source**\n[{page.index}] {page.title} — {page.url}"
        )
    else:
        top_sents = [s for _, s in scored[:3]]
        md = "\n".join(
            [
                f"**What [{page.index}] {page.title} says about {topic}**",
                "",
                *[f"- {s} [{page.index}]" for s in top_sents],
                "",
                "**Source**",
                f"[{page.index}] {page.title} — {page.url}",
            ]
        )
    return {"status": "done", "tool": "research", "value": md, "source_index": page.index}


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "web_result").lower()).strip("_")
    return (slug[:max_len] or "web_result").strip("_")


def _ingest_into_organ_rs(md_path: str, ctl: Any) -> bool:
    """Ingest ``md_path`` into the user's archive. False when none is configured; a failure raises."""
    docs = getattr(ctl, "docs", None)
    if isinstance(docs, dict) and hasattr(docs.get("rust"), "ingest"):
        docs["rust"].ingest([md_path])
        return True
    from organ.consumer import rust_organ

    binary = rust_organ.find_binary()
    data_dir = getattr(ctl, "data", None)
    archive = (os.path.join(data_dir, "organ") if isinstance(data_dir, str) and data_dir
               else os.environ.get("REBAR_ORGAN_RS_ARCHIVE", "").strip())
    if not binary or not archive:
        return False
    os.makedirs(archive, exist_ok=True)
    subprocess.run([binary, "ingest", archive, md_path], capture_output=True, text=True,
                   timeout=15, check=True)
    return True


def save_web_result_to_archive(
    index: int,
    ctl: Any,
    user: str = "default",
) -> Dict[str, Any]:
    """Save fetched page ``#index`` as a clean ``.md`` in the archive inbox and ingest via ``organ-rs``."""
    entry = get_session_cache(user)
    if entry is None or not entry.pages:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "no_web_session",
            "detail": "No recent web research results to save. Run a research query first.",
        }

    page = _find_page(entry, int(index))
    if page is None:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "invalid_source_index",
            "detail": f"Source #{index} is not in the current research results (1–{len(entry.pages)}).",
        }

    data_dir = getattr(ctl, "data", None)
    if not isinstance(data_dir, str) or not data_dir:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "no_archive_dir",
            "detail": "Archive inbox directory is not configured.",
        }

    inbox_dir = os.path.join(data_dir, "documents", "inbox")
    os.makedirs(inbox_dir, exist_ok=True)
    filename = f"web_{page.index}_{_slugify(page.title)}.md"
    md_path = os.path.join(inbox_dir, filename)

    saved_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    content = "\n".join(
        [
            f"# {page.title}",
            "",
            f"- **Source URL**: {page.url}",
            f"- **Query**: {entry.query}",
            f"- **Saved**: {saved_at}",
            *( [f"- **Date**: {page.published_date}"] if page.published_date else [] ),
            "",
            "---",
            "",
            page.text,
            "",
        ]
    )
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(content)

    ingested = _ingest_into_organ_rs(md_path, ctl)
    ingest_note = " and ingested into local archive memory" if ingested else " (saved to archive inbox)"
    md = (
        f"Saved **[{page.index}] {page.title}** to `{filename}`{ingest_note}.\n\n"
        f"- **Path**: `{md_path}`\n"
        f"- **Source**: {page.url}"
    )
    return {
        "status": "done",
        "tool": "research",
        "value": md,
        "path": md_path,
        "filename": filename,
        "ingested": ingested,
        "source_index": page.index,
    }


def try_route_web_research(ctl: Any, text: str) -> Optional[Dict[str, Any]]:
    """Route research / deep search / web follow-up / archive-save turns."""
    raw = (text or "").strip()
    if not raw:
        return None
    user = str(getattr(ctl, "user", None) or "default")

    m_res = _RESEARCH_CMD_RE.match(raw)
    if m_res and not re.search(r"\breports?\b", raw, re.I):
        topic = m_res.group(1).strip()
        if getattr(ctl, "_web_by_loop", False):
            return ctl._web_later(topic)
        return run_grounded_research(topic, user=user)

    m_save = _SAVE_ARCHIVE_RE.match(raw)
    if m_save:
        idx = int(m_save.group(1) or m_save.group(2))
        return save_web_result_to_archive(idx, ctl, user=user)

    return handle_web_followup(raw, user=user)
