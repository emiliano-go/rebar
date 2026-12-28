"""Multi-page grounded web research, follow-ups, and archive persistence.

Upgrades web search from single-snippet lookup to multi-page grounded research:
1. Queries local SearXNG (reusing ``tool_system/web_fetch.py`` and
   ``REBAR_SEARX_LANG=en``) for top results.
2. Fetches up to ``max_pages`` (default 4) top result pages cleanly, stripping
   ``<script>``, ``<style>``, nav/footer boilerplate into clean text chunks
   with exact source URL + title.
3. Reranks chunks via ModernBERT CQ3 (when available) and runs MMR
   cross-source synthesis (reusing ``organ/non_generative_pipeline.py``) to
   produce a structured, natural, cited research brief:
   - Concise lead answer (via ``PointerCopyGenHead`` v2 if ready, else clean
     natural sentence),
   - 3–5 non-redundant cited key findings across sources,
   - Explicit conflict/date note if sources disagree,
   - Clean numbered ``**Sources**`` list (``[1] Title — url``).
4. Caches fetched pages per session (``_SESSION_WEB_CACHE[user]``) so
   follow-ups (``summarize #1``, ``compare #1 and #2``,
   ``what did #2 say about <topic>?``) and ``save #1 to archive`` work
   immediately.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html import unescape as _html_unescape
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from organ.non_generative_pipeline import (
        EvidenceSpan,
        NonGenerativePipeline,
        _SENT_SPLIT_RE,
        _jaccard,
        _morph_stems,
        synthesize_count_or_list,
    )
except Exception:  # pragma: no cover - fallback when imported standalone
    _fell_back()
    EvidenceSpan = None  # type: ignore
    NonGenerativePipeline = None  # type: ignore
    synthesize_count_or_list = None  # type: ignore
    _SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

    def _morph_stems(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}

    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

try:  # the shared search chain; absent only in a standalone import
    from tool_system import search_backend  # type: ignore
except Exception:  # pragma: no cover - fallback for a flat import
    _fell_back()
    try:
        import search_backend  # type: ignore
    except Exception:
        _fell_back()
        search_backend = None  # type: ignore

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


def _extract_date_hint(text: str) -> Optional[str]:
    m_iso = _ISO_DATE_RE.search(text or "")
    if m_iso:
        return m_iso.group(1)
    years = _YEAR_RE.findall(text or "")
    if years:
        return max(years)
    return None


def _search_searx(query: str, timeout_s: float = 8.0) -> List[Dict[str, str]]:
    """Query the local search chain (FreeSearch, then SearXNG)."""
    os.environ.setdefault("REBAR_SEARX_LANG", "en")
    try:
        from tool_system import web_fetch  # type: ignore

        old_timeout = getattr(web_fetch, "TIMEOUT", 8)
        try:
            web_fetch.TIMEOUT = timeout_s
            data = web_fetch._fetch(query)
        finally:
            web_fetch.TIMEOUT = old_timeout
    except Exception:
        # Fallback direct call if web_fetch cannot be imported.
        if search_backend is None:
            raise
        data = search_backend.search(query, timeout=timeout_s)

    raw_results = (data or {}).get("results") or []
    out: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        if not url or not url.startswith(("http://", "https://")):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        title = re.sub(r"\s+", " ", (item.get("title") or url)).strip()
        snippet = re.sub(r"\s+", " ", (item.get("content") or item.get("snippet") or "")).strip()
        out.append({"title": title, "url": url, "snippet": snippet})
    return out


def _fetch_page_html(url: str, timeout_s: float = 8.0) -> str:
    """Fetch raw HTML for a single URL using ``net_guard`` when available."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    ctype = ""
    try:
        import net_guard  # type: ignore

        with net_guard.open_url(req, timeout=timeout_s) as resp:
            ctype = (resp.headers.get("Content-Type") or "") if getattr(
                resp, "headers", None) else ""
            raw = resp.read(PAGE_MAX_BYTES)
    except ImportError:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            ctype = resp.headers.get("Content-Type") or ""
            raw = resp.read(PAGE_MAX_BYTES)
    if ctype and not re.match(
            r"(?:text/(?:html|plain)|application/xhtml\+xml)\b", ctype, re.I):
        # Binary bodies (PDF, images) are not readable prose; the caller
        # falls back to the search snippet or the extraction service.
        return ""
    return raw.decode("utf-8", "replace")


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


_PICK_STOP = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "be", "do", "does", "did", "the", "a", "an",
    "of", "in", "on", "at", "to", "for", "and", "or", "by", "with", "from",
    "it", "its", "this", "that", "year", "name", "tell", "me", "about",
}


_YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_NUM_RE = re.compile(r"\b\d[\d,.]*\b")
_CAP_RE = re.compile(r"\b[A-Z][a-z]+")


def _answer_sentence_ok(query: str, sent: str) -> bool:
    """A passage may answer only if it is a full sentence of the right shape.

    Deterministic checks, no generation: reject questions and title echoes,
    reject a sentence that only repeats the question, require a key term of
    the question, and require the answer type the question asks for (a year
    for "in what year", a number for "how many", a capitalised name for
    "who", the word "capital" for capital questions).
    """
    t = (sent or "").strip()
    if len(t) < 25 or t.endswith("?"):
        return False
    if not re.search(r"[.!]\s*$", t):
        return False
    q_stems = {w for w in _morph_stems(query) if w not in _PICK_STOP}
    s_stems = _morph_stems(t)
    if not (q_stems & s_stems):
        return False
    if not (s_stems - q_stems - _PICK_STOP):
        return False
    low = (query or "").lower()
    if re.search(r"\bwhat year\b|\bin what year\b|\bwhen\b", low):
        if not _YEAR_RE.search(t):
            return False
    if re.search(r"\bhow many\b|\bhow much\b", low):
        if not _NUM_RE.search(t):
            return False
    if re.search(r"^\s*who\b", low):
        if len(_CAP_RE.findall(t)) < 2:
            return False
    if re.search(r"\bcapital\b", low) and "capital" not in t.lower():
        return False
    return True


def filter_answer_spans(query: str, spans: List[Any]) -> List[Any]:
    return [sp for sp in spans if _answer_sentence_ok(query, sp.text)]


def _rerank_chunks(
    query: str,
    spans: List[Any],
    use_cq3: bool = True,
) -> List[Tuple[Any, float]]:
    """Rerank chunk spans via ModernBERT CQ3 when available, else lexical score."""
    if not spans:
        return []
    # Question words carry no topic: "what is the capital of X" must not
    # score a page about "what is a question" on "what" and "is".
    q_stems = {w for w in _morph_stems(query) if w not in _PICK_STOP}

    scored: List[Tuple[Any, float]] = []
    for sp in spans:
        s_stems = _morph_stems(sp.text)
        ov = (len(q_stems & s_stems) / max(1, len(q_stems))) if q_stems else 0.5
        base = float(getattr(sp, "retrieval_score", 0.0))
        scored.append((sp, max(base, round(0.2 + 0.8 * ov, 4))))

    if use_cq3 and os.environ.get("REBAR_WEB_RESEARCH_DISABLE_CQ3", "0") != "1":
        try:
            from organ.cq_core_backend import get_cq_backend  # type: ignore

            cq = get_cq_backend()
            if cq is not None:
                reranked = cq.rerank(query, spans)
                if reranked:
                    out: List[Tuple[Any, float]] = []
                    for item in reranked:
                        if hasattr(item, "span") and hasattr(item, "rerank_score"):
                            out.append((item.span, float(item.rerank_score)))
                        else:
                            out.append((item, float(getattr(item, "retrieval_score", 0.5))))
                    return out
        except Exception:
            _fell_back()
            pass

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _try_pointer_copy_lead(query: str, best_sent: str, best_evidence: str) -> str:
    """Realize lead answer via PointerCopyGenHead v2 if ready, else natural sentence."""
    if os.environ.get("REBAR_WEB_RESEARCH_DISABLE_POINTER_COPY", "0") != "1":
        try:
            from organ.pointer_copy_runtime import (  # type: ignore
                pointer_copy_status,
                realize_with_pointer_copy,
            )

            st = pointer_copy_status()
            if st.get("enabled") and st.get("checkpoint_exists"):
                realized = realize_with_pointer_copy(
                    query=query,
                    verified_span=best_sent,
                    evidence=best_evidence,
                    task="research",
                    max_new_tokens=48,
                )
                if realized and realized.strip():
                    return realized.strip()
        except Exception:
            _fell_back()
            pass
    return best_sent.strip()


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


WEB_LANES = ("legacy", "find")


def web_lane() -> str:
    """REBAR_WEB_LANE: "find" (default: organ.web_find passages quoted by organ.grounded) or
    "legacy" (searx, page fetch, MMR findings). Any other value is an error, not a default.
    Chosen on eval/web_lane, 84 live questions: find 58/74 correct with 4 wrong-or-false answers,
    legacy 64/74 with 14."""
    raw = os.environ.get("REBAR_WEB_LANE", "find").strip().lower()
    if raw not in WEB_LANES:
        raise ValueError("REBAR_WEB_LANE must be one of %s, got %r" % (WEB_LANES, raw))
    return raw


def run_grounded_research(
    query: str,
    max_pages: int = 4,
    timeout_s: float = 8.0,
    user: str = "default",
    search_fn: Optional[Callable[[str, float], List[Dict[str, str]]]] = None,
    fetch_fn: Optional[Callable[[str, float], str]] = None,
) -> Dict[str, Any]:
    """Execute multi-page grounded web research and return a structured result dict."""
    q = (query or "").strip()
    if not q:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "empty_query",
            "detail": "Please provide a topic to research.",
        }

    if search_fn is None and fetch_fn is None and web_lane() == "find":
        return run_find_research(q, user=user, timeout_s=timeout_s)
    _search = search_fn or _search_searx
    _fetch = fetch_fn or _fetch_page_html

    try:
        results = _search(q, timeout_s)
    except Exception as exc:
        _fell_back()
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "web_unreachable",
            "detail": f"Web research unavailable right now ({type(exc).__name__}).",
        }

    if not results:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "no_results",
            "detail": f"No web results found for: {q}",
        }

    pages: List[FetchedPage] = []
    for idx, item in enumerate(results[: max(1, int(max_pages))], start=1):
        url = item["url"]
        title = item.get("title") or url
        snippet = item.get("snippet") or ""
        cleaned = ""
        chunks: List[str] = []
        try:
            html = _fetch(url, timeout_s)
            if html:
                chunks = clean_html_chunks(html)
                cleaned = "\n".join(chunks) if chunks else clean_html_to_text(html)
            if html and len(cleaned) < 200 and search_backend is not None:
                # The page answered but its HTML is a shell: ask the
                # extraction service for readable Markdown instead.
                extracted = search_backend.extract(url, timeout=timeout_s)
                if len(extracted) > len(cleaned):
                    cleaned = extracted
        except Exception:
            _fell_back()
            cleaned = ""
        if not cleaned and snippet:
            cleaned = snippet
        if not cleaned:
            continue
        if not chunks:
            chunks = chunk_page_text(cleaned)
        if not chunks:
            chunks = [cleaned[:550]]
        pages.append(
            FetchedPage(
                index=len(pages) + 1,
                title=title,
                url=url,
                text=cleaned,
                chunks=chunks,
                snippet=snippet,
                published_date=_extract_date_hint(cleaned[:2500] + " " + snippet),
            )
        )

    if not pages:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "fetch_failed",
            "detail": f"Could not extract readable content from search results for: {q}",
        }

    # Build EvidenceSpans for reranking & MMR synthesis
    spans: List[Any] = []
    for page in pages:
        for c_idx, chunk in enumerate(page.chunks[:6]):
            if EvidenceSpan is not None:
                sp = EvidenceSpan(
                    span_id=f"src-{page.index}-{c_idx}",
                    source=f"web-{page.index}",
                    text=chunk,
                    retrieval_score=0.5,
                )
            else:
                sp = type(
                    "_Span",
                    (),
                    {
                        "span_id": f"src-{page.index}-{c_idx}",
                        "source": f"web-{page.index}",
                        "text": chunk,
                        "retrieval_score": 0.5,
                    },
                )()
            spans.append(sp)

    spans = filter_answer_spans(q, spans)
    if not spans:
        return {
            "status": "abstain",
            "tool": "research",
            "reason": "no_answer_in_sources",
            "detail": f"The sources I read do not state an answer to: {q}",
            "sources": [{"title": p.title, "url": p.url} for p in pages],
        }
    ranked_spans = _rerank_chunks(q, spans)

    # Optionally check synthesize_count_or_list for explicit list/count queries
    syn_res = None
    if synthesize_count_or_list is not None and EvidenceSpan is not None:
        try:
            syn_res = synthesize_count_or_list(q, [sp for sp, _ in ranked_spans[:12]])
        except Exception:
            _fell_back()
            syn_res = None

    findings = _mmr_select_findings(q, ranked_spans, max_findings=5, max_per_source=2)
    if not findings:
        first_p = pages[0]
        findings = [(first_p.chunks[0][:300], first_p.index, first_p.chunks[0])]

    lead_sent, lead_idx, lead_ev = findings[0]
    lead_text = _try_pointer_copy_lead(q, lead_sent, lead_ev)
    if f"[{lead_idx}]" not in lead_text:
        lead_text = f"{lead_text} [{lead_idx}]"

    conflict_note = _detect_conflicts_or_dates(pages)

    lines: List[str] = [lead_text, "", "**Key Findings**"]
    for sent, p_idx, _ in findings:
        lines.append(f"- {sent} [{p_idx}]")

    if syn_res is not None and getattr(syn_res, "answer", ""):
        # Append structured count/list synthesis if it produced extra value
        pass

    if conflict_note:
        lines.extend(["", f"**Note**: {conflict_note}"])

    lines.extend(["", "**Sources**"])
    for p in pages:
        lines.append(f"[{p.index}] {p.title} — {p.url}")

    markdown = "\n".join(lines).strip()

    with _CACHE_LOCK:
        _SESSION_WEB_CACHE[user or "default"] = ResearchSessionEntry(
            query=q,
            pages=pages,
            markdown=markdown,
        )

    return {
        "status": "done",
        "tool": "research",
        "query": q,
        "value": markdown,
        "sources": [
            {"index": p.index, "title": p.title, "url": p.url, "date": p.published_date}
            for p in pages
        ],
    }


def web_loop_on() -> bool:
    """The find path is a loop (default): one finder pass, and when its passages do not answer,
    organ/web_loop.py tries again. REBAR_WEB_LOOP=0 stops after the first pass."""
    return os.environ.get("REBAR_WEB_LOOP", "1").strip() == "1"


def _loop_found(q: str, timeout_s: Optional[float] = None):
    """organ.web_loop.run as a FindResult: its facts become the passages, its status the abstain."""
    from organ import web_loop
    from organ.web_find import FindResult, Passage

    res = web_loop.run(q, budget={"seconds": timeout_s} if timeout_s else None)
    diag = {"web_loop": res.steps, "status": res.status}
    if res.status == "conflict":
        return FindResult(passages=[], confidence=0.0, abstain=True,
                          diagnostics=diag | {"reason": "conflict", "detail": res.reason})
    if res.status != "facts":
        return FindResult(passages=[], confidence=0.0, abstain=True,
                          diagnostics=diag | {"reason": res.reason or "no_answer_in_sources"})
    passages = [Passage(f["text"], f["url"], f.get("title", ""), None) for f in res.facts]
    agreed = next((f for f in res.facts if f.get("agreed")), None)
    if agreed:
        diag["agreed_text"] = agreed["text"]
        diag["agreed_value"] = agreed["agreed"]
    return FindResult(passages=passages, confidence=1.0 if agreed else 0.5, abstain=False, diagnostics=diag)


def run_find_research(query: str, user: str = "default",
                      timeout_s: Optional[float] = None, found: Any = None) -> Dict[str, Any]:
    """The web lane as a loop. The first pass is the finder and the quote check; only a question
    it leaves unanswered pays for the loop's further searches, and their sentences pass the same
    check. `found` answers from passages the caller already has, with no loop."""
    if found is not None or not web_loop_on() or not (query or "").strip():
        return _find_once(query, user, timeout_s, found)
    start = time.time()
    first = _find_once(query, user, timeout_s, None)
    if first["status"] == "done" or first.get("reason") == "web_unreachable":
        return first
    left = None if timeout_s is None else timeout_s - (time.time() - start)
    if left is not None and left <= 0:
        return first
    from organ import web_find

    try:
        again = _find_once(query, user, left, _loop_found(query.strip(), left))
    except RuntimeError as exc:
        _fell_back()
        first.setdefault("diagnostics", {})["loop_error"] = str(exc)
        return first
    if again["status"] == "done":
        return again
    first.setdefault("diagnostics", {}).update(again.get("diagnostics") or {})
    return first


def _find_once(query: str, user: str, timeout_s: Optional[float], found: Any) -> Dict[str, Any]:
    """The web lane: organ.web_find picks verbatim passages, organ.grounded quotes them.

    No generator writes a claim here. Each quoted line is a sentence of a fetched page, and the
    source is its page title and URL. A finder that cannot reach any engine is an abstention
    with reason "web_unreachable"; it is never retried through the older searx path.
    """
    from organ import web_find
    from organ.grounded import engine

    q = (query or "").strip()
    if not q:
        return {"status": "abstain", "tool": "research", "reason": "empty_query",
                "detail": "Please provide a topic to research."}
    try:
        if found is None:
            found = web_find.find(q, timeout=timeout_s)
    except RuntimeError as exc:
        return {"status": "abstain", "tool": "research", "reason": "web_unreachable",
                "detail": f"Web research unavailable right now ({exc})."}
    if found.abstain or not found.passages:
        return {"status": "abstain", "tool": "research",
                "reason": found.diagnostics.get("reason") or ("no_answer_in_sources" if found.passages else "no_results"),
                "detail": f"The sources I read do not state an answer to: {q}",
                "confidence": found.confidence, "diagnostics": found.diagnostics}
    spans = [(p.text, p.title or p.url) for p in found.passages]
    agreed = found.diagnostics.get("agreed_text")
    if agreed:
        # two sites state the same value: the reply quotes the sentence that holds it, no model in between
        from core_py.voice_lines import say
        first = found.passages[0]
        line = say({"ask": q}, "grounded.quote", lang="en", source=first.title or first.url, text=agreed)
        out = {"tool": "docs", "action": "query", "grounded": "quoted", "status": "done",
               "value": line[:1].upper() + line[1:], "source": first.url}
    else:
        out = engine.from_spans(q, spans)
    if out["status"] != "done":
        return {"status": "abstain", "tool": "research", "reason": "no_answer_in_sources",
                "detail": f"The sources I read do not state an answer to: {q}",
                "confidence": found.confidence, "diagnostics": found.diagnostics}

    by_url: Dict[str, FetchedPage] = {}
    for p in found.passages:
        page = by_url.get(p.url)
        if page is None:
            page = by_url[p.url] = FetchedPage(index=len(by_url) + 1, title=p.title or p.url,
                                               url=p.url, text="", published_date=p.date)
        page.chunks.append(p.text)
    pages = list(by_url.values())
    for page in pages:
        page.text = "\n".join(page.chunks)
    sources = [{"index": pg.index, "title": pg.title, "url": pg.url, "date": pg.published_date}
               for pg in pages]
    with _CACHE_LOCK:
        _SESSION_WEB_CACHE[user or "default"] = ResearchSessionEntry(
            query=q, pages=pages, markdown=out["value"])
    return {"status": "done", "tool": "research", "query": q, "value": out["value"],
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
    """Best-effort ingest of ``md_path`` into the user's ``organ-rs`` archive."""
    try:
        docs = getattr(ctl, "docs", None)
        if isinstance(docs, dict) and docs.get("rust") is not None:
            rust = docs["rust"]
            if hasattr(rust, "ingest"):
                rust.ingest([md_path])
                return True
    except Exception:
        _fell_back()
        pass

    try:
        from organ.consumer import rust_organ  # type: ignore

        binary = rust_organ.find_binary()
        if not binary:
            return False
        data_dir = getattr(ctl, "data", None)
        archive = None
        if isinstance(data_dir, str) and data_dir:
            archive = os.path.join(data_dir, "organ")
        elif os.environ.get("REBAR_ORGAN_RS_ARCHIVE"):
            archive = os.environ["REBAR_ORGAN_RS_ARCHIVE"].strip()
        if not archive:
            return False
        os.makedirs(archive, exist_ok=True)
        proc = subprocess.run(
            [binary, "ingest", archive, md_path],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        _fell_back()
        return False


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
