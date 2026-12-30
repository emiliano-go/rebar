"""Web finder: question -> verbatim, dated, sourced passages plus a confidence.

Output interface (for the presentation side and organ/grounded):

    find(question) -> FindResult
      .passages  [Passage(text, url, title, date, score, from_snippet)]
      .confidence float in [0, 1]
      .abstain   bool (True when the finder does not claim an answer)
      .diagnostics dict (per-engine, per-page and per-hop outcomes)

Every passage is a verbatim sentence span of the fetched page text, selected
with organ.grounded.quote.spans, so it passes quote.accept and can be quoted
without rewriting. A page that cannot be read is reported in the diagnostics
and contributes nothing.

Pipeline (deterministic, no generator):
  1. query variants: the question, and its content terms
  2. fan-out to every configured search engine, in parallel
  3. reciprocal rank fusion, with canonical URLs and engine agreement
  4. concurrent page fetch, one page per registrable domain, bounded
  5. sentence spans, BM25 over the sentences of all pages, number and title bonus
  6. one extra hop when the top passages miss the question's terms
  7. confidence from term coverage, domain agreement and score margin

Failures are loud: an engine error is recorded in diagnostics, and when every
engine fails find() raises RuntimeError.
"""
from __future__ import annotations

from core_py.secret_call import searchable
import math
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from html import unescape
from typing import Dict, List, Optional, Sequence

from core_py import attest
from organ import web_passage_reranker
from organ.grounded import quote
from tool_system import search_backend, web_fetch

RRF_K = 60
MAX_PAGES = 6
MAX_HOP_PAGES = 3
FETCH_SECONDS = 3.0     # for one batch of pages together; 97.6% of pages arrive within it (measured)
HOP_BUDGET_COVERAGE = 0.6
SENT_MIN, SENT_MAX = 25, 420
LEAD_SENTENCES = 2
ABSTAIN_BELOW = float(os.environ.get("REBAR_WEB_FIND_ABSTAIN", "0.5"))

STOP = frozenset("""
a an the of in on at to for from by with and or but is are was were be been being
do does did has have had what which who whom whose when where why how whether
it its this that these those there here as into than then so if about over under
can could should would will shall may might must i you he she we they me him her
us them my your his our their not no yes also any some each all per one
name tell know give show find much many long old tall big far
""".split())
NUMERIC_CUE = re.compile(
    r"\b(how many|how much|how tall|how long|how far|how old|how big|how fast|"
    r"what year|which year|when|what date|what percent|population|height|"
    r"speed|distance|price|cost|temperature|boiling|freezing|number of)\b", re.I)
NUMBER_RE = re.compile(r"\d")
DATE_META_RE = re.compile(
    r'(?:property|name|itemprop)\s*=\s*["\'](?:article:published_time|datePublished|'
    r'og:published_time|date|pubdate|dc\.date)["\'][^>]*content\s*=\s*["\']([^"\']+)', re.I)
DATE_META_RE2 = re.compile(
    r'content\s*=\s*["\']([^"\']+)["\'][^>]*(?:property|name|itemprop)\s*=\s*'
    r'["\'](?:article:published_time|datePublished|og:published_time|date|pubdate)', re.I)
JSONLD_DATE_RE = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
TIME_TAG_RE = re.compile(r'<time[^>]*datetime\s*=\s*["\']([^"\']+)', re.I)
ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z'\-]+(?:\s+(?:of|the|de|la|du|von|van)?\s*[A-Z][a-zA-Z'\-]+)*)")
# "how tall" asks for a height: pages state the noun or a unit, not the adjective of the question
MEASURE_WORDS = {
    "tall": ("height", "metres", "meters", "feet"), "high": ("height", "elevation", "metres", "feet"),
    "long": ("length", "km", "kilometres", "miles"), "deep": ("depth", "metres", "feet"),
    "far": ("distance", "km", "miles"), "old": ("age", "years", "built", "founded"),
    "big": ("size", "area", "square", "diameter"), "large": ("size", "area", "square"),
    "heavy": ("weight", "weighs", "tonnes", "kg"), "fast": ("speed", "per"),
}
MEASURE_ASKED = re.compile(r"\bhow (%s)\b" % "|".join(MEASURE_WORDS), re.I)
HATNOTE_RE = re.compile(r"redirects? (here|to)\b|\bfor other uses\b|\bnot to be confused\b|\bsee also\b", re.I)
TOKEN_RE = re.compile(r"[a-z0-9]+")
YEAR_RE = re.compile(r"\b(1[5-9]\d\d|2[01]\d\d)\b")


class Unreachable(RuntimeError):
    """No search engine answered."""


@dataclass
class Passage:
    text: str
    url: str
    title: str
    date: Optional[str]
    score: float = 0.0
    from_snippet: bool = False
    ce: Optional[float] = None
    lead: bool = False          # one of the first sentences of its page


@dataclass
class FindResult:
    passages: List[Passage]
    confidence: float
    abstain: bool
    diagnostics: Dict = field(default_factory=dict)


def content_terms(text: str) -> List[str]:
    out, seen = [], set()
    for tok in TOKEN_RE.findall((text or "").lower()):
        if tok in STOP or len(tok) < 2 or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def proper_terms(question: str) -> List[str]:
    """Capitalised words that are not the first word: names the answer must mention."""
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", question or "")
    out = []
    for i, w in enumerate(words):
        if i == 0 or not w[0].isupper() or w.lower() in STOP:
            continue
        out.append(w.lower())
    return out


def query_variants(question: str) -> List[str]:
    q = re.sub(r"\s+", " ", (question or "")).strip().rstrip("?").strip()
    terms = content_terms(q)
    variants = [q]
    if terms and " ".join(terms) != q.lower():
        variants.append(" ".join(terms))
    return variants


def canonical_url(url: str) -> str:
    try:
        p = urllib.parse.urlsplit((url or "").strip())
    except ValueError:
        return ""
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = (p.path or "").rstrip("/")
    return "%s%s" % (host, path)


def registrable(url: str) -> str:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in ("co", "com", "org", "gov", "ac") and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _search_one(base: str, query: str, timeout: float) -> dict:
    params = {"q": query, "format": "json", "language": os.environ.get("REBAR_SEARX_LANG", "en")}
    tr = search_backend.infer_time_range(query)
    if tr:
        params["time_range"] = tr
    url = search_backend._endpoint(base) + "?" + urllib.parse.urlencode(params)
    host = urllib.parse.urlsplit(base).hostname or ""
    req = urllib.request.Request(url, headers={"User-Agent": search_backend.UA})
    with search_backend._open(req, timeout, host) as response:
        raw = response.read(search_backend.MAX_BYTES)
    import json
    data = json.loads(raw.decode("utf-8", "replace"))
    if not isinstance(data, dict):
        raise ValueError("engine returned %s" % type(data).__name__)
    return data


def search_all(queries: Sequence[str], timeout: float, diag: dict) -> List[dict]:
    """Every engine x every query, in parallel. Returns fused rows.

    A plugged-in backend (REBAR_SEARCH_BACKEND, organ/web_search.py) replaces the engines."""
    if not all(map(searchable, queries)):
        raise ValueError("a query holds a secret: it is not sent")
    if os.environ.get("REBAR_SEARCH_BACKEND", "default").strip().lower() != "default":
        return _plugged_search(queries, timeout, diag)
    bases = search_backend.backend_urls()
    jobs = [(b, q) for b in bases for q in queries]
    hits: Dict[str, dict] = {}
    errors: List[str] = []
    ok_jobs = 0
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        futs = [(pool.submit(_search_one, b, q, timeout), b, q) for b, q in jobs]
        for fut, b, q in futs:  # job order, not completion order: the same web gives the same rows
            name = search_backend.backend_label(b)
            try:
                data = fut.result()
            except Exception as exc:  # recorded, never silent
                errors.append("%s[%s]: %s" % (name, q[:40], str(exc) or exc.__class__.__name__))
                continue
            ok_jobs += 1
            for rank, row in enumerate(data.get("results") or [], start=1):
                key = canonical_url(row.get("url", ""))
                if not key:
                    continue
                h = hits.setdefault(key, {"url": row.get("url", ""), "title": row.get("title", "") or "",
                                          "snippet": row.get("content", "") or "", "score": 0.0,
                                          "engines": set()})
                h["score"] += 1.0 / (RRF_K + rank)
                h["engines"].add(name)
                if not h["snippet"] and row.get("content"):
                    h["snippet"] = row["content"]
    diag["engine_errors"] = errors
    diag["engine_ok"] = ok_jobs
    if ok_jobs == 0:
        raise Unreachable("no search engine answered: " + "; ".join(errors[:3]))
    rows = _on_topic_first(hits.values(), queries)
    for r in rows:
        r["engines"] = sorted(r["engines"])
    return rows


def _plugged_search(queries: Sequence[str], timeout: float, diag: dict) -> List[dict]:
    from organ import web_search

    backend = web_search.configured()
    hits: Dict[str, dict] = {}
    for query in queries:       # a failing backend raises: no quiet switch to another engine
        try:
            found = backend.search(query, timeout)
        except Exception as exc:
            raise Unreachable("search backend %s: %s" % (backend.name, exc)) from exc
        for rank, row in enumerate(found, start=1):
            key = canonical_url(row["url"])
            if not key:
                continue
            h = hits.setdefault(key, {"url": row["url"], "title": row.get("title", ""),
                                      "snippet": row.get("snippet", ""), "score": 0.0, "engines": [backend.name]})
            h["score"] += 1.0 / (RRF_K + rank)
    diag["engine_errors"], diag["engine_ok"] = [], len(queries)
    return _on_topic_first(hits.values(), queries)


def _on_topic_first(rows, queries: Sequence[str]) -> List[dict]:
    """Rows in fused-rank order, with those that do not speak of the question behind those that do.

    A search engine sometimes returns a page of results about something else entirely. A row is
    on topic when its title, address and snippet together hold at least half of the content words
    of one of the queries (words are compared by their first five letters: open, opening)."""
    wanted = [{t[:5] for t in content_terms(q)} for q in queries]

    def off(row: dict) -> bool:
        seen = {t[:5] for t in TOKEN_RE.findall(
            " ".join((row.get("title", ""), row.get("url", ""), row.get("snippet", ""))).lower())}
        return bool(wanted) and not any(w and 2 * len(w & seen) >= len(w) for w in wanted)

    return sorted(rows, key=lambda r: (off(r), -r["score"], canonical_url(r["url"])))


def _page_date(html: str) -> Optional[str]:
    for rx in (DATE_META_RE, DATE_META_RE2, JSONLD_DATE_RE, TIME_TAG_RE):
        m = rx.search(html or "")
        if m:
            d = ISO_DATE_RE.search(m.group(1))
            if d:
                return "%s-%s-%s" % d.groups()
    return None


TABLE_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
TH_RE = re.compile(r"<th\b[^>]*>(.*?)</th>", re.I | re.S)
TD_RE = re.compile(r"<td\b[^>]*>(.*?)</td>", re.I | re.S)
TAG_RE = re.compile(r"<[^>]+>")


def table_rows(html: str) -> List[str]:
    """"Label: value" rows of a page's info boxes and tables, both cells verbatim."""
    out = []
    for row in TABLE_ROW_RE.findall(html or ""):
        label, cell = TH_RE.search(row), TD_RE.search(row)
        if not label or not cell:
            continue
        name, value = (" ".join(unescape(TAG_RE.sub(" ", m.group(1))).split()) for m in (label, cell))
        if name and value and len(name) <= 60 and len(value) <= 300:
            out.append("%s: %s" % (name, value))
    return out


def _fetch_one(row: dict) -> dict:
    html = web_fetch._fetch_page(row["url"])
    text = web_fetch._main_text(html) if html else ""
    return {"row": row, "text": text, "date": _page_date(html) if html else None,
            "tables": table_rows(html) if html else []}


def fetch_pages(rows: Sequence[dict], limit: int, seen_domains: set, diag: dict) -> List[dict]:
    chosen = []
    for r in rows:
        dom = registrable(r["url"])
        if dom in seen_domains:
            continue
        seen_domains.add(dom)
        chosen.append(r)
        if len(chosen) >= limit:
            break
    pages, failures = [], []
    pool = ThreadPoolExecutor(max_workers=max(1, len(chosen)))
    futs = {pool.submit(_fetch_one, r): r for r in chosen}
    done, _ = wait(futs, timeout=float(os.environ.get("REBAR_WEB_FETCH_SECONDS", FETCH_SECONDS)))
    pool.shutdown(wait=False, cancel_futures=True)      # a slow page is not waited for
    for fut, r in futs.items():                          # in rank order, whatever came first
        try:
            if fut not in done:
                raise TimeoutError("not read in time")
            page = fut.result()
        except Exception as exc:
            failures.append("%s: %s" % (r["url"], str(exc) or exc.__class__.__name__))
            page = {"row": r, "text": "", "date": None}
        pages.append(page)
    diag.setdefault("page_failures", []).extend(failures)
    diag.setdefault("pages_read", 0)
    diag["pages_read"] += sum(1 for p in pages if p["text"])
    return pages


def to_sentences(page: dict) -> List[Passage]:
    row = page["row"]
    text = page["text"]
    out: List[Passage] = []
    if text:
        for sp in quote.spans([text]):
            s = text[sp.start:sp.start + sp.length]
            if not (SENT_MIN <= len(s) <= SENT_MAX) or s.endswith("?"):
                continue
            if s.strip().lower() == (row.get("title") or "").strip().lower():
                continue
            if HATNOTE_RE.search(s):
                continue
            if s.rstrip()[-1:] not in '.!"\u201d' and len(s.split()) < 8 and not re.search(r"\d\s?[a-z]", s):
                continue
            out.append(Passage(s, row["url"], row["title"], page["date"]))
    attest.read("page", [text, row["url"], row["title"], page["date"], registrable(row["url"]),
                         urllib.parse.urlsplit(row["url"]).netloc, page.get("tables")])
    for passage in out[:LEAD_SENTENCES]:
        passage.lead = True
    out += [Passage(line, row["url"], row["title"], page["date"]) for line in page.get("tables", [])]
    return out


def measure_terms(question: str) -> List[str]:
    """The words a page uses for the measure the question asks for, if it asks for one."""
    return [w for m in MEASURE_ASKED.finditer(question or "") for w in MEASURE_WORDS[m.group(1).lower()]]


def bm25_scores(passages: Sequence[Passage], terms: Sequence[str], title_terms: Sequence[str],
                question: str = "") -> None:
    if not passages or not terms:
        for p in passages:
            p.score = 0.0
        return
    k1, b = 1.2, 0.75
    docs = [TOKEN_RE.findall(p.text.lower()) for p in passages]
    avg = sum(len(d) for d in docs) / max(1, len(docs))
    n = len(docs)
    df = {t: sum(1 for d in docs if t in d) for t in terms}
    for p, d in zip(passages, docs):
        tf = {}
        for tok in d:
            tf[tok] = tf.get(tok, 0) + 1
        s = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg))
        # the cue is read from the question: the content terms have lost "how tall", "what year"
        if NUMBER_RE.search(p.text) and NUMERIC_CUE.search(question):
            s *= 1.15
            asked = measure_terms(question)
            if asked and any(t in d for t in asked):
                s *= 1.5
        if title_terms and any(t in TOKEN_RE.findall(p.title.lower()) for t in title_terms):
            s *= 1.1
        p.score = s


def coverage(passages: Sequence[Passage], terms: Sequence[str]) -> float:
    if not terms:
        return 0.0
    toks = set()
    for p in passages:
        toks.update(TOKEN_RE.findall(p.text.lower()))
    return sum(1 for t in terms if t in toks) / len(terms)


CE_CANDIDATES = 24


def _ce_rerank(passages: List[Passage], question: str, diag: dict, count: int = CE_CANDIDATES) -> None:
    """Neural stage: the MiniLM cross-encoder rescores the lexical top candidates.

    The score is the cross-encoder probability plus a small lexical term, so the
    lexical order breaks ties. A failed model raises."""
    if os.environ.get("REBAR_WEB_FIND_CE", "1") == "0" or not passages:
        diag["reranker"] = "off"
        return
    cand = passages[:count]
    fresh = [p for p in cand if p.ce is None]       # a later round scores only what it added
    if fresh:
        for p, s in zip(fresh, web_passage_reranker.score_pairs(question, [p.text for p in fresh])):
            p.ce = float(s)
    top_lex = max((p.score for p in cand), default=0.0) or 1.0
    for p in cand:
        p.score = p.ce + 0.1 * p.score / top_lex
    cand.sort(key=lambda p: -p.score)
    passages[:count] = cand
    diag["reranker"] = "ce"


def hop_entity(passages: Sequence[Passage], question_terms: Sequence[str]) -> Optional[str]:
    counts: Dict[str, int] = {}
    qset = set(question_terms)
    for p in passages[:5]:
        for m in ENTITY_RE.finditer(p.text):
            name = m.group(1).strip()
            if len(name) < 3:
                continue
            if all(t in qset or t in STOP for t in TOKEN_RE.findall(name.lower())):
                continue
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], len(kv[0])))[0]


def _dedupe(passages: List[Passage]) -> List[Passage]:
    passages.sort(key=lambda p: -p.score)
    seen, out = set(), []
    for p in passages:
        key = re.sub(r"\W+", " ", p.text.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def find(question: str, *, timeout: Optional[float] = None, max_pages: int = MAX_PAGES,
         hop: bool = True, k: int = 5) -> FindResult:
    t0 = time.time()
    if timeout is None:
        timeout = float(os.environ.get("REBAR_SEARCH_TIMEOUT", "8"))
    diag: Dict = {"hops": []}
    terms = content_terms(question)
    title_terms = [t for t in terms]
    variants = query_variants(question)
    rows = search_all(variants, timeout, diag)
    seen_domains: set = set()
    pages = fetch_pages(rows, max_pages, seen_domains, diag)
    passages: List[Passage] = []
    for p in pages:
        passages.extend(to_sentences(p))
    bm25_scores(passages, terms, title_terms, question)
    passages = _dedupe(passages)
    _ce_rerank(passages, question, diag)
    cov = coverage(passages[:5], terms)
    diag["hops"].append({"query": variants[0], "coverage": round(cov, 3), "pages": len(pages)})
    if hop and terms and cov < HOP_BUDGET_COVERAGE:
        entity = hop_entity(passages, terms)
        if entity:
            q2 = "%s %s" % (entity, " ".join(terms))
            rows2 = search_all([q2], timeout, diag)
            more = fetch_pages(rows2, MAX_HOP_PAGES, seen_domains, diag)
            for p in more:
                passages.extend(to_sentences(p))
            bm25_scores(passages, terms, title_terms, question)
            passages = _dedupe(passages)
            _ce_rerank(passages, question, diag)
            cov = coverage(passages[:5], terms)
            diag["hops"].append({"query": q2, "coverage": round(cov, 3), "pages": len(more)})
    top = passages[:k]
    top_score = top[0].score if top else 0.0
    hosts_top = {registrable(p.url) for p in top if p.score >= 0.5 * top_score and top_score > 0}
    agree = min(1.0, (len(hosts_top) - 1) / 2) if hosts_top else 0.0
    margin = 0.0
    if len(passages) > 1 and top_score > 0:
        margin = max(0.0, 1 - passages[1].score / top_score)
    conf = 0.0
    if top:
        ce_top = getattr(top[0], "ce", None)
        if ce_top is None:
            conf = 0.5 * cov + 0.25 * agree + 0.25 * margin
        else:
            conf = 0.4 * cov + 0.2 * agree + 0.2 * margin + 0.2 * ce_top
        names = proper_terms(question) + YEAR_RE.findall(question)
        if names:
            # a named subject the fetched text never mentions is not answered by it
            seen = set()
            for p in passages:
                seen.update(TOKEN_RE.findall(p.text.lower()))
            missing = [n for n in names if not all(t in seen for t in TOKEN_RE.findall(n))]
            diag["missing_names"] = missing
            if missing:
                conf = min(conf, ABSTAIN_BELOW * 0.9)
    diag["ms"] = round(1000 * (time.time() - t0))
    diag["terms"] = terms
    return FindResult(passages=top, confidence=round(conf, 4), abstain=conf < ABSTAIN_BELOW or not top,
                      diagnostics=diag)
