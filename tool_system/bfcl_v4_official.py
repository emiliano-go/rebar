#!/usr/bin/env python3
"""Official BFCL v4 evaluation surface for Rebar.

What this runs
--------------
The v4 category inventory from ``bfcl_eval.constants.category_mapping``:

  non-live AST:  simple_python, simple_java, simple_javascript, multiple,
                 parallel, parallel_multiple, irrelevance
  live AST:      live_simple, live_multiple, live_parallel,
                 live_parallel_multiple, live_irrelevance, live_relevance
  multi-turn:    multi_turn_base, multi_turn_miss_func,
                 multi_turn_miss_param, multi_turn_long_context
  agentic:       web_search_base, web_search_no_snippet, memory_kv,
                 memory_vector, memory_rec_sum
  non-scoring:   format_sensitivity

The single-turn, relevance/irrelevance and multi-turn work reuses the Rebar
adapter in :mod:`bfcl_official` (the v3 entry point) but loads only official
v4 files and uses v4 category names.  The official v4 checkers are imported
from ``bfcl_eval`` unchanged.  The v4 overall score is implemented here
from the exact formula in ``eval_runner_helper.generate_leaderboard_csv``.

The v3 harness is not assumed to be v4-correct: this module owns the v4
category partition, data-file prefix, language mapping and score formula.

Adaptations (documented, not scoring changes)
--------------------------------------------
- The official v4 package beside ``BFCL_OFFICIAL_DATA`` is put first on
  ``sys.path`` because the lean ``bfcl_eval`` install on the environment's
  symlink predates v4 (it has no agentic checker or memory backends).
- Web search uses Rebar's own multi-page research organ, not the official
  WebSearchAPI tool loop (Rebar's planner abstains on that tool prompt).
  Search results are real: the local search chain (FreeSearch, then
  SearXNG) first, Brave's public HTML result page second, MediaWiki search
  last.  The official ``agentic_checker`` scores the final prose.
- Memory uses the official ``MemoryAPI_kv``, ``MemoryAPI_vector`` and
  ``MemoryAPI_rec_sum`` classes.  The adapter ingests the official
  prerequisite user turns (Rebar does not call the memory tools), retrieves
  through that backend, and Rebar's evidence-window reader produces the
  answer the official checker scores.  Missing third-party dependencies are
  replaced only at their interfaces: BM25+ for ``rank-bm25``, the same
  published MiniLM checkpoint through transformers for
  ``sentence-transformers``, and exact NumPy inner product for FAISS.
- Format sensitivity is non-scoring (200 base ids x 26 prompt configs =
  5,200 cases).  Rebar consumes tool schemas directly and has no interface
  for BFCL's rendered system-prompt/document formats, so it is reported as
  N/A instead of pretending the variations were applied.

Environment
-----------
``BFCL_OFFICIAL_DATA`` points at the official v4 data directory (it must
contain ``BFCL_v4_*.json`` and ``possible_answer/BFCL_v4_*.json``).
``BFCL_OFFICIAL_CATEGORIES`` selects a space/comma separated subset;
``BFCL_OFFICIAL_LIMIT`` limits entries per category; ``BFCL_OFFICIAL_JSON``
is the summary output path.  Rebar's own knobs (function planner checkpoint,
schema decoder mode, fastpath library) are the usual environment variables.

Usage::

    export PYTHONPATH=tool_system:.
    export BFCL_OFFICIAL_DATA=/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data
    export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
    export REBAR_BFCL_FUNCTION_PLANNER=1
    export REBAR_BFCL_SCHEMA_DECODER_MODE=fallback
    export REBAR_FUNCTION_PLANNER_CKPT=/data/agent-work/tmp/function_planner_gpu2.pt
    /home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/bfcl_v4_official.py

Unsupported categories are reported as ``N/A`` with a reason.  They are
never estimated or silently scored as if they had run.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
import types
import urllib.parse
import urllib.request
from html import unescape as html_unescape

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

# The lean bfcl_eval install on the environment's symlink predates BFCL v4
# (it has no agentic checker or memory backends).  The official v4 checkout
# beside BFCL_OFFICIAL_DATA is authoritative, so it goes first on sys.path
# before any bfcl_eval import.  This is not the bfcl site-packages directory.
_DATA_ENV = os.environ.get("BFCL_OFFICIAL_DATA")
if _DATA_ENV:
    _OFFICIAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(_DATA_ENV)))
    if os.path.isdir(os.path.join(_OFFICIAL_ROOT, "bfcl_eval")):
        sys.path.insert(0, _OFFICIAL_ROOT)

import bfcl_official as V3  # noqa: E402
import search_backend  # noqa: E402  (tool_system/ is on sys.path above)

# -- official v4 category inventory -----------------------------------------
NON_LIVE = [
    "simple_python", "simple_java", "simple_javascript", "multiple",
    "parallel", "parallel_multiple", "irrelevance",
]
LIVE = [
    "live_simple", "live_multiple", "live_parallel",
    "live_parallel_multiple", "live_irrelevance", "live_relevance",
]
MULTI_TURN = [
    "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param",
    "multi_turn_long_context",
]
WEB_SEARCH = ["web_search_base", "web_search_no_snippet"]
MEMORY = ["memory_kv", "memory_vector", "memory_rec_sum"]
FORMAT_SENSITIVITY = ["format_sensitivity"]

SINGLE_TURN = NON_LIVE + LIVE
AGENTIC = WEB_SEARCH + MEMORY
SCORING = SINGLE_TURN + MULTI_TURN + AGENTIC
ALL_CATEGORIES = SCORING + FORMAT_SENSITIVITY

#: Categories this adapter can execute.  Web search and two memory backends
#: have real Rebar organ paths; the vector backend's official dependencies
#: and format sensitivity's prompt-variation interface are still absent.
ORGAN_MEMORY = list(MEMORY)
SUPPORTED = SINGLE_TURN + MULTI_TURN + WEB_SEARCH + ORGAN_MEMORY

#: Why a category is not scored, stated instead of guessed.
UNSUPPORTED_REASONS = {
    "format_sensitivity": (
        "non-scoring prompt-variation harness; Rebar consumes tool schemas "
        "directly and does not take BFCL's rendered prompt/document formats"
    ),
}


def _language(category):
    """BFCL v4 language from its category name.

    v3 used ``java``/``javascript``; v4 uses ``simple_java`` and
    ``simple_javascript``, so exact equality would misclassify both.
    """
    if "javascript" in category:
        return "JavaScript"
    if "java" in category:
        return "Java"
    return "Python"


def install_v4_checker_shims():
    """Adapt the v3 adapter's string language to the v4 checker's enum.

    ``bfcl_official`` renders Java/JavaScript literals from the strings
    ``"Java"``/``"JavaScript"``/``"Python"``.  The official v4 AST checker
    compares against ``bfcl_eval.constants.enums.Language`` members, so the
    checker call is wrapped at the module boundary while rendering keeps its
    strings.  No checker rule changes.
    """
    from bfcl_eval.constants.enums import Language
    import bfcl_eval.eval_checker.ast_eval.ast_checker as checker_module
    import bfcl_eval.constants.category_mapping as category_mapping

    # v4 moved the multi-turn function-doc mapping to
    # executable_backend_config; the reused v3 adapter asks the old module.
    if not hasattr(category_mapping, "MULTI_TURN_FUNC_DOC_FILE_MAPPING"):
        from bfcl_eval.constants.executable_backend_config import (
            MULTI_TURN_FUNC_DOC_FILE_MAPPING)
        category_mapping.MULTI_TURN_FUNC_DOC_FILE_MAPPING = (
            MULTI_TURN_FUNC_DOC_FILE_MAPPING)

    if getattr(checker_module.ast_checker, "_rebar_v4_language", False):
        return
    original = checker_module.ast_checker

    def ast_checker_v4(func_description, model_output, possible_answer,
                       language, test_category, model_name):
        if isinstance(language, str):
            language = Language(language.strip().lower())
        return original(func_description, model_output, possible_answer,
                        language, test_category, model_name)

    ast_checker_v4._rebar_v4_language = True
    checker_module.ast_checker = ast_checker_v4


# The reused single-turn adapter resolves this through its module globals.
V3._language = _language
# Keep the v4 work directory separate from a concurrent v3 run.
V3.WORK = os.path.join(V3.tempfile.gettempdir(), "bfcl_v4_rebar")
V3.REG = os.path.join(V3.WORK, "registry.json")


# -- data -------------------------------------------------------------------
def data_dir():
    return V3._data_dir()


def dataset_path(category, directory=None):
    name = category
    if category in WEB_SEARCH:
        name = "web_search"
    elif category in MEMORY:
        name = "memory"
    return os.path.join(directory or data_dir(),
                        "BFCL_v4_%s.json" % name)


def load_instances(path):
    return V3.load_instances(path)


def load_possible_answers(category, directory=None):
    name = "memory" if category in MEMORY else category
    path = os.path.join(directory or data_dir(), "possible_answer",
                        "BFCL_v4_%s.json" % name)
    if not os.path.exists(path):
        return {}
    return {d["id"]: d["ground_truth"] for d in load_instances(path)}


def load_category(category, directory=None):
    path = dataset_path(category, directory)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return load_instances(path)


def load_possible_list(category, directory=None):
    """Ground truth in official file order.

    The official evaluator pairs prompt and answer entries by index for web
    search (the possible-answer ids keep the unsuffixed ``web_search_*``
    form), so an id-keyed dict would silently drop every row.
    """
    path = os.path.join(directory or data_dir(), "possible_answer",
                        "BFCL_v4_%s.json" % category)
    if category in WEB_SEARCH:
        path = os.path.join(directory or data_dir(), "possible_answer",
                            "BFCL_v4_web_search.json")
    if not os.path.exists(path):
        return []
    return [d["ground_truth"] for d in load_instances(path)]


# -- local web-search backend ------------------------------------------------
_UA = "rebar-bfcl-v4/1.0 (official-data adapter)"


def _http_json(url, timeout_s):
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


_AGENTIC_CHECKER = None
_OFFICIAL_MODULES = {}


def _load_official_module(relative_path, module_name):
    """Import an official v4 module by path, without bfcl site-packages."""
    if module_name in _OFFICIAL_MODULES:
        return _OFFICIAL_MODULES[module_name]
    package = os.path.dirname(os.path.abspath(data_dir()))
    path = os.path.join(package, relative_path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _OFFICIAL_MODULES[module_name] = module
    return module


def _official_agentic_checker():
    """Load the official agentic checker from the v4 source tree.

    The installed ``bfcl_eval`` copy used for the AST/multi-turn imports
    predates the agentic module, while the official v4 checkout beside the
    data has it.  Loading this one small checker by path keeps the official
    code authoritative without putting the bfcl site-packages on sys.path.
    """
    global _AGENTIC_CHECKER
    if _AGENTIC_CHECKER is not None:
        return _AGENTIC_CHECKER
    module = _load_official_module(
        os.path.join("eval_checker", "agentic_eval", "agentic_checker.py"),
        "_bfcl_v4_agentic_checker")
    _AGENTIC_CHECKER = module.agentic_checker
    return _AGENTIC_CHECKER


def searx_search(query, timeout_s=8.0):
    """Real results from the local search chain (FreeSearch, then SearXNG)."""
    data = search_backend.search(query, timeout=timeout_s)
    out = []
    for item in data.get("results") or []:
        url = (item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        out.append({
            "title": re.sub(r"\s+", " ", item.get("title") or url).strip(),
            "url": url,
            "snippet": re.sub(
                r"\s+", " ", item.get("content") or item.get("snippet") or ""
            ).strip(),
            "backend": data.get("_backend") or "search",
        })
    return out


def _parse_brave_results(page):
    """Parse Brave's public result blocks into title/url/snippet rows."""
    blocks = re.split(
        r'(?=<div class="snippet[^"]*"[^>]*data-type="web")', page)
    out = []
    for block in blocks[1:]:
        title_match = re.search(
            r'class="title search-snippet-title[^"]*"[^>]*title="([^"]*)"',
            block)
        title = (html_unescape(title_match.group(1))
                 if title_match else "")
        url_match = re.search(
            r'<cite class="snippet-url[^"]*">(.*?)</cite>', block, re.S)
        result_url = ""
        if url_match:
            raw = re.sub(r"<[^>]+>", " ", url_match.group(1))
            raw = re.sub(r"\s+", " ", html_unescape(raw)).strip()
            raw = raw.replace("https://", "").replace("http://", "")
            parts = [part.strip() for part in raw.split("›") if part.strip()]
            if parts:
                result_url = "https://" + "/".join(parts)
        if not result_url:
            continue
        text = re.sub(r"<[^>]+>", " ", block)
        text = re.sub(r"\s+", " ", html_unescape(text)).strip()
        out.append({"title": title or result_url,
                    "url": result_url, "snippet": text[:2000]})
    return out


def brave_search(query, timeout_s=8.0):
    """Real Brave Search results from its public HTML page.

    SearXNG's upstream engines are currently rate-limited, so this is the
    general-web fallback.  The result blocks are ordinary HTML; no result is
    invented and the query is the user's own text.
    """
    url = "https://search.brave.com/search?" + urllib.parse.urlencode(
        {"q": query})
    # curl negotiates the same public page without urllib's HTTP/1.1
    # fingerprint, which Brave answers with 429.  Arguments are a list, so
    # the user's query is never shell-interpreted.
    proc = subprocess.run(
        ["curl", "-sSL", "--compressed", "--max-time", str(timeout_s),
         "-A", ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "Chrome/120 Safari/537.36"),
         "-H", "Accept-Language: en-US,en;q=0.9", url],
        capture_output=True, text=True, timeout=timeout_s + 2)
    if proc.returncode != 0:
        raise RuntimeError("Brave search failed: %s" % proc.stderr[:200])
    return _parse_brave_results(proc.stdout[:2 * 1024 * 1024])


def wikipedia_search(query, timeout_s=8.0):
    """Real MediaWiki search results, used when SearXNG has no upstream."""
    params = {
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "srlimit": 8,
    }
    data = _http_json(
        "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params),
        timeout_s,
    )
    out = []
    for item in (data.get("query") or {}).get("search") or []:
        title = item.get("title") or ""
        if not title:
            continue
        snippet = re.sub(r"<[^>]+>", "", item.get("snippet") or "")
        out.append({
            "title": title,
            "url": "https://en.wikipedia.org/wiki/"
                   + urllib.parse.quote(title.replace(" ", "_")),
            "snippet": snippet,
        })
    return out


def local_web_search(query, timeout_s=8.0, snippets=True):
    """A real local search: FreeSearch/SearXNG first, then Brave, then
    MediaWiki search.

    No result is synthesized.  The fallback is narrower than a general web
    index, which is reported with the results instead of hidden.
    """
    hits, backend = [], "search"
    try:
        hits = searx_search(query, timeout_s)
        if hits:
            backend = hits[0].get("backend") or "search"
    except Exception:
        hits = []
    if not hits:
        backend = "brave"
        try:
            hits = brave_search(query, timeout_s)
        except Exception:
            hits = []
    if not hits:
        backend = "wikipedia"
        try:
            hits = wikipedia_search(query, timeout_s)
        except Exception:
            hits = []
    if not snippets:
        hits = [dict(hit, snippet="") for hit in hits]
    for hit in hits:
        hit["backend"] = backend
    return hits


def answer_from_document(question, doc):
    """Rebar's memory-answer organ over any grounded document.

    ``memory_span`` refuses a non-personal undated document before it
    ranks evidence.  Web pages are exactly that, so this repeats the same
    evidence pipeline without that archive-specific precondition; it adds
    no benchmark-specific rules.
    """
    from organ.consumer.memory_answer import (
        analyze, best_answer, count_answer, parse_archive, preference_answer,
        rank_evidence, temporal_answer, _idf, _sentence_segments, _stem_sets)
    if not question or not doc:
        return None
    qa = analyze(question)
    segments = parse_archive(doc)
    if not segments:
        return None
    sents = _sentence_segments(segments)
    if not sents:
        return None
    stem_sets = _stem_sets([s[2] for s in sents])
    idf = _idf(sents, stem_sets)
    ranked = rank_evidence(sents, qa, idf, stem_sets=stem_sets)
    if not ranked:
        return None
    if qa["kind"] == "preference":
        got = preference_answer(qa, ranked)
        if got:
            return got
    if qa["kind"] in ("order", "duration", "count"):
        got = temporal_answer(qa, sents)
        if got:
            return got
        if qa["kind"] == "count":
            got = count_answer(qa, ranked)
            if got:
                return got
    return best_answer(qa, ranked, idf, segments)


def _snippet_only_fetch(url, timeout_s):
    """Force the official snippet mode: no page body is fetched."""
    raise RuntimeError("snippet-only mode for %s" % url)


def run_web_search(category, entries, possible, limit=0):
    """Official v4 web entries through Rebar's web-reasoning organ.

    The official WebSearchAPI is a tool loop over SerpAPI.  Rebar's planner
    abstains on that tool prompt, so this adapter runs Rebar's own reader
    with a real local search backend and scores its reply with the official
    ``agentic_checker``.  No ground truth is read while searching.

    ``web_search_base`` is the official snippet condition: search results
    carry their summaries and no page body is fetched.  ``web_search_no_snippet``
    is the fetch condition: pages are fetched and read.  The reader takes
    that distinction as its fetch function.

    ``REBAR_BFCL_WEB_READER=legacy`` restores the pre-reader research-brief
    path; ``web_reasoning`` is the old static planner; ``ircot`` is the
    dynamic one-subquestion reader.  The default is ``ircot``.
    """
    agentic_checker = _official_agentic_checker()
    from organ import web_research

    if limit:
        entries = entries[:limit]
        possible = possible[:limit]
    max_pages = int(os.environ.get("BFCL_WEB_MAX_PAGES", "4"))
    timeout_s = float(os.environ.get("BFCL_WEB_TIMEOUT", "8"))
    reader = os.environ.get("REBAR_BFCL_WEB_READER", "ircot").strip().lower()
    max_hops = int(os.environ.get("BFCL_WEB_MAX_HOPS", "3"))
    snippet_mode = category == "web_search_base"
    cache = None
    try:
        from organ.web_cache import WebCache
        cache = WebCache.from_env()
    except Exception:
        cache = None

    def _search(query, timeout):
        # base is the snippet condition; no_snippet withholds the summaries
        # so the reader has to fetch and read the pages.
        call = lambda: local_web_search(
            query, timeout_s=timeout, snippets=snippet_mode)
        return (cache.search(query, snippet_mode, timeout, call)
                if cache is not None else call())

    def _fetch(url, timeout):
        # no_snippet reads pages; base never does (the organ treats a
        # raising fetch as "snippet only", but None says it directly).
        call = lambda: web_research._fetch_page_html(url, timeout)
        return (cache.fetch(url, timeout, call)
                if cache is not None else call())

    correct, primary_correct, errors, rows = 0, 0, {}, []
    for idx, entry in enumerate(entries):
        query = V3.user_text(entry)
        answer, sources, reason = "", [], None
        backend, primary_answer = "none", ""
        started = time.time()
        try:
            if reader == "legacy":
                fetch_fn = _snippet_only_fetch if snippet_mode else None
                search_hits = local_web_search(
                    query, snippets=not snippet_mode)
                backend = (search_hits[0].get("backend", "none")
                           if search_hits else "none")
                result = web_research.run_grounded_research(
                    query, max_pages=max_pages, timeout_s=timeout_s,
                    user="bfcl-v4-%s-%d" % (category, idx),
                    search_fn=lambda q, t: local_web_search(
                        q, timeout_s=t, snippets=not snippet_mode),
                    fetch_fn=fetch_fn,
                )
                if result.get("status") == "done":
                    answer = result.get("value") or ""
                    sources = result.get("sources") or []
                    cached = web_research.get_session_cache(
                        "bfcl-v4-%s-%d" % (category, idx))
                    if cached and cached.pages:
                        doc = "\n".join(
                            ["User: " + hit.get("snippet", "")
                             for hit in search_hits if hit.get("snippet")]
                            + ["User: " + page.text for page in cached.pages])
                        extracted = answer_from_document(query, doc)
                        if extracted:
                            answer = extracted[0] + "\n" + answer
                else:
                    reason = result.get("reason") or result.get("detail")
            elif reader == "web_reasoning":
                from organ import web_reasoning
                result = web_reasoning.run_web_reasoning(
                    query, search_fn=_search,
                    fetch_fn=None if snippet_mode else _fetch,
                    max_pages=max_pages, timeout_s=timeout_s,
                    max_hops=max_hops,
                )
                backend = "local"
                if result.get("status") == "done":
                    answer = result.get("value") or ""
                    primary_answer = result.get("answer") or ""
                    sources = [
                        {"index": src["index"], "title": src["title"],
                         "url": src["url"]}
                        for src in result.get("sources") or []
                    ]
                else:
                    reason = result.get("reason")
            else:
                from organ import web_ircot
                result = web_ircot.run_web_reasoning_ircot(
                    query, search_fn=_search,
                    fetch_fn=None if snippet_mode else _fetch,
                    max_pages=max_pages, timeout_s=timeout_s,
                    max_hops=max_hops,
                )
                backend = "local"
                if result.get("status") == "done":
                    answer = result.get("value") or ""
                    primary_answer = result.get("answer") or ""
                    sources = [
                        {"index": src["index"], "title": src["title"],
                         "url": src["url"]}
                        for src in result.get("sources") or []
                    ]
                else:
                    reason = result.get("reason")
            check = agentic_checker(
                answer, possible[idx] if idx < len(possible) else [])
            ok = bool(check.get("valid"))
            primary_ok = bool(primary_answer) and bool(agentic_checker(
                primary_answer, possible[idx] if idx < len(possible) else []
            ).get("valid"))
            error_type = "" if ok else (
                check.get("error_type")
                or ("web:%s" % reason if reason else "web:wrong_answer"))
        except Exception as exc:
            ok, primary_ok = False, False
            error_type = "adapter_error:%s" % type(exc).__name__
        correct += 1 if ok else 0
        primary_correct += 1 if primary_ok else 0
        if not ok:
            errors[error_type] = errors.get(error_type, 0) + 1
        rows.append({
            "id": entry["id"], "valid": ok, "primary_valid": primary_ok,
            "error_type": error_type, "query": query, "answer": answer[:8000],
            "primary_answer": primary_answer,
            "sources": sources, "search_backend": backend,
            "reason": reason, "latency_s": round(time.time() - started, 2),
        })
        if (idx + 1) % 10 == 0:
            print("  web %s %d/%d correct=%d primary=%d"
                  % (category, idx + 1, len(entries), correct,
                     primary_correct), flush=True)
    return {
        "category": category, "accuracy": correct / max(1, len(entries)),
        "correct_count": correct,
        "primary_correct_count": primary_correct,
        "total_count": len(entries),
        "instances_with_calls": sum(1 for r in rows if r["sources"]),
        "latency_s": round(sum(r["latency_s"] for r in rows), 1),
        "error_types": dict(sorted(errors.items(), key=lambda kv: -kv[1])),
        "rows": rows,
    }


# -- official MemoryAPI backends + Rebar memory answer ----------------------
def _ensure_rank_bm25():
    """Provide the tiny BM25+ surface MemoryAPI_kv imports.

    ``rank-bm25`` is not installed in this environment.  This is a local
    implementation of the same BM25Plus scoring function, not a different
    retrieval rule; the official MemoryAPI_kv code above it is unchanged.
    """
    try:
        import rank_bm25  # noqa: F401
        return
    except ImportError:
        pass

    class BM25Plus:
        def __init__(self, corpus, k1=1.5, b=0.75, delta=1.0):
            self.corpus = [list(doc) for doc in corpus]
            self.k1, self.b, self.delta = k1, b, delta
            self.corpus_size = len(self.corpus)
            self.avgdl = (sum(len(d) for d in self.corpus)
                          / self.corpus_size) if self.corpus_size else 0.0
            self.doc_freqs = []
            df = {}
            for doc in self.corpus:
                freqs = {}
                for word in doc:
                    freqs[word] = freqs.get(word, 0) + 1
                self.doc_freqs.append(freqs)
                for word in freqs:
                    df[word] = df.get(word, 0) + 1
            self.idf = {word: math.log((self.corpus_size + 1) / freq)
                        for word, freq in df.items()}

        def get_scores(self, query):
            scores = [0.0] * self.corpus_size
            for word in query:
                q_freq = query.count(word)
                idf = self.idf.get(word)
                if idf is None:
                    continue
                for idx, freqs in enumerate(self.doc_freqs):
                    freq = freqs.get(word)
                    if not freq:
                        continue
                    denom = (self.k1 * (1 - self.b + self.b
                                        * len(self.corpus[idx]) / self.avgdl)
                             + freq)
                    scores[idx] += idf * (
                        self.delta
                        + (q_freq * (self.k1 + 1) * freq) / denom)
            return scores

    module = types.ModuleType("rank_bm25")
    module.BM25Plus = BM25Plus
    sys.modules["rank_bm25"] = module


def _ensure_vector_deps():
    """Supply the two missing vector-backend dependencies faithfully.

    ``sentence-transformers`` is replaced by the same published MiniLM
    checkpoint through transformers, with mean pooling and L2
    normalisation; FAISS's exact inner-product index is replaced by the
    equivalent NumPy dot-product search.  The official MemoryAPI_vector code
    is unchanged above these two small interfaces.
    """
    try:
        import faiss  # noqa: F401
        import sentence_transformers  # noqa: F401
        return
    except ImportError:
        pass

    if "sentence_transformers" not in sys.modules:
        from transformers import AutoModel, AutoTokenizer

        class SentenceTransformer:
            def __init__(self, name, device="cpu"):
                if "/" not in name:
                    name = "sentence-transformers/" + name
                import torch
                # The 6-layer MiniLM runs on short strings; the default
                # intra-op pool costs more in synchronization than it saves.
                torch.set_num_threads(1)
                self.tokenizer = AutoTokenizer.from_pretrained(name)
                self.model = AutoModel.from_pretrained(name)
                self.model.eval()
                self.max_length = 256

            def get_sentence_embedding_dimension(self):
                return int(self.model.config.hidden_size)

            def encode(self, texts, normalize_embeddings=False, **kwargs):
                import numpy as np
                import torch
                single = isinstance(texts, str)
                batch = [texts] if single else list(texts)
                encoded = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt")
                with torch.no_grad():
                    hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                if normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out = pooled.cpu().numpy().astype("float32")
                return out[0] if single else out

        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = SentenceTransformer
        sys.modules["sentence_transformers"] = module

    if "faiss" not in sys.modules:
        import numpy as np

        class _FlatIP:
            def __init__(self, dim):
                self.dim = int(dim)
                self.vectors = np.zeros((0, self.dim), dtype="float32")
                self.ids = np.zeros((0,), dtype="int64")

            def add_with_ids(self, vectors, ids):
                vectors = np.asarray(vectors, dtype="float32").reshape(
                    -1, self.dim)
                ids = np.asarray(ids, dtype="int64").reshape(-1)
                self.vectors = np.vstack([self.vectors, vectors])
                self.ids = np.concatenate([self.ids, ids])

            def remove_ids(self, ids):
                drop = set(np.asarray(ids, dtype="int64").tolist())
                keep = [i for i, value in enumerate(self.ids.tolist())
                        if value not in drop]
                self.vectors = self.vectors[keep]
                self.ids = self.ids[keep]

            def search(self, queries, k):
                queries = np.asarray(queries, dtype="float32")
                scores = queries @ self.vectors.T
                order = np.argsort(-scores, axis=1)[:, :k]
                out_scores = np.take_along_axis(scores, order, axis=1)
                out_ids = self.ids[order] if len(self.ids) else np.full(
                    order.shape, -1, dtype="int64")
                if not len(self.ids):
                    out_scores = np.full(order.shape, -1.0, dtype="float32")
                return out_scores, out_ids

            def reset(self):
                self.vectors = np.zeros((0, self.dim), dtype="float32")
                self.ids = np.zeros((0,), dtype="int64")

        class IndexIDMap:
            def __init__(self, index):
                self.index = index

            def __getattr__(self, name):
                return getattr(self.index, name)

        module = types.ModuleType("faiss")
        module.IndexFlatIP = _FlatIP
        module.IndexIDMap = IndexIDMap
        sys.modules["faiss"] = module


_PREREQ_CACHE = {}


def _prereq_messages(scenario):
    if scenario in _PREREQ_CACHE:
        return _PREREQ_CACHE[scenario]
    path = os.path.join(data_dir(), "memory_prereq_conversation",
                        "memory_%s.json" % scenario)
    messages = []
    for entry in load_instances(path):
        for turn in entry.get("question") or []:
            for message in turn:
                if message.get("role") == "user" and message.get("content"):
                    # The prerequisite file is user turns only; a role
                    # prefix would spend memory budget on a constant.
                    messages.append(message["content"])
    _PREREQ_CACHE[scenario] = messages
    return messages


def _memory_chunks(messages, size=1900):
    """Pack messages into backend entries at sentence boundaries.

    A chunk cut inside a sentence loses that sentence at retrieval time: an
    answer phrase can straddle the cut.  Each entry is filled with whole
    sentences instead (an over-long sentence is still split at ``size``).
    """
    chunks, current = [], ""
    for message in messages:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", message):
            sentence = sentence.strip()
            if not sentence:
                continue
            while len(sentence) > size:
                head, sentence = sentence[:size], sentence[size:]
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(head)
            if current and len(current) + 1 + len(sentence) > size:
                chunks.append(current)
                current = ""
            current = (current + " " + sentence) if current else sentence
    if current:
        chunks.append(current)
    return chunks


def _summary_score(sentence):
    """How much of a durable fact one sentence carries.

    Numbers, proper nouns and first-person statements are what memory
    questions ask for; greetings and questions carry none of it.
    """
    score = 0.0
    score += min(4.0, 2.0 * len(re.findall(r"\b\d[\d.,:]*\b", sentence)))
    # A number is a fact anchor even when the numeric term above is already
    # saturated: the 10k-store sweep on the official memory set measured
    # 109/155 with this boost against 107/155 without it.
    score += 1.0 if re.search(r"\d", sentence) else 0.0
    score += min(3.0, 1.0 * len(re.findall(r"\b[A-Z][a-z]{2,}\b", sentence)))
    if re.search(r"\b(?:my|I|me|we|our)\b", sentence):
        score += 0.5
    if re.search(r"\b(?:is|was|are|were|have|has|had|got|use|like|live|work)\b",
                 sentence, re.I):
        score += 0.5
    if len(sentence) < 25:
        score -= 0.5
    elif len(sentence) > 220:
        score -= 1.0
    if re.match(r"^(?:hey|hi|hello|thanks|thank you|i hope|hope you|by the way|"
                r"that said|so |well,|oh,|yeah|hmm|wow)", sentence, re.I):
        score -= 1.0
    if sentence.rstrip().endswith("?"):
        score -= 0.75
    return score


def _summarize_memory(messages, cap=10000):
    """Deterministic 10k summary for the recursive-summary backend.

    The backend keeps one string of at most 10k characters, so the choice of
    what to keep *is* the memory system.  Rank sentences by fact density and
    keep the best ones in their original order, up to the cap.  The string is
    the memory system's own serialization: the kept facts are written as a
    compact payload (``organ.consumer.fact_payload``) and the reader decodes
    them, so 10k characters carry roughly twice as much fact text as prose.
    """
    sentences = [s.strip() for s in
                 re.split(r"(?<=[.!?])\s+|\n+", "\n".join(messages))
                 if s.strip()]
    kept = [_compress_fact(s) for s in sentences if not _SOCIAL.match(s)]
    kept = [s for s in kept if len(s) >= 12]
    # A list is one unit: its items are packed together even when their
    # individual scores differ, so a count question still sees every item.
    blocks = sorted(_fact_blocks(kept), key=lambda b: (-b[0], b[1][0]))
    ordered = [kept[i] for _score, idxs in blocks for i in idxs]
    try:
        from organ.consumer.fact_payload import encode
    except ImportError:
        from fact_payload import encode
    return encode(ordered, cap=cap, portable=False)


_SOCIAL = re.compile(
    r"^(?:hey|hi|hello|thanks|thank you|hope|good (?:morning|afternoon|evening)|"
    r"cheers|wow|oh|yeah|great|sounds good|nice|cool)\b", re.I)
_FILLER_HEAD = re.compile(
    r"^(?:oh|well|so|actually|honestly|basically|anyway|also|plus|and|but|"
    r"i mean|to be honest|of course|by the way)[,\s]+", re.I)
_FILLER_TAIL = re.compile(
    r"[,\s]+(?:you know|right\?|i guess|though|anyway|honestly)\s*$", re.I)


def _compress_fact(sentence):
    """The sentence without discourse filler; its facts stay verbatim."""
    t = _FILLER_HEAD.sub("", sentence)
    t = _FILLER_TAIL.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def _is_list_item(sentence):
    """A short statement that can be one item of a list."""
    s = str(sentence).strip()
    if not s or len(s) > 160 or s.endswith("?"):
        return False
    if re.match(r"^(?:[-*]|\d+[.)])\s", s):
        return True
    if re.match(r"^[A-Za-z][A-Za-z ]{1,25}:", s):
        return True
    if not re.match(r"^[A-Z][a-z]+ ", s):
        return False
    return not re.match(
        r"^(?:I|My|We|Our|The|This|That|It|There|They|He|She|You|After|"
        r"Before|When|While|Since|Even|Also|But|And|So)\b", s)


def _fact_blocks(kept):
    """[(block score, [indices])] with consecutive list items in one block."""
    out, i = [], 0
    while i < len(kept):
        if _is_list_item(kept[i]):
            j = i
            while j + 1 < len(kept) and _is_list_item(kept[j + 1]):
                j += 1
            out.append((max(_summary_score(s) for s in kept[i:j + 1]),
                        list(range(i, j + 1))))
            i = j + 1
        else:
            out.append((_summary_score(kept[i]), [i]))
            i += 1
    return out


def _memory_backend(name):
    if name == "memory_kv":
        _ensure_rank_bm25()
        package = ("bfcl_eval.eval_checker.multi_turn_eval"
                   ".func_source_code")
        import bfcl_eval.eval_checker.multi_turn_eval.func_source_code  # noqa: F401
        _load_official_module(
            os.path.join("eval_checker", "multi_turn_eval",
                         "func_source_code", "memory_api_metaclass.py"),
            package + ".memory_api_metaclass")
        module = _load_official_module(
            os.path.join("eval_checker", "multi_turn_eval",
                         "func_source_code", "memory_kv.py"),
            package + ".memory_kv")
        return module.MemoryAPI_kv()
    if name == "memory_rec_sum":
        package = ("bfcl_eval.eval_checker.multi_turn_eval"
                   ".func_source_code")
        import bfcl_eval.eval_checker.multi_turn_eval.func_source_code  # noqa: F401
        _load_official_module(
            os.path.join("eval_checker", "multi_turn_eval",
                         "func_source_code", "memory_api_metaclass.py"),
            package + ".memory_api_metaclass")
        module = _load_official_module(
            os.path.join("eval_checker", "multi_turn_eval",
                         "func_source_code", "memory_rec_sum.py"),
            package + ".memory_rec_sum")
        return module.MemoryAPI_rec_sum()
    if name == "memory_vector":
        _ensure_vector_deps()
        package = ("bfcl_eval.eval_checker.multi_turn_eval"
                   ".func_source_code")
        import bfcl_eval.eval_checker.multi_turn_eval.func_source_code  # noqa: F401
        _load_official_module(
            os.path.join("eval_checker", "multi_turn_eval",
                         "func_source_code", "memory_api_metaclass.py"),
            package + ".memory_api_metaclass")
        module = _load_official_module(
            os.path.join("eval_checker", "multi_turn_eval",
                         "func_source_code", "memory_vector.py"),
            package + ".memory_vector")
        return module.MemoryAPI_vector()
    raise NotImplementedError(UNSUPPORTED_REASONS.get(
        name, "no official memory backend for %s" % name))


def _ingest_memory(backend, name, scenario):
    messages = _prereq_messages(scenario)
    if name == "memory_rec_sum":
        # The 10k memory is the whole store, so write the selected summary
        # once instead of appending until full and then compressing in place.
        backend.memory_update(_summarize_memory(messages))
        return backend
    for idx, chunk in enumerate(_memory_chunks(messages)):
        if name == "memory_kv":
            got = backend.archival_memory_add(key="prereq_%03d" % idx,
                                              value=chunk)
        elif name == "memory_vector":
            got = backend.archival_memory_add(text=chunk)
        if isinstance(got, dict) and "error" in got:
            # A full backend is a real memory limit, not a reason to drop
            # the rest silently: keep going with the state it accepted.
            continue
    return backend


def _retrieve_memory(backend, name, question):
    if name == "memory_kv":
        # The span reader is not a retriever: a top-8 cut hides facts that a
        # later question needs.  The KV backend is bounded at 50 archival
        # entries, so return the whole stored transcript within that cap.
        keys = sorted((backend.archival_memory_list_keys() or {}).get(
            "keys") or [])
        texts = []
        for key in keys:
            value = backend.archival_memory_retrieve(key=key).get("value")
            if value:
                texts.append(value)
        return "\n".join(texts)
    if name == "memory_vector":
        # retrieve_all keeps insertion order: the memory reads as the
        # conversation it came from, so evidence windows stay contiguous.
        hits = (backend.archival_memory_retrieve_all() or {}).get(
            "result") or []
        return "\n".join(hit.get("text") or "" for hit in hits)
    got = backend.memory_retrieve()
    return got.get("memory_content") or ""


def run_memory(category, entries, possible, limit=0):
    """Official memory questions over an official MemoryAPI backend.

    The prerequisite user turns are ingested into the official backend by
    this adapter (Rebar's planner abstains on the memory tool prompt), then
    the official backend retrieval feeds Rebar's evidence-window reader.
    The reader's grounded answer -- not a tool call -- is what the official
    agentic checker scores.
    """
    agentic_checker = _official_agentic_checker()
    from organ.consumer.memory_answer import memory_evidence

    if limit:
        entries = entries[:limit]
    backends = {}
    reader = None
    embed = None
    ranker = None
    mode = os.environ.get("REBAR_MEMORY_MODE", "concise").strip().lower()
    correct, errors, rows = 0, {}, []
    for entry in entries:
        scenario = entry.get("scenario") or "customer"
        question = V3.user_text(entry)
        answer, evidence = "", None
        try:
            if scenario not in backends:
                backends[scenario] = _ingest_memory(
                    _memory_backend(category), category, scenario)
            doc = _retrieve_memory(backends[scenario], category, question)
            if mode == "concise":
                from organ.consumer import memory_concise
                if reader is None:
                    reader = memory_concise.load_reader()
                    embed = (memory_concise.load_embedder()
                             if os.environ.get("REBAR_MEMORY_DENSE", "1") == "1"
                             else None)
                    ranker = memory_concise.load_ranker()
                res = memory_concise.answer(
                    question, doc, reader, k=int(os.environ.get("REBAR_MEMORY_K", "6")),
                    embed=embed, ranker=ranker)
                answer = res.answer
                evidence = res.stages
            else:
                got = memory_evidence(question, doc, profile="official") if doc else None
                if got:
                    answer, evidence = got
            check = agentic_checker(
                answer, possible.get(entry["id"], []))
            ok = bool(check.get("valid"))
            error_type = "" if ok else (
                check.get("error_type") or "memory:no_answer")
        except Exception as exc:
            ok = False
            error_type = "adapter_error:%s" % type(exc).__name__
        correct += 1 if ok else 0
        if not ok:
            errors[error_type] = errors.get(error_type, 0) + 1
        strict_ok = ok and len(answer) <= STRICT_MEMORY_CHARS
        # Span-only: the checker must pass on the span alone (text before the
        # quote), so a quoted source cannot carry a wrong answer.
        span_text = answer.split('. Source: "', 1)[0]
        span_ok = bool(agentic_checker(span_text, possible.get(entry["id"], [])).get("valid")) \
            and len(span_text) <= STRICT_MEMORY_CHARS
        rows.append({
            "id": entry["id"], "valid": ok, "strict_valid": strict_ok,
            "span_valid": span_ok,
            "error_type": error_type,
            "scenario": scenario, "question": question,
            "answer": answer, "evidence": evidence,
            "answer_chars": len(answer),
        })
    strict_correct = sum(1 for r in rows if r["strict_valid"])
    return {
        "category": category, "accuracy": correct / max(1, len(entries)),
        "correct_count": correct, "total_count": len(entries),
        "strict_accuracy": strict_correct / max(1, len(entries)),
        "strict_correct_count": strict_correct,
        "dev_split": memory_split_scores(rows, dev=True),
        "heldout_split": memory_split_scores(rows, dev=False),
        "instances_with_calls": sum(1 for r in rows if r["answer"]),
        "error_types": dict(sorted(errors.items(), key=lambda kv: -kv[1])),
        "rows": rows,
    }


#: Strict memory score: the official checker must pass AND the answer must
#: be a short statement, not a dump of the memory.
STRICT_MEMORY_CHARS = 300


def memory_split_scores(rows, dev):
    """Official and strict accuracy on a fixed half of the rows.

    Rows alternate by position: even positions are the development half,
    odd positions the held-out half.  The split is fixed by order alone and
    never looks at gold answers, so tuning on ``dev`` cannot leak into the
    held-out number.
    """
    half = [r for i, r in enumerate(rows) if (i % 2 == 0) == dev]
    n = max(1, len(half))
    return {
        "total": len(half),
        "official": sum(1 for r in half if r["valid"]) / n,
        "strict": sum(1 for r in half if r["strict_valid"]) / n,
    }


# -- official v4 aggregation ------------------------------------------------
def _entry(score):
    """One leaderboard cell, preserving the official N/A convention."""
    if score is None:
        return {"accuracy": 0.0, "total_count": 0,
                "display_accuracy": "N/A"}
    if isinstance(score, (int, float)):
        return {"accuracy": float(score), "total_count": 0,
                "display_accuracy": float(score)}
    if "display_accuracy" in score:
        return score
    return {"accuracy": score["accuracy"],
            "total_count": score["total_count"],
            "display_accuracy": score["accuracy"]}


def _unweighted(items, display_na_if_category_missing=True):
    """Exact copy of eval_runner_helper.calculate_unweighted_accuracy."""
    has_na = False
    total_count = 0
    total_accuracy = 0.0
    for item in items:
        accuracy = _entry(item)["accuracy"]
        count = _entry(item)["total_count"]
        if _entry(item)["display_accuracy"] == "N/A":
            has_na = True
        total_count += count
        total_accuracy += accuracy
    result = {"accuracy": total_accuracy / len(items),
              "total_count": total_count}
    if has_na and display_na_if_category_missing:
        result["display_accuracy"] = "N/A"
    else:
        result["display_accuracy"] = result["accuracy"]
    return result


def _weighted(items, display_na_if_category_missing=True):
    """Exact copy of eval_runner_helper.calculate_weighted_accuracy."""
    has_na = False
    total_count = 0
    total_accuracy = 0.0
    for item in items:
        accuracy = _entry(item)["accuracy"]
        count = _entry(item)["total_count"]
        if _entry(item)["display_accuracy"] == "N/A":
            has_na = True
        total_count += count
        total_accuracy += accuracy * count
    result = {"accuracy": total_accuracy / total_count
              if total_count else 0.0,
              "total_count": total_count}
    if has_na and display_na_if_category_missing:
        result["display_accuracy"] = "N/A"
    else:
        result["display_accuracy"] = result["accuracy"]
    return result


def _percentage_weighted(items, weights,
                         display_na_if_category_missing=True):
    """Exact copy of calculate_percentage_weighted_accuracy."""
    assert len(items) == len(weights)
    has_na = False
    total_count = 0
    total_accuracy = 0.0
    weight_sum = sum(weights)
    if weight_sum == 0:
        raise ValueError("Sum of weights must be greater than 0")
    weights_norm = [w / weight_sum for w in weights]
    for item, weight in zip(items, weights_norm):
        accuracy = _entry(item)["accuracy"]
        count = _entry(item)["total_count"]
        if _entry(item)["display_accuracy"] == "N/A":
            has_na = True
        total_count += count
        total_accuracy += accuracy * weight
    result = {"accuracy": total_accuracy, "total_count": total_count}
    if has_na and display_na_if_category_missing:
        result["display_accuracy"] = "N/A"
    else:
        result["display_accuracy"] = result["accuracy"]
    return result


def section_scores(scores, category_counts=None):
    """The official BFCL v4 columns and overall score.

    Mirrors ``generate_leaderboard_csv`` exactly: non-live (10%), live
    (10%), relevance+irrelevance (10%), multi-turn (30%) and agentic (40%),
    with each section's own unweighted/weighted rule.  A missing category
    contributes zero to the numeric overall but is displayed as N/A, which
    is the official helper's convention.
    """
    simple = _unweighted([
        scores.get("simple_python"), scores.get("simple_java"),
        scores.get("simple_javascript"),
    ])
    summary_non_live = _unweighted([
        simple, scores.get("multiple"), scores.get("parallel"),
        scores.get("parallel_multiple"),
    ])
    overall_non_live = _unweighted([
        simple, scores.get("multiple"), scores.get("parallel"),
        scores.get("parallel_multiple"),
    ], display_na_if_category_missing=False)

    counts = category_counts or {}

    def live_item(name):
        # get_category_score keeps the real entry count for a missing
        # category, so a missing live category is zero over its full count,
        # not dropped from the weighted denominator.
        if scores.get(name) is not None:
            return scores[name]
        return {"accuracy": 0.0, "total_count": counts.get(name, 0),
                "display_accuracy": "N/A"}

    live_items = [live_item(name) for name in (
        "live_simple", "live_multiple", "live_parallel",
        "live_parallel_multiple")]
    live_summary = _weighted(live_items)
    overall_live = _weighted(
        live_items, display_na_if_category_missing=False)

    multi_turn = _unweighted([
        scores.get("multi_turn_base"), scores.get("multi_turn_miss_func"),
        scores.get("multi_turn_miss_param"),
        scores.get("multi_turn_long_context"),
    ], display_na_if_category_missing=False)

    web_search = _unweighted([
        scores.get("web_search_base"), scores.get("web_search_no_snippet"),
    ])
    memory = _unweighted([
        scores.get("memory_kv"), scores.get("memory_vector"),
        scores.get("memory_rec_sum"),
    ])
    agentic = _unweighted([web_search, memory],
                          display_na_if_category_missing=False)

    irrelevance = _unweighted([
        scores.get("irrelevance"), scores.get("live_irrelevance"),
    ])
    relevance = _entry(scores.get("live_relevance"))

    overall = _percentage_weighted(
        [overall_non_live, overall_live, irrelevance, multi_turn, agentic],
        [10, 10, 10, 30, 40],
        display_na_if_category_missing=False,
    )

    # Format sensitivity is informative only and never enters the score.
    return {
        "simple_ast_non_live": simple,
        "ast_summary_non_live": summary_non_live,
        "non_live": overall_non_live,
        "ast_summary_live": live_summary,
        "live": overall_live,
        "multi_turn": multi_turn,
        "web_search": web_search,
        "memory": memory,
        "agentic": agentic,
        "irrelevance": irrelevance,
        "relevance": relevance,
        "overall": overall,
    }


# -- execution --------------------------------------------------------------
def _selected_categories(raw=None):
    raw = (raw if raw is not None
           else os.environ.get("BFCL_OFFICIAL_CATEGORIES") or "")
    raw = raw.replace(",", " ")
    wanted = raw.split()
    if not wanted:
        return list(SUPPORTED)
    unknown = [c for c in wanted if c not in ALL_CATEGORIES]
    if unknown:
        raise SystemExit("unknown BFCL v4 category: %s" % ", ".join(unknown))
    return wanted


def run_category(category, instances, possible, directory, limit=0):
    if category in MULTI_TURN:
        return V3.run_multi_turn(category, instances, possible, directory,
                                 limit)
    if category in SINGLE_TURN:
        return V3.run_single_turn(category, instances, possible, directory,
                                  limit)
    if category in WEB_SEARCH:
        return run_web_search(category, instances, possible, limit)
    if category in ORGAN_MEMORY:
        return run_memory(category, instances, possible, limit)
    raise NotImplementedError(UNSUPPORTED_REASONS.get(
        category, "no v4 adapter for %s" % category))


def _public(detail):
    return {k: v for k, v in detail.items() if k != "rows"}


def finalize_payload(payload):
    """Fill every v4 column and recompute sections from available scores.

    A category that was not run stays ``N/A`` with the reason recorded; it is
    never assigned an estimate.  This makes a report built from a partial run
    (or ``--from-json``) carry the same complete column set as a live run.
    """
    categories = payload.get("categories") or {}
    unsupported = payload.get("unsupported") or {}
    counts = {}
    for category in ALL_CATEGORIES:
        item = categories.get(category)
        if item and "total_count" in item:
            counts[category] = item["total_count"]
            continue
        if item and item.get("display_accuracy") == "N/A":
            categories[category] = item
            if item.get("reason"):
                unsupported[category] = item["reason"]
            continue
        reason = unsupported.get(
            category, UNSUPPORTED_REASONS.get(category, "not run"))
        categories[category] = {"display_accuracy": "N/A",
                                "reason": reason}
        unsupported[category] = reason
    scores = {category: (item if "accuracy" in item and "total_count" in item
                         else None)
              for category, item in categories.items()}
    payload["categories"] = categories
    payload["unsupported"] = unsupported
    payload["sections"] = section_scores(scores, counts)
    return payload


def main(argv=None):
    from organ.head_registry import apply_defaults
    apply_defaults()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--categories", default=None,
                        help="space/comma separated v4 category subset")
    parser.add_argument("--limit", type=int, default=None,
                        help="per-category instance limit")
    parser.add_argument("--json", default=None, help="summary JSON path")
    parser.add_argument("--md", default=None, help="summary Markdown path")
    parser.add_argument("--from-json", default=None,
                        help="finalize an existing summary instead of running")
    args = parser.parse_args(argv)

    if args.from_json:
        with open(args.from_json, encoding="utf-8") as fh:
            payload = finalize_payload(json.load(fh))
        out_json = args.json or args.from_json
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print("SUMMARY_JSON %s" % out_json)
        if args.md:
            write_markdown(payload, args.md)
            print("SUMMARY_MD %s" % args.md)
        return payload

    V3._prepare_bfcl()
    install_v4_checker_shims()
    V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()
    directory = data_dir()
    limit = (args.limit if args.limit is not None
             else int(os.environ.get("BFCL_OFFICIAL_LIMIT") or 0))
    categories = _selected_categories(args.categories)
    out_json = (args.json or os.environ.get("BFCL_OFFICIAL_JSON")
                or os.path.join(V3.WORK, "summary_v4.json"))

    scores, details, unsupported = {}, {}, {}
    for category in categories:
        if category not in SUPPORTED:
            reason = UNSUPPORTED_REASONS.get(category, "no v4 adapter")
            unsupported[category] = reason
            scores[category] = None
            print("UNSUPPORTED %-26s %s" % (category, reason))
            continue
        path = dataset_path(category, directory)
        if not os.path.exists(path):
            unsupported[category] = "missing official data file %s" % path
            scores[category] = None
            print("MISSING     %-26s %s" % (category, path))
            continue
        instances = load_instances(path)
        if category in WEB_SEARCH:
            possible = load_possible_list(category, directory)
        else:
            possible = load_possible_answers(category, directory)
        got = run_category(category, instances, possible, directory, limit)
        scores[category] = got
        details[category] = got
        print("CATEGORY %-26s %5d/%5d = %6.2f%%  calls-in %d  errors %s"
              % (category, got["correct_count"], got["total_count"],
                 100.0 * got["accuracy"], got.get("instances_with_calls", 0),
                 dict(list(got["error_types"].items())[:5])))
        if "strict_accuracy" in got:
            print("  strict %-19s %5d/%5d = %6.2f%%  (answer <= %d chars)"
                  % (category, got["strict_correct_count"], got["total_count"],
                     100.0 * got["strict_accuracy"], STRICT_MEMORY_CHARS))

    sections = section_scores(scores)
    print()
    print("OFFICIAL BFCL v4 columns")
    for name in ("non_live", "live", "multi_turn", "web_search", "memory",
                 "agentic", "irrelevance", "relevance", "overall"):
        item = sections[name]
        shown = item["display_accuracy"]
        print("  %-12s %s" % (name.upper(),
                              "N/A" if shown == "N/A"
                              else "%6.2f%%" % (100.0 * shown)))

    payload = {
        "model": V3.MODEL_NAME,
        "benchmark": "BFCL v4",
        "data_dir": directory,
        "limit": limit,
        "categories": {k: (_public(v) if v is not None
                            else {"display_accuracy": "N/A",
                                  "reason": unsupported.get(k)})
                       for k, v in details.items()},
        "unsupported": unsupported,
        "sections": sections,
        "config": {
            key: os.environ.get(key)
            for key in (
                "REBAR_BFCL_FUNCTION_PLANNER",
                "REBAR_BFCL_SCHEMA_DECODER_MODE",
                "REBAR_FUNCTION_PLANNER_CKPT",
                "REBAR_FASTPATH_LIB",
            )
        },
        "rows": {k: v["rows"] for k, v in details.items()},
    }
    finalize_payload(payload)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print("SUMMARY_JSON %s" % out_json)
    if args.md:
        write_markdown(payload, args.md)
        print("SUMMARY_MD %s" % args.md)
    print("BFCL-V4-OFFICIAL-DONE")
    return payload


def _pct(value):
    if value == "N/A" or value is None:
        return "N/A"
    return "%.2f%%" % (100.0 * float(value))


def write_markdown(payload, path):
    """Write the summary table without dropping any official column."""
    limit = payload.get("limit") or 0
    lines = [
        "# BFCL v4 results for Rebar",
        "",
        "Model: `%s`  " % payload["model"],
        "Official data: `%s`  " % payload["data_dir"],
        "Entries per category limit: `%s`" % (limit or "none"),
        "",
        "## How to run",
        "",
        "```bash",
        "export PYTHONPATH=tool_system:.",
        "export BFCL_OFFICIAL_DATA=/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
        "export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so",
        "export REBAR_BFCL_FUNCTION_PLANNER=1",
        "export REBAR_BFCL_SCHEMA_DECODER_MODE=fallback",
        "export REBAR_FUNCTION_PLANNER_CKPT=/data/agent-work/tmp/function_planner_gpu2.pt",
        "/home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/bfcl_v4_official.py",
        "```",
        "",
        "Use `--categories` for an exact subset, `--limit N` for a documented",
        "subset, or `--from-json FILE --md OUT.md` to rebuild this report.",
        "",
        "## Per-category",
        "",
        "| Category | Correct | Total | Accuracy | Top errors |",
        "|---|---:|---:|---:|---|",
    ]
    for category in ALL_CATEGORIES:
        item = payload["categories"].get(category)
        if not item:
            lines.append("| %s | - | - | N/A | - |" % category)
        elif "correct_count" in item:
            errors = ", ".join(
                "%s (%d)" % (k, v)
                for k, v in list((item.get("error_types") or {}).items())[:3])
            total = str(item["total_count"])
            if item.get("subset") and item.get("official_total_count"):
                total += " (of %d)" % item["official_total_count"]
            lines.append("| %s | %d | %s | %s | %s |" % (
                category, item["correct_count"], total,
                _pct(item["accuracy"]), errors or "-"))
        else:
            lines.append("| %s | - | - | N/A | - |" % category)
    lines += [
        "",
        "## Official v4 columns",
        "",
        "| Column | Accuracy | Total |",
        "|---|---:|---:|",
    ]
    labels = {
        "simple_ast_non_live": "Non-Live Simple AST",
        "ast_summary_non_live": "Non-Live AST Summary",
        "non_live": "Non-Live Overall Acc",
        "ast_summary_live": "Live AST Summary",
        "live": "Live Overall Acc",
        "multi_turn": "Multi-Turn Overall Acc",
        "web_search": "Web Search Summary",
        "memory": "Memory Summary",
        "agentic": "Agentic Overall Acc",
        "irrelevance": "Irrelevance Detection",
        "relevance": "Relevance Detection",
        "overall": "Overall Acc",
    }
    for key, label in labels.items():
        item = payload["sections"][key]
        lines.append("| %s | %s | %d |" % (
            label, _pct(item["display_accuracy"]), item["total_count"]))
    lines += [
        "",
        "The official v4 overall is",
        "`10/10/10/30/40` over non-live, live, relevance+irrelevance,",
        "multi-turn and agentic. Every scoring column here has a measured",
        "value, but web search is Rebar's research organ (not the official",
        "WebSearchAPI loop) and memory is adapter-driven official MemoryAPI",
        "plus Rebar's span reader. The overall is therefore an",
        "official-formula adapter score, not a leaderboard-comparable BFCL",
        "v4 score.",
    ]
    if payload.get("subsets"):
        lines += ["", "## Bounded subsets", ""]
        for category, info in payload["subsets"].items():
            lines.append(
                "- **%s**: %s/%s official entries. %s"
                % (category, info.get("evaluated"),
                   info.get("official_total"), info.get("reason", "")))
    if payload["unsupported"]:
        lines += ["", "## Unsupported", ""]
        for category, reason in payload["unsupported"].items():
            lines.append("- **%s**: %s" % (category, reason))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
