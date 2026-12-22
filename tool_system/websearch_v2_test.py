"""Web Search v2 regression tests.

Pins the deeper condenser's contract, one property per section:

1. deterministic query-intent classification (six modes);
2. intent-specific host preference, without ever preferring video/social;
3. BM25/MMR sentence selection: non-redundant, both comparison sides,
   exact code blocks kept byte-for-byte;
4. the single deterministic fallback query (quoted error, core phrase);
5. bounded, guarded page fetch and clean main-text extraction;
6. the ephemeral session cache: follow-ups answer in <5ms with no fetch;
7. provenance and no invented text: every selected unit is a substring of
   the page (or snippet) it cites.

No network, no engine, no LLM: the search proxy and the page opener are
faked. Run: python3 tool_system/websearch_v2_test.py
"""
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + str(detail)[:400]) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


def row(title, content, url):
    return {"title": title, "content": content, "url": url}


def payload(results=(), infoboxes=()):
    return {"results": list(results), "infoboxes": list(infoboxes)}


def lookup(query, data, session=None):
    old_fetch, old_page = web_fetch._fetch, web_fetch._fetch_page
    web_fetch._PAGE_CACHE.clear()
    web_fetch._fetch = lambda _q: data
    web_fetch._fetch_page = lambda _u: ""
    try:
        return web_fetch.condense(query, session=session)
    finally:
        web_fetch._fetch, web_fetch._fetch_page = old_fetch, old_page


# ---------------------------------------------------------------------------
# 1. Intent classification
# ---------------------------------------------------------------------------
INTENTS = [
    ("what is a mutex?", web_fetch.INTENT_DEFINITION),
    ("what does HTTP 404 mean?", web_fetch.INTENT_DEFINITION),
    ("how do I create a virtual environment in Python?",
     web_fetch.INTENT_HOWTO),
    ("I get KeyError when reading a dict - what am I doing wrong?",
     web_fetch.INTENT_ERROR),
    ("what does 'Address already in use' mean when starting a server?",
     web_fetch.INTENT_ERROR),
    ("python json.loads documentation", web_fetch.INTENT_DOCS),
    ("ruff rule for unused imports", web_fetch.INTENT_DOCS),
    ("sqlite vs postgres", web_fetch.INTENT_COMPARISON),
    ("JSON vs YAML for config files", web_fetch.INTENT_COMPARISON),
    ("latest python release notes", web_fetch.INTENT_NEWS),
    ("tell me about montevideo", web_fetch.INTENT_GENERAL),
]
for query, want in INTENTS:
    got = web_fetch.classify_intent(query)
    chk("intent %-55r -> %s" % (query, want), got == want, got)
chk("intent is deterministic",
    len({web_fetch.classify_intent(q) for q, _w in INTENTS}) ==
    len({w for _q, w in INTENTS}))

# ---------------------------------------------------------------------------
# 2. Host preference per mode
# ---------------------------------------------------------------------------
chk("error mode prefers a Stack Overflow question",
    web_fetch._host_prior("stackoverflow.com", "/questions/1",
                          web_fetch.INTENT_ERROR) == 3)
chk("docs mode prefers docs.python.org",
    web_fetch._host_prior("docs.python.org", "/3/library/json.html",
                          web_fetch.INTENT_DOCS) == 3)
chk("definition mode prefers wikipedia",
    web_fetch._host_prior("en.wikipedia.org", "/wiki/Mutex",
                          web_fetch.INTENT_DEFINITION) == 3)
chk("a docs subdomain is documentation in any mode",
    web_fetch._host_prior("docs.example.com", "/guide",
                          web_fetch.INTENT_GENERAL) == 2)
for mode in (web_fetch.INTENT_DEFINITION, web_fetch.INTENT_HOWTO,
             web_fetch.INTENT_ERROR, web_fetch.INTENT_DOCS,
             web_fetch.INTENT_COMPARISON, web_fetch.INTENT_NEWS):
    chk("video is never preferred (%s)" % mode,
        web_fetch._host_prior("youtube.com", "/watch", mode) < 0)

ERROR_ROWS = payload([
    row("Some blog - YouTube", "In this video I explain the error.",
        "https://youtube.com/watch?v=1"),
    row("Address already in use - Stack Overflow",
        "Address already in use means another process is bound to the port.",
        "https://stackoverflow.com/questions/2"),
])
ranked = web_fetch._rank_rows_v2(web_fetch._rows(ERROR_ROWS),
                                "what does 'Address already in use' mean?",
                                web_fetch.INTENT_ERROR, "en")
chk("the error mode ranks the question page first",
    bool(ranked) and "stackoverflow.com" in ranked[0]["url"], ranked)

# ---------------------------------------------------------------------------
# 3. Sentence selection: non-redundant, both sides, code verbatim
# ---------------------------------------------------------------------------
MUTEX = payload([
    row("Mutex - Wikipedia",
        "A mutex is a synchronization primitive. A mutex is a "
        "synchronization primitive. It grants one thread at a time access "
        "to a shared resource.",
        "https://en.wikipedia.org/wiki/Mutex"),
    row("std::mutex - cppreference",
        "The mutex class protects shared data from being simultaneously "
        "accessed by multiple threads.",
        "https://en.cppreference.com/w/cpp/thread/mutex"),
])
status, value, prov, hits = lookup("what is a mutex?", MUTEX)
texts = [h["snippet"] for h in hits]
chk("a definition answers", status == "answer", (status, value))
chk("the same sentence from two places is cited once",
    sum(1 for t in texts if "synchronization primitive" in t) == 1, texts)
chk("a second source contributes a non-redundant sentence",
    any("simultaneously" in t for t in texts), texts)
chk("provenance is the first cited URL",
    prov == hits[0]["url"] and prov.startswith("http"), (prov, hits))

COMPARE = payload([
    row("SQLite - documentation",
        "SQLite is an embedded database stored in a single file.",
        "https://sqlite.org/docs.html"),
    row("PostgreSQL - documentation",
        "PostgreSQL is a client-server database built for concurrent "
        "connections.", "https://postgresql.org/docs/"),
])
status, value, _prov, hits = lookup("sqlite vs postgres", COMPARE)
joined = " ".join(h["snippet"] for h in hits)
chk("a comparison answers", status == "answer", (status, value))
chk("a comparison covers both sides",
    "single file" in joined and "client-server" in joined, joined)

CODE = payload([
    row("venv - Python documentation",
        "Create the environment first. Run the command exactly:\n\n"
        "```\npython3 -m venv .venv\n```\n\n"
        "Then activate it with source .venv/bin/activate.",
        "https://docs.python.org/3/library/venv.html"),
])
status, value, _prov, hits = lookup("how do I create a virtual environment?",
                                   CODE)
code_hits = [h for h in hits if h.get("kind") == "code"]
chk("a code block is selected as code", bool(code_hits), hits)
chk("a code block is kept byte-for-byte",
    bool(code_hits) and code_hits[0]["snippet"] == "python3 -m venv .venv",
    code_hits)

# ---------------------------------------------------------------------------
# 4. The one deterministic fallback query
# ---------------------------------------------------------------------------
chk("a quoted error is the fallback query",
    web_fetch._simplified_query(
        "what does 'Address already in use' mean when starting a server?",
        web_fetch.INTENT_ERROR) == "Address already in use")
chk("an exception name survives with its quoted module",
    web_fetch._simplified_query(
        "why am I getting ModuleNotFoundError: No module named 'requests'?",
        web_fetch.INTENT_ERROR) == "ModuleNotFoundError requests")
chk("filler words are stripped",
    web_fetch._simplified_query(
        "how do I undo the last git commit but keep the changes?",
        web_fetch.INTENT_HOWTO) == "undo last git commit but keep changes",
    web_fetch._simplified_query(
        "how do I undo the last git commit but keep the changes?",
        web_fetch.INTENT_HOWTO))

calls = []


def counting_fetch(q):
    calls.append(q)
    return payload()          # nothing grounded, ever


web_fetch._fetch = counting_fetch
web_fetch._PAGE_CACHE.clear()
web_fetch._LAST_LOOKUP.clear()
status, value, _p, _h = web_fetch.condense("what is a quark?")
chk("an empty proxy abstains", status == "abstain", (status, value))
fallback = web_fetch._simplified_query("what is a quark?",
                                       web_fetch.INTENT_DEFINITION)
chk("the fallback query runs once, after the first",
    calls[0] == "what is a quark?" and calls[1] == fallback
    and calls.count(fallback) == 1, calls)

# ---------------------------------------------------------------------------
# 5. Bounded, guarded page fetch and main-text extraction
# ---------------------------------------------------------------------------
HTML = """<html><head><title>t</title><style>.x{}</style></head>
<body><nav><a href='/'>Home</a></nav>
<header>Site header</header>
<main><h1>Mutex</h1>
<p>A mutex is a synchronization primitive.</p>
<p>It grants one thread at a time access to a shared resource.</p>
<pre>python3 -m venv .venv
source .venv/bin/activate</pre>
</main><footer>Footer</footer><script>var x = 1;</script></body></html>"""
MAIN = web_fetch._main_text(HTML)
chk("main text keeps the article", "synchronization primitive" in MAIN, MAIN)
chk("main text drops nav/header/footer/script",
    all(s not in MAIN for s in ("Home", "Site header", "Footer", "var x")),
    MAIN)
chk("main text keeps the pre block verbatim",
    "python3 -m venv .venv\nsource .venv/bin/activate" in MAIN, MAIN)
chk("main text is deterministic",
    web_fetch._main_text(HTML) == MAIN)
chk("charset is honoured",
    web_fetch._decode_page("hola".encode("latin-1"),
                           "text/html; charset=latin-1") == "hola")

read_limits = []


class FakeResponse:
    headers = {"Content-Type": "text/html; charset=utf-8"}

    def read(self, limit=-1):
        read_limits.append(limit)
        return b"A" * limit

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


opened = []


def fake_open(req, timeout=30, **kw):
    opened.append((req.full_url, timeout))
    return FakeResponse()


real_open = web_fetch.net_guard.open_url
web_fetch.net_guard.open_url = fake_open
try:
    raw = web_fetch._fetch_page("https://example.com/page")
finally:
    web_fetch.net_guard.open_url = real_open
chk("a page fetch goes through net_guard",
    opened == [("https://example.com/page", web_fetch.PAGE_TIMEOUT)], opened)
chk("a page read is capped at PAGE_MAX_BYTES",
    read_limits == [web_fetch.PAGE_MAX_BYTES], read_limits)
chk("the fetched body is returned", raw and set(raw) == {"A"})

real_fetch_page = web_fetch._fetch_page
web_fetch._fetch_page = lambda _u: HTML
os.environ["REBAR_WEB_PAGE_FETCH"] = "1"
try:
    page_rows = web_fetch._rows(payload([row(
        "Mutex - Wikipedia", "A mutex is a synchronization primitive.",
        "https://en.wikipedia.org/wiki/Mutex")]))
    page_text = web_fetch._page_text(page_rows[0])
finally:
    web_fetch._fetch_page = real_fetch_page
    del os.environ["REBAR_WEB_PAGE_FETCH"]
chk("page text is preferred to the snippet when it can be read",
    "one thread at a time" in page_text and "Home" not in page_text,
    page_text)

web_fetch._fetch = lambda _q: MUTEX
web_fetch._fetch_page = lambda _u: ""
snippet_text = web_fetch._page_text(web_fetch._rows(MUTEX)[0])
chk("an unavailable page falls back to the search snippet",
    "synchronization primitive" in snippet_text, snippet_text)

# ---------------------------------------------------------------------------
# 6. Ephemeral session cache: follow-up answers with no fetch
# ---------------------------------------------------------------------------
SESSION = "websearch-v2-session"
web_fetch.clear_session()
CACHE_ROWS = payload([
    row("Mutex - Wikipedia",
        "A mutex is a synchronization primitive that grants one thread at "
        "a time access to a shared resource.",
        "https://en.wikipedia.org/wiki/Mutex"),
    row("std::mutex - cppreference",
        "The mutex class protects shared data from being simultaneously "
        "accessed by multiple threads.",
        "https://en.cppreference.com/w/cpp/thread/mutex"),
])
fetches = []


def session_fetch(q):
    fetches.append(q)
    return CACHE_ROWS


web_fetch._PAGE_CACHE.clear()
web_fetch._fetch = session_fetch
before = len(fetches)
status, value, _p, hits = web_fetch.condense("what is a mutex?",
                                            session=SESSION)
chk("the first lookup answers", status == "answer", (status, value))
chk("the first lookup fetched", len(fetches) == before + 1, fetches)

status2, value2, _p2, hits2 = web_fetch.condense("more from #1",
                                                session=SESSION)
chk("a follow-up answers from the cache",
    status2 == "answer" and bool(hits2), (status2, value2))
chk("a follow-up does not fetch", len(fetches) == before + 1, fetches)

status3, value3, _p3, _h3 = web_fetch.condense("summarize #2",
                                              session=SESSION)
chk("summarize #2 answers from the cache",
    status3 == "answer" and "simultaneously" in value3, (status3, value3))
chk("summarize #2 does not fetch", len(fetches) == before + 1, fetches)

timings = []
for _ in range(50):
    started = time.perf_counter()
    web_fetch.condense("more from #1", session=SESSION)
    timings.append((time.perf_counter() - started) * 1000.0)
timings.sort()
chk("cached follow-ups are <5ms (median %.3fms, max %.3fms)"
    % (timings[len(timings) // 2], timings[-1]),
    timings[len(timings) // 2] < 5.0 and timings[-1] < 5.0, timings[-1])

web_fetch.clear_session(SESSION)
chk("clearing the session forgets it",
    web_fetch._cache_entry(SESSION) is None)

# ---------------------------------------------------------------------------
# 7. Provenance and no invented text
# ---------------------------------------------------------------------------
SOURCE_TEXT = {
    "https://en.wikipedia.org/wiki/Mutex":
        "A mutex is a synchronization primitive. It grants one thread at a "
        "time access to a shared resource.",
    "https://en.cppreference.com/w/cpp/thread/mutex":
        "The mutex class protects shared data from being simultaneously "
        "accessed by multiple threads.",
}
status, value, _prov, hits = lookup("what is a mutex?", MUTEX)
chk("every hit URL is a result URL",
    all(h["url"] in SOURCE_TEXT for h in hits), hits)
chk("every selected sentence is verbatim in its source",
    all(h["kind"] == "code"
        or h["snippet"].rstrip(".") in SOURCE_TEXT[h["url"]]
        for h in hits), hits)
chk("the answer cites the selected sources",
    set(re.findall(r"\[(\d+)\]", value))
    <= set(re.findall(r"(?m)^(\d+)\.", value))
    and len(set(re.findall(r"(?m)^(\d+)\.", value)))
    == len({h["url"] for h in hits}), value)
chk("the answer is deterministic",
    lookup("what is a mutex?", MUTEX)[1] == value)

print("WEBSEARCH-V2-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
