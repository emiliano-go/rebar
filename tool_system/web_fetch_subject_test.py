"""Subject-selection regression tests for the web lookup condenser.

The search proxy answers a bare subject with a disambiguation page first
("Topics referred to by the same term"), and a person asking "what is bash"
must get a definition instead of that list page. The proxy is faked here:
no network, no engine, no LLM.

Run: .venv/bin/python tool_system/web_fetch_subject_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + detail) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


def payload(results=(), infoboxes=()):
    return {"results": list(results), "infoboxes": list(infoboxes)}


def lookup(query, data):
    """condense() against one proxy response, then digest() on its rows."""
    web_fetch._fetch = lambda _q: data
    res = web_fetch.condense(query)
    st, value, _src, hits = res[0], res[1], res[2], res[3]
    summary, sources = web_fetch.digest(query, hits) if hits else ("", "")
    return st, value, hits, summary, sources


# --- 1. a disambiguation page never outranks a real definition -----------
disambig = {"title": "Bash",
            "content": "Topics referred to by the same term",
            "url": "https://en.wikipedia.org/wiki/Bash"}
definition = {"title": "Bash (Unix shell)",
              "content": "Bash is an interactive command interpreter and "
                         "command language developed for Unix-like "
                         "operating systems.",
              "url": "https://en.wikipedia.org/wiki/Bash_(Unix_shell)"}
st, value, hits, summary, sources = lookup("what is bash",
                                          payload([disambig, definition]))
chk("disambiguation first still answers", st == "answer", st)
chk("definition row is the lead",
    bool(hits) and hits[0]["title"] == "Bash (Unix shell)",
    hits[0]["title"] if hits else "no hits")
chk("summary defines instead of listing", "command interpreter" in summary
    and "Topics referred" not in summary, summary)
chk("summary never cites without sources",
    "[1]" not in summary or bool(sources),
    summary)
chk("list page is not cited", "wiki/Bash)" not in sources, sources)

# --- 2. the proxy's hostless relative redirect is never cited ------------
st, value, hits, summary, sources = lookup(
    "what is bash",
    payload([{"title": "Bash",
              "content": "Bash is a command language for Unix-like systems.",
              "url": "http:///go/v1/AUwnL19vKeFAaxcRMAEaJEof"}]))
chk("hostless redirect leaves no hit", st == "abstain" or
    all("/go/v1/" not in h["url"] for h in hits), str(hits))
chk("hostless redirect is not in the answer", "/go/v1/" not in value, value)

# --- 3. one article under two titles is one source -----------------------
same = "https://en.wikipedia.org/wiki/Bash_(Unix_shell)"
st, value, hits, summary, sources = lookup(
    "what is bash",
    payload([{"title": "Bash (Unix shell)",
              "content": "Bash is a command interpreter for Unix-like "
                         "systems.",
              "url": same},
             {"title": "GNU Bash",
              "content": "The Bourne-Again SHell was written by Brian Fox "
                         "for the GNU Project.",
              "url": same}]))
chk("duplicate article answers once", st == "answer", st)
chk("duplicate article has one source line", len(sources.splitlines()) == 1,
    repr(sources))

# --- 4. no usable rows: abstain, never a list-page answer ----------------
st, value, hits, summary, sources = lookup("what is bash", payload([disambig]))
chk("list page alone abstains", st == "abstain", st)
chk("list page alone cites nothing", not hits and not sources, str(hits))

# --- 5. a proxy that returns nothing abstains honestly -------------------
st, value, hits, summary, sources = lookup("what is bash", payload())
chk("empty proxy abstains", st == "abstain", st)

print("WEB-FETCH-SUBJECT-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
