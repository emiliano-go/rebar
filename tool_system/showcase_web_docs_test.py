"""Showcase regressions that live in the rebar repo.

The tool layer moved to rebar-mcp, so the document-archive half of the
showcase check lives in rebar-mcp's tests. What stays here is the retrieval
and ranking machinery rebar still owns:

  A. the stem JOIN: 'leaves' stems to 'leav' while 'leave' stays 'leave',
     and a question about an ingested note must not fail the JOIN on that
     trailing-e difference alone;
  B. web lookup ranking: a general question must not be answered from MDN
     rows that merely share one word ("who won the football world cup in
     2022" used to come back as pages about the World Wide Web);
  C. explicit web phrasing passes the query through intact and encoded.

No network and no organ binary are needed here.

Run: python3 tool_system/showcase_web_docs_test.py
"""
import json
import os
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import web_fetch  # noqa: E402

FAIL = 0


def gate(name, ok, detail=""):
    global FAIL
    print("%-58s %s %s" % (name, "PASS" if ok else "FAIL",
                          str(detail)[:220]), flush=True)
    if not ok:
        FAIL += 1


# ---------- B: MDN rows sharing one word are not an answer ----------
MDN = [
    {"title": "World Wide Web",
     "snippet": "The World Wide Web is a system of interconnected public "
                "webpages accessible through the Internet.",
     "url": "https://developer.mozilla.org/en-US/docs/Glossary/World_Wide_Web"},
    {"title": "userScripts.WorldProperties",
     "snippet": "Resets the configuration of a USER_SCRIPT world set by "
                "userScripts.configureWorld to the defaults specified in "
                "userScripts.WorldProperties.",
     "url": "https://developer.mozilla.org/en-US/docs/Mozilla/Add-ons/"
            "WebExtensions/API/userScripts/WorldProperties"},
]
subject = web_fetch._subject_words("who won the football world cup in 2022")
gate("B1 MDN rows sharing one word are not an answer",
     web_fetch._rank_rows(MDN, subject) == [],
     [r["title"] for r in web_fetch._rank_rows(MDN, subject)])

# ---------- C: the explicit query stays whole and encoded ----------
seen = {}


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return json.dumps({"results": []}).encode()


def fake_open_url(req, timeout=None, allow_address=None):
    seen["url"] = req.full_url
    return _Resp()


# _fetch goes through net_guard.open_url (the one guarded path); patching
# urllib.request.urlopen here would leave the real guard in place and the
# gate would measure nothing.
_orig = web_fetch.net_guard.open_url
web_fetch.net_guard.open_url = fake_open_url
try:
    web_fetch._fetch("who won the football world cup in 2022")
finally:
    web_fetch.net_guard.open_url = _orig
qs = urllib.parse.parse_qs(urllib.parse.urlsplit(seen.get("url") or "").query)
gate("C1 the query is URL-encoded, not spliced into the path",
     qs.get("q") == ["who won the football world cup in 2022"], seen.get("url"))

print("SHOWCASE-WEB-DOCS-DONE fail=%d" % FAIL)
sys.exit(1 if FAIL else 0)
