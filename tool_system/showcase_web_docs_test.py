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
from organ.consumer.consumer_text import (  # noqa: E402
    _stem_same, _stems_join)

FAIL = 0


def gate(name, ok, detail=""):
    global FAIL
    print("%-58s %s %s" % (name, "PASS" if ok else "FAIL",
                          str(detail)[:220]), flush=True)
    if not ok:
        FAIL += 1


# ---------- A: the leave/leaves stem pair joins ----------
gate("A1 'leave' and 'leaves' are one stem",
     _stem_same("leave", "leav"))
gate("A2 a short stem is not merged ('car'/'care')",
     not _stem_same("car", "care"))
gate("A3 the subject joins a span holding the pair",
     _stems_join({"harbo", "leave", "relea", "train"},
                 {"harbo", "relea", "train", "leav"}))
gate("A4 an unrelated stem still refuses the join",
     not _stems_join({"harbo", "plumb"}, {"harbo", "relea", "train", "leav"}))
# A5: _stems_join now intersects precomputed variant sets instead of calling
# _stem_same per pair; the two must agree on every combination.
import random  # noqa: E402


def _join_reference(stems, ss):
    return all(any(_stem_same(s, t) for t in ss) for s in stems)


_words = ["leav", "leave", "harbo", "suppl", "car", "care", "note", "deliv"]
_rnd = random.Random(7)
_mismatch = None
for _ in range(500):
    _ss = {_rnd.choice(_words) for _ in range(_rnd.randint(1, 5))}
    _stems = [_rnd.choice(_words) for _ in range(_rnd.randint(1, 4))]
    if _stems_join(_stems, _ss) != _join_reference(_stems, _ss):
        _mismatch = (_stems, _ss)
        break
gate("A5 the set join is the pairwise rule", _mismatch is None, _mismatch or "")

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
