"""Web lookup condenser for the organ (07/12/26).

Doctrine: the organ never generates - a web lookup is a FETCH plus an
extractive condensation, the same shape as the docs organ's answers:
fixed selection rules, leading finished sentences, every line cited to
its source URL. Nothing is recorded.

The backend is the local SearXNG instance (docker dsh-searxng on :8888,
overridable via LOOM_SEARX_URL): queries leave through the self-hosted
proxy, not through a direct integration with any engine. When the proxy
is down, the organ abstains honestly ("web unreachable") - it never
guesses from thin air.
"""
import json
import os
import re
import urllib.parse
import urllib.request

SEARX = os.environ.get("LOOM_SEARX_URL", "http://localhost:8888")
UA = "loom-organ/1.0 (local recall engine)"
TIMEOUT = 8
MAX_BYTES = 512 * 1024
TOP = 3            # results condensed into the answer
SNIPPET_MAX = 320  # per-result snippet budget


def _first_sentences(text, budget=SNIPPET_MAX):
    """Extractive condensation, docs-organ style: keep the leading
    finished sentences that fit the budget; never generate a word."""
    out = []
    used = 0
    for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()):
        s = s.strip()
        if not s:
            continue
        if used + len(s) > budget and out:
            break
        out.append(s)
        used += len(s)
    return " ".join(out)


def _fetch(query):
    url = "%s/search?%s" % (SEARX.rstrip("/"),
                            urllib.parse.urlencode({"q": query,
                                                    "format": "json"}))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = r.read(MAX_BYTES)
    return json.loads(data.decode("utf-8", "replace"))


def condense(query):
    """query -> (status, value, provenance); status in ("answer",
    "abstain"). The value is a fixed-format condensation of the top
    results; provenance is the first result's URL (None on abstain)."""
    try:
        data = _fetch(query)
    except Exception as e:
        return ("abstain",
                "web unreachable: %s" % (str(e) or e.__class__.__name__),
                None)
    results = (data or {}).get("results") or []
    lines = []
    src = None
    for r in results[:TOP]:
        title = (r.get("title") or "").strip()
        body = _first_sentences(r.get("content") or "")
        href = (r.get("url") or "").strip()
        if not href:
            continue
        if src is None:
            src = href
        if title:
            lines.append("- %s - %s (%s)" % (title, body or "(no text)",
                                             href))
        else:
            lines.append("- %s (%s)" % (body or "(no text)", href))
    if not lines:
        return ("abstain", "no web results for '%s'" % query, None)
    return ("answer", "\n".join(lines), src)
