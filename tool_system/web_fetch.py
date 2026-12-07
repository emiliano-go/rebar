"""Web lookup condenser for the organ (07/12/26).

Doctrine: the organ never generates - a web lookup is a FETCH plus an
extractive condensation, the same shape as the docs organ's answers:
fixed selection rules, leading finished sentences, every line cited to
its source URL. Nothing is recorded.

The backend is the local SearXNG instance (docker dsh-searxng on :8888,
overridable via REBAR_SEARX_URL): queries leave through the self-hosted
proxy, not through a direct integration with any engine. When the proxy
is down, the organ abstains honestly ("web unreachable") - it never
guesses from thin air.
"""
import json
import os
import re
import urllib.parse
import urllib.request

SEARX = os.environ.get("REBAR_SEARX_URL", "http://localhost:8888")
UA = "rebar-organ/1.0 (local recall engine)"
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
    """query -> (status, value, provenance, hits); status in ("answer",
    "abstain"). The value is a fixed-format condensation of the top
    results; provenance is the first result's URL (None on abstain); hits
    is the same selection as structured rows, so a caller can cite them
    ([1], [2]) instead of pasting raw bullet lines."""
    try:
        data = _fetch(query)
    except Exception as e:
        return ("abstain",
                "web unreachable: %s" % (str(e) or e.__class__.__name__),
                None, [])
    results = (data or {}).get("results") or []
    lines = []
    hits = []
    src = None
    for r in results[:TOP]:
        title = (r.get("title") or "").strip()
        body = _first_sentences(r.get("content") or "")
        href = (r.get("url") or "").strip()
        if not href:
            continue
        if src is None:
            src = href
        hits.append({"title": title, "snippet": body, "url": href})
        if title:
            lines.append("- %s - %s (%s)" % (title, body or "(no text)",
                                             href))
        else:
            lines.append("- %s (%s)" % (body or "(no text)", href))
    if not lines:
        return ("abstain", "no web results for '%s'" % query, None, [])
    return ("answer", "\n".join(lines), src, hits)


def _clean_url(url):
    """Only absolute http(s) URLs are citable: the proxy occasionally
    returns a relative redirect (``http:///go/v1/...``) with no host, and
    citing that would hand the reader a dead link."""
    u = (url or "").strip()
    try:
        p = urllib.parse.urlsplit(u)
    except ValueError:
        return ""
    if p.scheme not in ("http", "https") or not p.netloc:
        return ""
    return u


def _host(url):
    try:
        return urllib.parse.urlsplit(url).netloc or url
    except ValueError:
        return url


def _lead_sentence(snippet, title=""):
    """The first finished sentence of a snippet, with a repeated leading
    title stripped: one claim per source, no ellipsis soup."""
    s = re.sub(r"\s+", " ", snippet or "").strip()
    if title and s.lower().startswith(title.lower()):
        s = s[len(title):].lstrip(" -:–—")
    m = re.match(r"(.+?[.!?])(?:\s|$)", s + " ")
    s = (m.group(1) if m else s).strip().rstrip(" .!?")
    if len(s) > 260:
        # a snippet the proxy already clipped mid-sentence reads badly as
        # a quote: end the claim at the last complete clause instead of
        # mid-phrase, so every cited claim is a finished thought
        cut = s[:260]
        i = max(cut.rfind(", "), cut.rfind("; "))
        if i < 120:
            i = cut.rfind(" ")
        s = (cut[:i] if i > 0 else cut).rstrip(" ,;:")
    return s


def _same_claim(a, b):
    """Near-duplicate snippets (the proxy often returns the same article
    under two titles) collapse to one citation instead of two lookalike
    bullets."""
    x, y = (a or "").lower(), (b or "").lower()
    if not x or not y:
        return False
    if x[:80] == y[:80]:
        return True
    short, long = (x, y) if len(x) <= len(y) else (y, x)
    return len(short) >= 40 and short in long


def digest(query, hits):
    """hits -> (summary_markdown, sources_markdown). Deterministic
    extractive summary, docs-organ doctrine: one leading finished
    sentence per distinct source, each cited ``[n]``, and the numbered
    source list underneath. No generation, no ranking invention."""
    kept = []
    for h in hits or []:
        url = _clean_url((h or {}).get("url"))
        snip = re.sub(r"\s+", " ", ((h or {}).get("snippet") or "")).strip()
        if not url or not snip:
            continue
        if any(_same_claim(snip, s) for _t, s, _u in kept):
            continue
        kept.append(((h or {}).get("title") or "", snip, url))
        if len(kept) >= TOP:
            break
    if not kept:
        return ("", "")
    claims = []
    for i, (title, snip, _url) in enumerate(kept, 1):
        sent = _lead_sentence(snip, title)
        claims.append("%s [%d]." % (sent, i))
    sources = "\n".join("%d. [%s](%s)" % (i, t or _host(u), u)
                        for i, (t, _s, u) in enumerate(kept, 1))
    return (" ".join(claims), sources)
