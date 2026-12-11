"""Recursive research: search, summarise, split, search each part, repeat.

This is the composer for topics the model does not already hold as dated
records. It grows a cited summary until it reaches a requested size, one
round at a time:

    search the frontier -> keep the sentences that answer it
    -> split what was found into its strongest terms
    -> search each part separately -> repeat until the target size

A claim exists only if the source behind it could actually be read. A URL
that fails to fetch, or yields nothing that answers the query, contributes
nothing - the loop never fills a gap with prose of its own.

Search and fetch are passed in rather than imported, so the loop is
testable without a network and the model can hand it its own fetcher.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from html import unescape
from urllib.parse import urlencode

WORDS_PER_PAGE = 500
MIN_SENTENCE = 40

STOP = set("""a an the and or but if then than that this these those of to in
on for with by from at as is are was were be been being it its they them their
he she his her we our you your i not no nor so such which who whom whose what
when where why how all any both each few more most other some only own same
too very can will just should now about into over after before under above
between during also may might must shall do does did done has have had having
one two three many much such still even where whose""".split())

WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")
SENT = re.compile(r"[^.!?]+[.!?]")


def sentences(text):
    """Sentences long enough to carry a claim."""
    out = []
    for raw in SENT.findall(text or ""):
        line = " ".join(raw.split())
        if len(line) >= MIN_SENTENCE:
            out.append(line)
    return out


def terms(text):
    """Content words, lowercased."""
    return [w.lower() for w in WORD.findall(text or "")
            if w.lower() not in STOP and len(w) > 3]


def keywords(texts, limit, exclude=()):
    """The strongest terms in a body of text, skipping words already used."""
    counts = Counter()
    for text in texts:
        counts.update(terms(text))
    skip = set(exclude)
    return [w for w, _n in counts.most_common()
            if w not in skip][:limit]


CITATION = re.compile(r"\[\s*\d+(?:\s*[,;-]\s*\d+)*\s*\]")
LEAD_NOISE = re.compile(r"^[\s\)\]\}(\[\.,;:•·\-–—|]*")
ENGLISH = frozenset("""the of and that this these those is are was were be been
being has have had do does did not but if then than which who whom whose what
when where while with without from into onto over under between among during
before after above below against about as at by for in on to via
can could may might must shall should will would""".split())


def clean_line(text):
    """Drop citation markers and leading bracket noise from one sentence."""
    text = CITATION.sub(" ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return LEAD_NOISE.sub("", text).strip()


def usable(text):
    """Whether a sentence is fit to carry a claim.

    A fragment is verbatim and still worthless: the point of this gate is
    that a reader can follow the sentence on its own. It must start at a
    sentence boundary, end at one, be long enough to say something and
    short enough to stay a sentence, and be written in the working
    language (a stray Spanish paragraph in an English report is not a
    claim, it is a defect).
    """
    if not text or not text[0].isupper():
        return False
    if not text.endswith((".", "!", "?")):
        return False
    words = text.split()
    if not 8 <= len(words) <= 80:
        return False
    hits = sum(1 for word in words
               if word.lower().strip(".,;:()\"'") in ENGLISH)
    return hits >= 2


def summarise(sources, focus, limit, per_source=8, skip=None):
    """Sentences that speak to the focus, one copy each, best first.

    ``skip`` carries the sentences earlier rounds already claimed, so a
    round spends its budget on new material instead of re-ranking the same
    top sentences and throwing them away afterwards.
    """
    want = set(focus)
    picked = []
    seen = set(skip or ())
    for src in sources:
        scored = []
        for raw in sentences(src["text"]):
            line = clean_line(raw)
            if not usable(line):
                continue
            hit = len(set(terms(line)) & want)
            if hit:
                scored.append((hit, len(line), line))
        scored.sort(key=lambda row: (-row[0], row[1]))
        kept = 0
        for hit, _size, line in scored:
            key = " ".join(terms(line))
            if key in seen:
                continue
            seen.add(key)
            picked.append({"text": line, "url": src["url"],
                            "title": src["title"], "score": hit})
            kept += 1
            if kept >= per_source:
                break
    picked.sort(key=lambda claim: -claim["score"])
    return picked[:limit]


def parts(claims, exclude, limit):
    """Split a summary into its strongest parts, each a term to search on."""
    total = max(1, len(claims))
    counts = Counter()
    for claim in claims:
        counts.update(set(terms(claim["text"])))
    skip = set(exclude)
    out = []
    for term, hits in counts.most_common():
        if term in skip:
            continue
        if hits / float(total) > 0.7:       # boilerplate splits nothing
            continue
        out.append({"term": term, "claims": hits})
        if len(out) >= limit:
            break
    return out


def _markdown(topic, rounds, claims, sources, target_words):
    index = {}
    for src in sources:
        if src["url"] not in index:
            index[src["url"]] = len(index) + 1

    def cite(claim):
        return "%s [%d]" % (claim["text"], index.get(claim["url"], 0))

    lines = ["# %s" % topic, ""]
    words = sum(len(c["text"].split()) for c in claims)
    lines.append("*%d claims from %d sources over %d rounds, %d of %d words "
                 "sought*" % (len(claims), len(index), len(rounds), words,
                              target_words))
    lines.append("")
    lines.append("## What the sources say")
    for claim in claims[:6]:
        lines.append("- %s" % cite(claim))
    lines.append("")

    for row in rounds:
        lines.append("## Round %d: %s" % (row["round"], row["query"]))
        body = [cite(c) for c in row.get("claim_list", [])]
        if body:
            lines.append(" ".join(body))
        else:
            lines.append("No sentence in this round's sources answered the "
                         "query, so nothing was kept.")
        lines.append("")

    lines.append("## Sources")
    for url, number in sorted(index.items(), key=lambda kv: kv[1]):
        title = next((s["title"] for s in sources if s["url"] == url), url)
        lines.append("%d. %s - %s" % (number, title, url))
    return "\n".join(lines)


def run(topic, search, fetch, target_words=2500, max_rounds=8,
        queries_per_round=3, sources_per_query=4, claims_per_round=24):
    """Grow a cited summary of ``topic`` until it reaches ``target_words``.

    ``search(query, limit=...)`` returns ``[{"url", "title"}]`` and
    ``fetch(url, limit=...)`` returns the readable text of one source.
    """
    if not topic or not topic.strip():
        raise ValueError("no topic to research")

    del PROBLEM[:]
    focus = set(terms(topic))
    tried = set()
    seen_urls = set()
    seen_claims = set()
    queries = [topic.strip()]
    sources = []
    claims = []
    rounds = []

    for number in range(1, max_rounds + 1):
        query = queries[0]
        fresh = []
        done = []
        attempts = 0
        budget = max(queries_per_round * 4, 1)
        queue = list(queries)
        while queue and len(done) < queries_per_round and attempts < budget:
            part = queue.pop(0)
            if part.lower() in tried:
                continue
            tried.add(part.lower())
            attempts += 1
            try:
                hits = search(part, limit=sources_per_query) or []
            except Exception:
                hits = []
            gained = 0
            for hit in hits:
                url = (hit or {}).get("url")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                try:
                    text = fetch(url, limit=200000)
                except Exception:
                    continue
                if not text:
                    continue
                fresh.append({"url": url,
                              "title": hit.get("title") or url,
                              "text": text})
                gained += 1
            if gained:
                done.append(part)
        if not fresh and not sources:
            break

        sources.extend(fresh)
        round_focus = focus | set(terms(" ".join(done)))
        found = summarise(sources, round_focus, claims_per_round,
                          skip=seen_claims)
        kept = []
        for claim in found:
            key = " ".join(terms(claim["text"]))
            if not key or key in seen_claims:
                continue
            seen_claims.add(key)
            kept.append(claim)
        claims.extend(kept)

        words = sum(len(c["text"].split()) for c in claims)
        rounds.append({"round": number,
                       "query": done[0] if done else query,
                       "queries": done or queries[:queries_per_round],
                       "sources": [s["url"] for s in fresh],
                       "claim_list": kept, "claims": len(kept),
                       "words": words})
        if not kept and not fresh:
            break
        if words >= target_words:
            break

        grown = parts(claims, focus, queries_per_round * 4)
        queries = ["%s %s" % (topic.strip(), row["term"]) for row in grown]
        queries = [q for q in queries if q.lower() not in tried]
        if not queries:
            break

    words = sum(len(c["text"].split()) for c in claims)
    return {"topic": topic,
            "rounds": rounds,
            "claims": claims,
            "sources": sources,
            "words": words,
            "pages": round(words / float(WORDS_PER_PAGE), 1),
            "target_words": target_words,
            "met": words >= target_words,
            "blocked": PROBLEM[-1] if PROBLEM else None,
            "markdown": _markdown(topic, rounds, claims, sources,
                                  target_words)}


SEARX = os.environ.get("REBAR_SEARX_URL", "http://localhost:8888")
UA = "rebar-model/1.0 (local research)"
TIMEOUT = 12
MAX_BYTES = 512 * 1024
MAX_TEXT = 200000
SNIPPETS = {}


def _guard_url(url, allow_local=False):
    """Reject non-http(s) schemes and private/loopback/link-local hosts.

    Search-result URLs are attacker-influenceable (a poisoned result or a
    redirect to a metadata address must not become a server-side fetch);
    the operator-configured search proxy passes allow_local. Resolution
    is checked at request time; a DNS-rebinding race between check and
    connect remains a documented residual (pinning by IP would break
    TLS verification and virtual hosting)."""
    import ipaddress
    import socket
    import urllib.parse as _up
    parts = _up.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("refusing non-http(s) url %r" % url[:80])
    if allow_local:
        return
    host = parts.hostname
    try:
        ips = [ipaddress.ip_address(host)]
    except ValueError:
        ips = []
        for _fam, _t, _p, _c, sockaddr in socket.getaddrinfo(host, None):
            ips.append(ipaddress.ip_address(sockaddr[0]))
    for ip in ips:
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
            raise ValueError("refusing private/loopback address for %s"
                             % host)


class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def __init__(self, allow_local=False):
        self.allow_local = allow_local

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _guard_url(newurl, allow_local=self.allow_local)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(url, allow_local=False):
    _guard_url(url, allow_local=allow_local)
    opener = urllib.request.build_opener(
        _GuardedRedirect(allow_local=allow_local))
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with opener.open(request, timeout=TIMEOUT) as handle:
        return handle.read(MAX_BYTES).decode("utf-8", "replace")


def paragraphs(markup, limit=MAX_TEXT):
    """Prose only: <p> blocks long enough to be sentences, chrome removed."""
    markup = re.sub(r"(?is)<(script|style|noscript|nav|header|footer|aside"
                    r"|form)[^>]*>.*?</\1>", " ", markup or "")
    out = []
    used = 0
    for match in re.finditer(r"(?is)<p[^>]*>(.*?)</p>", markup):
        text = re.sub(r"(?is)<[^>]+>", " ", match.group(1))
        text = re.sub(r"\s+", " ", unescape(text)).strip()
        if len(text) <= 120:
            continue
        out.append(text)
        used += len(text)
        if used >= limit:
            break
    return "\n".join(out)


PROBLEM = []


def note(text):
    """Record why a lookup gave nothing, once per distinct message.

    An empty result has two meanings that must not be confused: "nothing
    was written about this" and "the engines are refusing us". A caller
    that cannot tell them apart reports a rate limit as an empty topic.
    """
    if text and (not PROBLEM or PROBLEM[-1] != text):
        PROBLEM.append(text)


def searx_search(query, limit=6):
    """Search the local proxy; [] on any failure, never an exception."""
    url = "%s/search?%s" % (SEARX.rstrip("/"),
                            urlencode({"q": query, "format": "json"}))
    try:
        data = json.loads(_get(url, allow_local=True))
    except Exception as exc:
        note("search unreachable: %s" % (str(exc) or exc.__class__.__name__))
        return []
    hits = []
    for row in (data or {}).get("results") or []:
        href = (row.get("url") or "").strip()
        if not href.startswith("http"):
            continue
        title = (row.get("title") or "").strip() or href
        snippet = (row.get("content") or "").strip()
        if snippet:
            SNIPPETS[href] = snippet
        hits.append({"title": title, "url": href, "snippet": snippet})
        if len(hits) >= limit:
            break
    if not hits:
        stuck = [row[0] for row in (data or {}).get("unresponsive_engines")
                 or [] if row and row[0]]
        if stuck:
            note("engines suspended: %s" % ", ".join(stuck[:3]))
    return hits


def page_text(url, limit=MAX_TEXT):
    """Prose from one page; the search snippet when the page gives none."""
    try:
        text = paragraphs(_get(url), limit)
    except Exception:
        text = ""
    if len(text) >= 200:
        return text
    return SNIPPETS.get(url, "") or text


def main(argv):
    import argparse
    import json

    parser = argparse.ArgumentParser(description="recursive cited research")
    parser.add_argument("topic")
    parser.add_argument("--target", type=int, default=2500)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    result = run(args.topic, searx_search, page_text,
                 target_words=args.target, max_rounds=args.rounds)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(result["markdown"])
        print("wrote %s" % args.out)
    print(json.dumps({"rounds": len(result["rounds"]),
                      "claims": len(result["claims"]),
                      "sources": len(result["sources"]),
                      "words": result["words"],
                      "pages": result["pages"],
                      "met": result["met"]}, indent=2))
    return 0 if result["met"] else 1
