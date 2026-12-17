"""Web lookup condenser for the model.

Doctrine: the model never generates - a web lookup is a FETCH plus an
extractive condensation, the same shape as the docs layer's answers:
fixed selection rules, leading finished sentences, every line cited to
its source URL. Nothing is recorded.

The backend is the local SearXNG instance (docker dsh-searxng on :8888,
overridable via REBAR_SEARX_URL): queries leave through the self-hosted
proxy, not through a direct integration with any engine. When the proxy
is down, the model abstains honestly ("web unreachable") - it never
guesses from thin air.
"""
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request

try:  # imported as a package (tool_system.web_fetch)
    from .grounding_tiers import STOPWORDS, grounded
except ImportError:  # imported flat: tool_system/ is on sys.path
    from grounding_tiers import STOPWORDS, grounded

SEARX = os.environ.get("REBAR_SEARX_URL", "http://localhost:8888")
UA = "rebar-model/1.0 (local recall engine)"
TIMEOUT = 8
MAX_BYTES = 512 * 1024
TOP = 3            # results condensed into the answer
SNIPPET_MAX = 320  # per-result snippet budget

# A definition should come from documentation or an encyclopedia before a
# video or a social post. Matching is by host suffix, so en.wikipedia.org
# counts as wikipedia.org and not as some unrelated host that merely contains
# the name.
PREFERRED_HOSTS = (
    "wikipedia.org", "wikidata.org", "developer.mozilla.org",
    "docs.python.org", "gnu.org", "kernel.org", "man7.org",
)
DEPRIORITISED_HOSTS = (
    "youtube.com", "youtu.be", "reddit.com", "twitter.com", "x.com",
    "facebook.com", "tiktok.com", "quora.com",
)
VIDEO_SOCIAL_HOSTS = DEPRIORITISED_HOSTS + (
    "vimeo.com", "dailymotion.com", "twitch.tv", "instagram.com",
    "threads.net", "bsky.app", "t.me",
)
VIDEO_SOCIAL_PATH = re.compile(
    r"/(?:watch|video|videos|embed|shorts|reel|reels|clip|clips|status|"
    r"post|posts)(?:/|$)|\.(?:mp4|webm|mov|m3u8)(?:$|\?)", re.I)
# A video or social snippet that narrates itself is not a definition, however
# well its title matches the subject.
NARRATION = re.compile(
    r"\b(?:in this video|this video|watch|subscribe|like and subscribe)\b",
    re.I)

# Lower is better. A Stack Overflow question is a fallback inside the
# preferred group; a video or social post sits below every ordinary row.
HOST_PREFERRED = 0
HOST_FALLBACK = 1
HOST_NEUTRAL = 2
HOST_DEPRIORITISED = 3

# A disambiguation or list page names topics, it does not define one. Its
# wording is the tell, so it is rejected before anything is cited.
LIST_PAGE = re.compile(
    r"\b(?:may refer to|can refer to|topics referred to by|"
    r"referred to by the same term|disambiguation|list of|index of|"
    r"is a list)\b", re.I)

# Definition-shaped prose: a copula with a noun phrase after it, or one of
# the verbs an encyclopedic lead uses.
DEFINITION_CUE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:a|an|the|one|used|known|also|free|open|"
    r"software|program|command|shell|interpreter|family|computer|layer|"
    r"set|tool|language|implementation|collection|interactive)\b"
    r"|\b(?:refers to|means|denotes|provides|describes|consists of)\b", re.I)


def _first_sentences(text, budget=SNIPPET_MAX):
    """Extractive condensation, docs-layer style: keep the leading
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


SUBJECT_PREFIX = re.compile(
    r"^(?:what|who|which|whose)\s+(?:is|are|was|were)\s+"
    r"(?:a|an|the)?\s*", re.I)


def _subject(query):
    """The name inside a definition question: "what is bash?" -> "bash".

    The scraper engines that answer a bare subject ("bash") find nothing for
    the sentence that names it ("what is bash"), so a definition question is
    asked as the subject it defines. Anything else is returned unchanged.
    """
    q = re.sub(r"\s+", " ", (query or "")).strip()
    m = SUBJECT_PREFIX.match(q)
    if not m:
        return q
    rest = q[m.end():].strip(" ?.!,")
    return rest or q


def _subject_words(query):
    """The subject to search for, without its leading article.

    "what is a shell" names the subject "a shell", and the article is how
    English asks the question, not part of what is being asked about: the
    engine has an article for "shell" and none for "a shell".
    """
    q = _subject(query)
    if SUBJECT_PREFIX.search(query or ""):
        return re.sub(r"^(?:a|an|the)\s+", "", q, flags=re.I) or q
    return q


def _bang_query(query):
    """A query that reaches a keyless engine while the general ones are down.

    Brave and Google CSE answer 429 and DuckDuckGo answers a CAPTCHA, and a
    bare query is served by those or by nothing. A bang names the engine
    instead, so a definition still has a path: Wikipedia for the subject when
    the question opens with "what is", and MDN as the fallback for anything
    else. A query that already names an engine keeps its bang.
    """
    q = (query or "").strip()
    if q.startswith("!"):
        return None
    return "!wp %s" % q if SUBJECT_PREFIX.match(q) else "!mdn %s" % q


def _sense_query(query):
    """The encyclopedic sense of a disambiguated subject.

    "Bash" and "Shell" are disambiguation pages; the proxy's Wikipedia
    engine resolves ``<subject>_(unix)`` to the article a developer means
    ("Bash (Unix shell)", "Unix shell"). Only definition questions get
    this attempt, and only after the plain ones came back as list pages.
    """
    if not SUBJECT_PREFIX.match(query or ""):
        return None
    s = _subject_words(query)
    return "!wp %s_(unix)" % s if s else None


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _list_page(title, text):
    return bool(LIST_PAGE.search("%s %s" % (title or "", text or "")))


def _rows(data):
    """One row shape for everything the proxy returned: result rows and
    infoboxes. An infobox is a definition the search index already
    extracted ("Bash is an interactive command interpreter ..."), so it
    competes with the snippets instead of being dropped."""
    rows = []
    for r in (data or {}).get("results") or []:
        rows.append({"title": r.get("title") or "",
                     "snippet": r.get("content") or "",
                     "url": r.get("url") or ""})
    for ib in (data or {}).get("infoboxes") or []:
        rows.append({"title": ib.get("infobox") or "",
                     "snippet": ib.get("content") or "",
                     "url": ib.get("id") or ib.get("url") or ""})
    return rows


def _hostname(url):
    try:
        return (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _on_host(host, domain):
    return host == domain or host.endswith("." + domain)


def _host_tier(row):
    """Preference class for one row's URL: preferred, fallback, neutral or
    deprioritised. The URL is already known to be citable when this is used
    from the ranker, but the helper stays safe for a direct call."""
    url = _clean_url((row or {}).get("url"))
    if not url:
        return HOST_NEUTRAL
    host = _hostname(url)
    path = (urllib.parse.urlsplit(url).path or "").lower()
    if _on_host(host, "stackoverflow.com"):
        # a question page is a fallback definition; tags, users and the ask
        # form are not definitions at all
        if path.startswith("/questions/") and not path.startswith(
                "/questions/ask"):
            return HOST_FALLBACK
        return HOST_NEUTRAL
    if _on_host(host, "archlinux.org"):
        return HOST_PREFERRED if path.startswith("/wiki") else HOST_NEUTRAL
    if any(_on_host(host, d) for d in PREFERRED_HOSTS):
        return HOST_PREFERRED
    if any(_on_host(host, d) for d in VIDEO_SOCIAL_HOSTS):
        return HOST_DEPRIORITISED
    if VIDEO_SOCIAL_PATH.search(path):
        return HOST_DEPRIORITISED
    return HOST_NEUTRAL


def _definition_score(row, subject):
    """How well one row defines ``subject``; <= 0 means unusable.

    A title that is the subject (or the subject plus a parenthetical
    sense) outranks a title that merely mentions it, definition-shaped
    prose outranks a fragment, and list-page wording disqualifies the row
    outright however high the rest scores.
    """
    title = (row or {}).get("title") or ""
    text = re.sub(r"\s+", " ", (row or {}).get("snippet") or "").strip()
    if not _clean_url((row or {}).get("url")) or not text:
        return -1
    if _list_page(title, text):
        return -1
    tier = _host_tier(row)
    if tier == HOST_DEPRIORITISED and NARRATION.search(text):
        return -1
    st, ss = _norm(title), _norm(subject)
    score = 0
    if ss and st == ss:
        score += 6
    elif ss and st.startswith(ss + " "):
        score += 4
    elif ss and ss in st:
        score += 2
    if DEFINITION_CUE.search(text):
        score += 3
    if ss and re.match(r"^(?:a |an |the )?%s\b" % re.escape(ss), _norm(text)):
        score += 2
    words = len(text.split())
    if words >= 6:
        score += 1
    if words >= 12:
        score += 1
    return score


def _rank_rows(rows, subject):
    """Usable rows, best definition first; stable on ties.

    Host preference is a tier before the definition score, so every
    preferred row is used before any deprioritised one.
    """
    scored = []
    for i, row in enumerate(rows or []):
        s = _definition_score(row, subject)
        if s > 0:
            scored.append((_host_tier(row), s, i, row))
    scored.sort(key=lambda t: (t[0], -t[1], t[2]))
    return [row for _tier, _s, _i, row in scored]


def condense(query):
    """query -> (status, value, provenance, hits); status in ("answer",
    "abstain"). The value is a fixed-format condensation of the top
    results; provenance is the first result's URL (None on abstain); hits
    is the same selection as structured rows, so a caller can cite them
    ([1], [2]) instead of pasting raw bullet lines."""
    # A bare query is served by the general engines, and those are exactly the
    # ones that refuse this host. The subject first, then the bang that reaches
    # a keyless engine, then the query as typed: the first attempt whose rows
    # define the subject answers, so a working general engine still wins when
    # it comes back. List pages never answer: an attempt that returned only
    # disambiguation rows is not a result, it is a reason to try the next one.
    subject = _subject_words(query)
    attempts = []
    for attempt in (_subject_words(query), _bang_query(query),
                    _sense_query(query), query):
        if attempt and attempt not in attempts:
            attempts.append(attempt)
    best = []
    saw_rows = False
    failure = None
    for attempt in attempts:
        try:
            data = _fetch(attempt)
        except Exception as e:
            failure = "web unreachable: %s" % (str(e) or e.__class__.__name__)
            continue
        rows = _rows(data)
        saw_rows = saw_rows or bool(rows)
        ranked = _rank_rows(rows, subject)
        if ranked:
            best = ranked
            break
    if not best:
        if saw_rows:
            return ("abstain", "no definition found for '%s'" % query,
                    None, [])
        if failure is not None:
            return ("abstain", failure, None, [])
        return ("abstain", "no web results for '%s'" % query, None, [])
    hits = []
    for row in best[:TOP]:
        title = (row.get("title") or "").strip()
        body = _first_sentences(row.get("snippet") or "")
        href = _clean_url(row.get("url"))
        if not href or not body:
            continue
        hits.append({"title": title, "snippet": body, "url": href})
    if not hits:
        return ("abstain", "no web results for '%s'" % query, None, [])
    summary, sources = digest(query, hits)
    value = summary
    if sources:
        value = "%s\n\n**Sources**\n%s" % (summary, sources)
    return ("answer", value, hits[0]["url"], hits)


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


def _definition_sentence(sentence, title, subject):
    """The lead sentence as a definition of the subject.

    A snippet that already opens with the subject (or with an article-led
    noun phrase: "A Unix shell is ...") is kept verbatim. A fragment gets
    the subject as its grammatical subject, so the answer reads as a
    definition instead of a bare label ("Bash is GNU Bourne-Again SHell").
    """
    s = (sentence or "").strip()
    if not s:
        return ""
    low = s.lower()
    names = [_norm(title), _norm(subject)]
    if any(n and (low.startswith(n + " ") or low.startswith(n + " is"))
           for n in names):
        return s
    if re.match(r"^(?:a|an|the)\s+\S+.*?\b(?:is|are)\b", s, re.I):
        return s
    label = (subject or title or "").strip()
    if not label:
        return s
    label = label[:1].upper() + label[1:]
    return "%s is %s" % (label, s[:1].lower() + s[1:])


OPENERS = ("In short, ", "Put simply, ")

# A trailing participial clause that can be moved: a participle followed by
# the preposition that opens its phrase ("developed for ...", "written in
# ...", "based on ..."). A participle followed by a noun belongs to the noun
# phrase ("programming language") and stays where it is.
TRAILING_CLAUSE = re.compile(
    r"^(?P<core>.+?)\s+(?P<clause>(?:[a-z]+ed|built|made|written|known|set|"
    r"cut|run|held|given|taken)\s+(?:for|by|in|on|to|from|as|with|at|into|"
    r"over|under|using)\b.+)$", re.I)
COPULA = re.compile(
    r"^(?P<subj>.+?)\s+(?P<cop>is|are|was|were)\s+(?P<rest>.+)$", re.I)

# A stuttered definition repeats its copula or its subject: "X is is Y",
# "X is (X) is Y", "X is , also known as A, is Y", "X is x is Y". The repair
# keeps every content word and only drops a stopword copula or adds an
# appositive "or"; the grounding gate still decides whether it is honest.
STUTTER_COPULA = re.compile(
    r"^(?P<subject>.+?)\s+is\s+is\s+(?P<rest>.+)$", re.I)
STUTTER_PAREN = re.compile(
    r"^(?P<subject>.+?)\s+is\s+(?P<aside>\([^)]*\))\s+is\s+(?P<rest>.+)$",
    re.I)
STUTTER_COMMA = re.compile(
    r"^(?P<subject>.+?)\s+is\s*,\s*(?P<aside>[^,]+)\s+is\s+(?P<rest>.+)$",
    re.I)
STUTTER_SUBJECT = re.compile(
    r"^(?P<subject>.+?)\s+is\s+(?P<second>[A-Za-z][^,]*?)\s+is\s+"
    r"(?P<rest>.+)$", re.I)


def _strip_opener(text):
    for op in OPENERS:
        if text.startswith(op):
            return text[len(op):]
    return text


def _gate(candidate, source):
    """True when a rendering is grounded in the source span.

    Tier A anchors (numbers, dates, versions, code, proper nouns) must
    survive verbatim, negation polarity must not flip, and Tier B words may
    differ only by inflection or a curated synonym. A rejection is final:
    nothing is repaired into acceptance.
    """
    return grounded(_strip_opener(candidate), source)


def _grounded_or_verbatim(candidate, source):
    """Fail closed: a rejected rendering becomes the clean extractive
    sentence, never a partially accepted paraphrase."""
    if _gate(candidate, source):
        return candidate
    return (source or "").strip()


def _reorder_parts(sentence):
    """(subject, copula, complement, trailing clause) or None."""
    m = COPULA.match(sentence or "")
    if not m:
        return None
    rest = TRAILING_CLAUSE.match(m.group("rest"))
    if not rest or not rest.group("core").strip():
        return None
    return (m.group("subj").strip(), m.group("cop"),
            rest.group("core").strip(), rest.group("clause").strip().rstrip("."))


def _repair_copula(sentence):
    """One stutter-free form of a claim, or "" when there is no stutter.

    Every repair is built only from words already in the sentence: a
    duplicated copula is dropped, a parenthetical aside is moved next to its
    subject, or a repeated subject becomes an appositive. The candidate must
    pass the same grounding gate as every other rendering, so a repair
    that loses or substitutes a content word is refused.
    """
    s = (sentence or "").strip()
    if not s:
        return ""
    m = STUTTER_COPULA.match(s)
    if m:
        cand = "%s is %s" % (m.group("subject").strip(),
                             m.group("rest").strip())
        if _gate(cand, s):
            return cand
    m = STUTTER_PAREN.match(s)
    if m:
        cand = "%s %s is %s" % (m.group("subject").strip(),
                                m.group("aside").strip(),
                                m.group("rest").strip())
        if _gate(cand, s):
            return cand
    m = STUTTER_COMMA.match(s)
    if m:
        cand = "%s, %s, is %s" % (m.group("subject").strip(),
                                   m.group("aside").strip(),
                                   m.group("rest").strip())
        if _gate(cand, s):
            return cand
    m = STUTTER_SUBJECT.match(s)
    if m:
        subject = m.group("subject").strip()
        second = m.group("second").strip()
        if _norm(second) != _norm(subject):
            second = second[:1].upper() + second[1:]
            cand = "%s, or %s, is %s" % (subject, second,
                                         m.group("rest").strip())
            if _gate(cand, s):
                return cand
    return ""


def _realisations(sentence, first=False):
    """Every honest shape of one claim, verbatim first.

    A trailing clause may move to the front, into a comma aside, or behind a
    comma; the first claim of an answer may also carry a discourse opener.
    Nothing is generated: every form is built from the sentence's own words,
    and any form the grounding gate rejects is dropped.
    """
    s = (sentence or "").strip().rstrip(" .")
    if not s:
        return []
    repaired = _repair_copula(s)
    base = repaired or s
    forms = [base]
    parts = _reorder_parts(base)
    if parts:
        subj, cop, core, clause = parts
        forms.append("%s, %s, %s %s" % (subj, clause, cop, core))
        forms.append("%s %s %s, %s" % (subj, cop, core, clause))
        forms.append("%s, %s %s %s" % (clause[:1].upper() + clause[1:],
                                      subj, cop, core))
    if first and (parts or repaired):
        forms.extend(op + base for op in OPENERS)
    out = []
    for f in forms:
        if f not in out and _gate(f, s):
            out.append(f)
    return out


def _stable_index(url, n):
    """A stable index in [0, n): the source URL is the only seed."""
    if n <= 1:
        return 0
    h = hashlib.sha256((url or "").strip().encode("utf-8")).hexdigest()
    return int(h[:12], 16) % n


def _realise(sentence, url, first=False):
    """One honest rendering of a claim, chosen stably by source URL.

    The same page always reads the same way; different pages land on
    different forms. No ``random``: a fixed hash of the URL is the seed.
    The chosen form is gated once more, so a rejected rendering falls back
    to the verbatim sentence instead of being emitted.
    """
    forms = _realisations(sentence, first)
    chosen = forms[_stable_index(url, len(forms))] if forms else ""
    return _grounded_or_verbatim(chosen, sentence)


def digest(query, hits):
    """hits -> (summary_markdown, sources_markdown). Deterministic
    extractive summary, docs-layer doctrine: one leading finished
    sentence per distinct source, each cited ``[n]``, and the numbered
    source list underneath. No generation, no ranking invention."""
    kept = []
    seen = set()
    for h in hits or []:
        url = _clean_url((h or {}).get("url"))
        title = (h or {}).get("title") or ""
        snip = re.sub(r"\s+", " ", ((h or {}).get("snippet") or "")).strip()
        if not url or not snip:
            continue
        if _list_page(title, snip):
            continue
        if url in seen:
            continue
        if any(_same_claim(snip, s) for _t, s, _u in kept):
            continue
        seen.add(url)
        kept.append((title, snip, url))
        if len(kept) >= TOP:
            break
    if not kept:
        return ("", "")
    claims = []
    for i, (title, snip, url) in enumerate(kept, 1):
        sent = _lead_sentence(snip, title)
        if i == 1:
            sent = _definition_sentence(sent, title, _subject_words(query))
            sent = _realise(sent, url, first=True)
        claims.append("%s [%d]." % (sent, i))
    sources = "\n".join("%d. [%s](%s)" % (i, t or _host(u), u)
                        for i, (t, _s, u) in enumerate(kept, 1))
    return (" ".join(claims), sources)
