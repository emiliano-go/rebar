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
import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter

import net_guard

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
    r"\b(?:in this video|this video|watch|subscribe|like and subscribe|"
    r"thanks for watching)\b",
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
    # the search proxy is operator configuration: allow exactly its host,
    # not every private address, and pin the connection like any other fetch
    host = urllib.parse.urlsplit(SEARX).hostname or ""
    with net_guard.open_url(
            req, timeout=TIMEOUT,
            allow_address=lambda ip, name: name == host) as r:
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

    The sentence is stripped of punctuation, not of a list of ASCII marks: a
    person typing on a Spanish keyboard writes "quark¿?" and a person on a
    phone writes "quark?!", and either one sent literal to the engine returns
    fragments about a differently-named thing. Trailing and leading
    non-word characters go, keeping an internal hyphen or apostrophe that a
    name may legitimately carry ("c-reactive", "o'neill").
    """
    q = re.sub(r"\s+", " ", (query or "")).strip()
    m = SUBJECT_PREFIX.match(q)
    if not m:
        return q
    rest = _strip_edge_punctuation(q[m.end():])
    return rest or q


def _strip_edge_punctuation(text):
    """Drop leading and trailing characters that are not part of a word.

    `\\W` is Unicode-aware, so "¿", "¡", "«", "»" and "…" are punctuation here,
    while letters with diacritics stay letters.
    """
    return re.sub(r"^[\W_]+|[\W_]+$", "", text or "", flags=re.UNICODE)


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


def _alt_bang_query(query):
    """The other keyless engine, after the first bang returned nothing.

    The two engines cover different subjects: Wikipedia has the general
    subject and MDN has the code one, and a question carries no reliable
    label saying which it is. Trying both is what keeps a definition alive
    when only one of them is responsive, instead of abstaining after the
    first guess.
    """
    q = (query or "").strip()
    if q.startswith("!"):
        return None
    s = _subject_words(q)
    if not s:
        return None
    return "!mdn %s" % s if SUBJECT_PREFIX.match(q) else "!wp %s" % s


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


# A snippet is evidence only when it is a sentence about the subject, in the
# question's language. These checks are deliberately small, fail-closed
# heuristics: when nothing survives, condense() abstains instead of citing a
# fragment.
LANGUAGE_STOPWORDS = {
    "en": frozenset("""
        a an and are as at be been being but by can could did do does for from
        had has have he her him his how i if in into is it its may me might
        must my no not of on or our she should so than that the their them
        then there these they this to was we were what when where which who
        why will with would you your
    """.split()),
    "es": frozenset("""
        a al algo como con de del el ella ellas ellos en es esa ese eso esta
        está están este esto fue ha han hasta hay la las lo los más me mi muy
        no o para pero por que qué se sin sobre son su sus también te tiene
        tienen tu un una uno y ya
    """.split()),
}
LANGUAGE_NAMES = {"en": "English", "es": "Spanish"}
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_DATE_LED = re.compile(
    r"^\s*(?:(?:19|20)\d{2}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{2}|\d{4})"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"[a-z]*\.?\s+\d{2,4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
    r"\s+\d{1,2},?\s+\d{2,4})", re.I)
_MONTHS = frozenset("jan feb mar apr may jun jul aug sep oct nov dec".split())
_FINITE_VERB_WORDS = frozenset("""
    is are was were am be been being has have had do does did can could will
    would shall should may might must provides means refers denotes describes
    consists uses includes contains allows enables serves acts works runs
    returns defines represents forms carries appears supports offers takes
    gives makes keeps holds starts ends comes goes says explains watches
    combine form played contested won released developed written based known
    called named implemented designed created built made found held given
    taken run set cut es son era eran fue fueron está están tiene tienen puede
    pueden hay ha han
""".split())
_VERB_SUFFIX = re.compile(r"(?:ed|ó|aron|ieron|ió|aba|ían|ece|ecen)$", re.I)
_PREDICATE_START = frozenset("""
    is are was were am has have had do does did can could will would should
    may might must es son era eran fue fueron está están
""".split())


def _words(text):
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def _language_scores(text):
    words = _words(text)
    return {lang: sum(1 for w in words if w in stop)
            for lang, stop in LANGUAGE_STOPWORDS.items()}


def _language(text):
    """The dominant stopword language of ``text``, or None when unclear."""
    scores = _language_scores(text)
    if not scores:
        return None
    lang, count = max(scores.items(), key=lambda kv: kv[1])
    if count < 2:
        return None
    if sum(1 for c in scores.values() if c == count) > 1:
        return None
    return lang


def _language_allowed(text, question_lang):
    """False when a snippet is dominated by another language's stopwords."""
    if not question_lang:
        return True
    snippet_lang = _language(text)
    if snippet_lang is None or snippet_lang == question_lang:
        return True
    scores = _language_scores(text)
    own = scores.get(snippet_lang, 0)
    asked = scores.get(question_lang, 0)
    return not (own >= 2 and own > asked)


def _has_finite_verb(text):
    words = _words(text)
    if any(w in _FINITE_VERB_WORDS for w in words):
        return True
    return any(_VERB_SUFFIX.search(w) for w in words)


def _starts_with_predicate(text):
    words = _words(text)
    return bool(words) and words[0] in _PREDICATE_START


def _number_dominated(text):
    """True for a date-led fragment or a snippet mostly made of dates/numbers."""
    if _DATE_LED.match(text or ""):
        return True
    tokens = re.findall(r"[^\W\d_]+|\d+(?:[.,]\d+)*", text or "", re.UNICODE)
    if not tokens:
        return True
    dated = sum(1 for t in tokens
                if t[0].isdigit() or t.lower().rstrip(".")[:3] in _MONTHS)
    return dated >= 2 and dated * 2 >= len(tokens)


def _claim_tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower())
            if t not in STOPWORDS]


def _number_forms(word):
    """The singular and plural spellings of one noun.

    A snippet about quarks opens with "Quarks", not "Quark", and matching
    only the bare subject reads that as a label. Only English inflection
    is handled, and every form added is a form the same noun can take:
    quark/quarks, box/boxes, gene/genes, city/cities.
    """
    w = (word or "").lower()
    if not w:
        return {w}
    forms = {w}
    if w.endswith("ies") and len(w) > 3:
        forms.add(w[:-3] + "y")
    elif w.endswith("es") and len(w) > 2:
        forms.add(w[:-2])
        forms.add(w[:-1])
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 1:
        forms.add(w[:-1])
    elif w.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(w + "es")
    elif w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        forms.add(w[:-1] + "ies")
    else:
        forms.add(w + "s")
    return forms


def _name_forms(name):
    """A name with its last word in either number: "quark" -> quark/quarks."""
    parts = (name or "").split()
    if not parts:
        return set()
    head, last = parts[:-1], parts[-1]
    return {" ".join(head + [f]) for f in _number_forms(last)}


def _names_subject(text, subject, title=""):
    """True when the text already names the subject, singular or plural.

    A lead that names its subject is kept as written: prefixing the label
    would produce "Quark is quarks are ...". A fronted clause may carry the
    subject after a comma ("Having gained adoption, Bash is ..."), so the
    part after the comma is checked too.
    """
    t = _norm(text)
    if not t:
        return False
    for name in (_norm(subject), _norm(title)):
        for form in _name_forms(name):
            if t == form or t.startswith(form + " "):
                return True
    m = re.match(r"^[^,]{1,80},\s*(.+)$", (text or "").strip())
    return bool(m) and _names_subject(m.group(1), subject, title)


def _label_only(text, subject, title=""):
    """True when the snippet names the subject and says nothing about it."""
    t = _norm(text)
    if not t:
        return True
    names = [n for n in (_norm(subject), _norm(title)) if n]
    for name in names:
        for form in _name_forms(name):
            if t == form:
                return True
            if t.startswith(form + " "):
                rest = t[len(form):].strip()
                rest = re.sub(r"^(?:is|are|was|were|be|means|refers to)\b",
                              "", rest).strip()
                rest = re.sub(r"^(?:a|an|the)\b", "", rest).strip()
                if not rest:
                    return True
    subject_tokens = set(_claim_tokens(subject))
    body_tokens = set(_claim_tokens(t))
    return bool(body_tokens) and body_tokens <= subject_tokens


def _restates_subject(text, subject, title=""):
    """True when the text already names the subject, singular or plural.

    Distinct from _label_only, which the snippet filter uses to reject a
    bare title: a full sentence about quarks is not a label, but it must
    still be kept as written rather than prefixed with "Quark is".
    """
    return _label_only(text, subject, title) or _names_subject(
        text, subject, title)


def _snippet_usable(text, subject, title=""):
    """A snippet worth citing: a sentence about the subject, not a label."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return False
    if text.split()[-1].lower().strip(".,;:!?") in _DANGLING:
        # a proxy-clipped snippet ends mid-phrase ("... added to the"):
        # citing it would paste a thought that never finished
        return False
    if _label_only(text, subject, title):
        return False
    if _starts_with_predicate(text):
        return False
    if not _has_finite_verb(text):
        return False
    if _number_dominated(text):
        return False
    return True


_DANGLING = frozenset("of to in for with by and or the a an".split())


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


def _definition_score(row, subject, question_lang=None):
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
    if not _snippet_usable(text, subject, title):
        return -1
    if not _language_allowed(text, question_lang):
        return -1
    # A row that shares less than half of the subject's content words is
    # not about the subject, however definition-shaped its prose is: the
    # MDN fallback used to answer "who won the football world cup in 2022"
    # with pages about the World Wide Web because "world" was the only
    # word they had in common. One-token subjects (a definition's name)
    # are exempt - they have no majority to lose.
    subj_tokens = set(_claim_tokens(subject))
    row_tokens = set(_claim_tokens("%s %s" % (title, text)))
    if len(subj_tokens) >= 2 and len(subj_tokens & row_tokens) * 2 < len(
            subj_tokens):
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


def _rank_rows(rows, subject, question_lang=None):
    """Usable rows, best definition first; stable on ties.

    Host preference is a tier before the definition score, so every
    preferred row is used before any deprioritised one.
    """
    scored = []
    for i, row in enumerate(rows or []):
        s = _definition_score(row, subject, question_lang)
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
    question_lang = _language(query)
    # The subject alone reaches a keyless engine because the general ones
    # refuse this host; the question as typed is the first rung so a general
    # engine answers in its own words when one is working. A less common
    # language gets its question first: the wording a person chose is the
    # better query in the language they chose it in.
    general = query if question_lang == 'en' else _bang_query(query)
    attempts = []
    for attempt in (general, subject, _bang_query(query),
                    _alt_bang_query(query), _sense_query(query), query):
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
        ranked = _rank_rows(rows, subject, question_lang)
        if ranked:
            best = ranked
            break
    if not best:
        if saw_rows:
            if question_lang and not any(
                    _language_allowed(r.get("snippet") or "", question_lang)
                    for r in rows):
                return ("abstain",
                        "no source in %s for '%s'" % (
                            LANGUAGE_NAMES.get(question_lang,
                                               question_lang.upper()),
                            query),
                        None, [])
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
    summary, sources, chosen = _digest(query, hits)
    if not summary:
        return ("abstain", "no definition found for '%s'" % query, None, [])
    # The rows the summary cites, in the order [1], [2] ... name them. The
    # ranked rows are a superset: a caller that paired them with the source
    # lines (provenance, cited material) was pairing different lists.
    hits = [{"title": t, "snippet": s, "url": u} for t, s, u in chosen]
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


# A source line is ``[title](url)``, and both halves come from the search
# index, which echoes whatever a page's title and URL happen to be. A title
# carrying "](" closes the label and opens a link of the attacker's choosing
# ("Quark](https://evil.example) [x"), and a newline starts a new line of the
# answer. Neither may survive into the citation, so the label keeps only
# characters that cannot end it, and the URL is percent-encoded.
_MD_LABEL_BAD = re.compile(r"[\\\[\]()<>`*_#|]")
_MD_URL_SAFE = ":/?#[]@!$&'*+,;=%~"


def _md_label(text, url=""):
    """A source title that stays inside its own Markdown link label."""
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or ""))
    s = _MD_LABEL_BAD.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" .-")
    if not s:
        s = _host(url) or "source"
    return s[:120]


def _md_url(url):
    """A link destination with the characters that would end it encoded."""
    return urllib.parse.quote(url or "", safe=_MD_URL_SAFE)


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


# A fragment may open with the copula itself ("is an open standard"). Only a
# copula WORD matches: the boundary keeps "wasabi" from looking like "was"
# and a noun ending in "s" from being read as a verb.
LEADING_COPULA = re.compile(r"^(?:is|are|was|were)\b\s*", re.I)
LEADING_PAREN = re.compile(r"^\((?P<aside>[^)]*)\)\s*(?P<rest>.+)$")
LEADING_PARTICIPLE = re.compile(r"^[A-Za-z]+(?:ed|ing)\b", re.I)


def _complete_sentence(text):
    """True when the text already has its own subject and finite verb.

    Only a fragment needs the label as its grammatical subject. A complete
    sentence about something else would become nonsense if the label were
    glued on ("Bash is quarks are ..."), so it is kept as written.
    """
    s = (text or "").strip()
    if not s or LEADING_COPULA.match(s) or LEADING_PAREN.match(s):
        return False
    if _starts_with_predicate(s) or LEADING_PARTICIPLE.match(s):
        return False
    return _has_finite_verb(s)


def _definition_sentence(sentence, title, subject):
    """The lead sentence as a definition of the subject.

    A snippet that already opens with the subject (or with an article-led
    noun phrase: "A Unix shell is ...") is kept verbatim. A fragment gets
    the subject as its grammatical subject, so the answer reads as a
    definition instead of a bare label ("Bash is GNU Bourne-Again SHell").
    A fragment that already opens with a copula or a parenthetical keeps
    that opening: "is an open standard" becomes "Json is an open
    standard", never "Json is is an open standard".
    """
    s = (sentence or "").strip()
    if not s:
        return ""
    low = s.lower()
    names = [_norm(title), _norm(subject)]
    if any(n and re.match(r"^%s\b" % re.escape(n), low) for n in names):
        return s
    if re.match(r"^(?:a|an|the)\s+\S+.*?\b(?:is|are)\b", s, re.I):
        return s
    if _complete_sentence(s):
        return s
    if (_restates_subject(s, subject, title) or not _has_finite_verb(s)
            or _number_dominated(s)):
        return s
    label = (subject or title or "").strip()
    label = re.sub(r"^[\W_]+|[\W_]+$", "", label, flags=re.UNICODE)
    if not label:
        return s
    label = label[:1].upper() + label[1:]
    if LEADING_COPULA.match(s):
        # the fragment already supplies the verb: the label joins it, and
        # a second copula is never manufactured
        return "%s %s" % (label, s)
    m = LEADING_PAREN.match(s)
    if m:
        rest = m.group("rest").strip()
        if LEADING_COPULA.match(rest):
            return "%s (%s) %s" % (label, m.group("aside").strip(), rest)
        return s
    return "%s is %s" % (label, s[:1].lower() + s[1:])


OPENERS = ("In short, ", "Put simply, ")

# A trailing participial clause that can be moved: a participle followed by
# the preposition that opens its phrase ("developed for ...", "written in
# ...", "based on ..."). A participle followed by a noun belongs to the noun
# phrase ("programming language") and stays where it is.
TRAILING_CLAUSE = re.compile(
    r"^(?P<core>.+?)\s+(?P<clause>(?:[a-z]+ed|[a-z]+ing|built|made|written|"
    r"known|set|cut|run|held|given|taken)\s+(?:for|by|in|on|to|from|as|with|"
    r"at|into|over|under|using)\b.+)$", re.I)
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


# A modifier of the subject that can move without changing a content word.
# A relative clause becomes non-restrictive when it moves ("that is free"
# -> "which is free"); "that" and "which" are both stopwords, so the
# content-token gate still holds.
RELATIVE_CLAUSE = re.compile(
    r"^(?P<core>.+?)\s+(?P<clause>(?:that|which|who)\s+.+)$", re.I)
PARENTHETICAL = re.compile(r"\((?P<aside>[^)]*)\)")
# A comma already marks the clause as non-restrictive, so it is safe to
# move even when the participle is followed by a noun instead of a
# preposition ("..., providing reliable delivery of bytes").
COMMA_CLAUSE = re.compile(
    r"^(?P<core>.+?),\s*(?P<clause>(?:[a-z]+ing|[a-z]+ed)\b.+)$", re.I)
APPOSITIVE = re.compile(
    r"^(?P<subj>[^,()]+?)\s*,\s*(?P<aside>[^,()]+?)\s*,\s*"
    r"(?P<cop>is|are|was|were)\s+(?P<core>.+)$", re.I)
# Only a complement that is a determiner-led noun phrase inverts into a
# subject ("the GNU shell is Bash"); a predicative phrase ("used for X")
# does not.
INVERTIBLE = re.compile(r"^(?:a|an|the)\s+\S", re.I)


def _cap(text):
    return (text[:1].upper() + text[1:]) if text else text


def _reorder_parts(sentence):
    """Movable pieces of a claim, each a dict of subj, cop, core, aside and
    kind ("relative", "parenthetical", "participle", "appositive").

    Every piece is a modifier the sentence already carries, so moving it
    can never invent a word: a trailing relative clause, a parenthetical, a
    trailing participial clause, or an appositive between subject and
    copula. Empty when nothing can move.
    """
    s = (sentence or "").strip()
    if not s:
        return []
    m = APPOSITIVE.match(s)
    if m:
        return [{"subj": m.group("subj").strip(), "cop": m.group("cop"),
                 "core": m.group("core").strip(),
                 "aside": m.group("aside").strip(), "kind": "appositive"}]
    m = COPULA.match(s)
    if not m:
        return []
    subj = m.group("subj").strip()
    cop = m.group("cop")
    rest = m.group("rest").strip()
    parts = []
    rm = RELATIVE_CLAUSE.match(rest)
    if rm and rm.group("core").strip():
        parts.append({"subj": subj, "cop": cop,
                      "core": rm.group("core").strip(),
                      "aside": rm.group("clause").strip().rstrip("."),
                      "kind": "relative"})
    pm = PARENTHETICAL.search(rest)
    if pm:
        core = (rest[:pm.start()] + rest[pm.end():]).strip(" ,;:")
        if core:
            parts.append({"subj": subj, "cop": cop, "core": core,
                          "aside": pm.group(0).strip(),
                          "kind": "parenthetical"})
    cm = COMMA_CLAUSE.match(rest)
    if cm and cm.group("core").strip():
        parts.append({"subj": subj, "cop": cop,
                      "core": cm.group("core").strip(" ,;:"),
                      "aside": cm.group("clause").strip().rstrip("."),
                      "kind": "participle"})
    tm = TRAILING_CLAUSE.match(rest)
    if tm and tm.group("core").strip():
        parts.append({"subj": subj, "cop": cop,
                      "core": tm.group("core").strip(" ,;:"),
                      "aside": tm.group("clause").strip().rstrip("."),
                      "kind": "participle"})
    return parts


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
        # only a repeat of the subject is a stutter: "Python (programming
        # language) is python is ..." repairs, "Bash is a shell that is ..."
        # is an ordinary relative clause and is left for _reorder_parts
        if (_norm(second) != _norm(subject)
                and (_norm(second) in _norm(subject)
                     or _norm(subject) in _norm(second))):
            second = second[:1].upper() + second[1:]
            cand = "%s, or %s, is %s" % (subject, second,
                                         m.group("rest").strip())
            if _gate(cand, s):
                return cand
    return ""


def _no_extra_repeats(candidate, source):
    """True when a rendering repeats no word more often than its source.

    The gate compares content tokens as a multiset; this also covers
    stopwords, so a moved clause may not produce "is is" or "the the".
    """
    src = Counter(re.findall(r"[a-z0-9]+", (source or "").lower()))
    for word, n in Counter(re.findall(r"[a-z0-9]+",
                                     (candidate or "").lower())).items():
        if n > 1 and n > src.get(word, 0):
            return False
    return True


def _leading_subject(sentence):
    """The subject a claim opens with: the words before its copula."""
    m = COPULA.match((sentence or "").strip())
    if not m:
        return ""
    return m.group("subj").split(",")[-1].strip()


def _subject_key(text):
    return re.sub(r"^(?:a|an|the)\s+", "", _norm(text))


def _shared_subject(a, b):
    """True when two claims name the same subject."""
    ka = _subject_key(_leading_subject(a))
    kb = _subject_key(_leading_subject(b))
    if not ka or ka != kb:
        return False
    return ka not in ("it", "this", "that", "there", "they", "he", "she")


def _opens_with_subject(text, key):
    if not key:
        return False
    t = re.sub(r"^(?:a|an|the)\s+", "", _norm(text))
    return t == key or t.startswith(key + " ")


def _invertible(core):
    core = core or ""
    return (bool(INVERTIBLE.match(core)) and "," not in core
            and ";" not in core and len(core.split()) <= 10)


def _proper_subject(subj):
    """A single named subject ("Bash", "TCP"), not an article-led phrase:
    only a name reads as the predicate of an inversion."""
    toks = (subj or "").split()
    return (len(toks) == 1 and toks[0][:1].isupper()
            and toks[0].lower() not in ("a", "an", "the"))


def _fluency(form, source, previous=None):
    """How well one gated rendering reads; higher is better.

    Deterministic and content-free: it ranks the forms the gate already
    accepted and can never add a word. It prefers a balanced comma aside,
    a sentence that opens in uppercase, no one-word fronted fragment, no
    word repeated beyond the source, and - after a claim on the same
    subject - a shape that does not name the subject again.
    """
    text = (form or "").strip()
    if not text:
        return -100.0
    score = 0.0
    words = text.split()
    if words[0][:1].islower():
        score -= 6.0
    if words[0][:1] in ",;:)":
        score -= 6.0
    body = _strip_opener(text)
    chunks = [c.strip() for c in re.split(r",\s*", body) if c.strip()]
    if len(chunks) > 1:
        lens = [len(c.split()) for c in chunks]
        opens_with_subject = _opens_with_subject(
            chunks[0], _subject_key(_leading_subject(text)))
        if min(lens) < 2 and not opens_with_subject:
            score -= 3.0            # a one-word fronted fragment
        balance = lens[1:] if opens_with_subject else lens
        score -= 0.25 * max(0, max(balance) - min(balance) - 4)
        if min(balance) >= 4:
            score += 0.5            # a balanced aside reads as a sentence
        front = chunks[0].split()
        if front and front[-1].lower() in _DANGLING:
            score -= 2.0
    src = Counter(re.findall(r"[a-z0-9]+", (source or "").lower()))
    for word, n in Counter(re.findall(r"[a-z0-9]+", text.lower())).items():
        if n > 1 and n > src.get(word, 0):
            score -= 8.0            # a word repeated that the source lacks
    if previous:
        prev = _subject_key(_leading_subject(previous))
        if _shared_subject(previous, source):
            # cohesion: two claims on one subject should not open the same
            # way twice in a row, so prefer a shape that leads elsewhere
            # (a fronted clause, an inversion) when the gate offers one.
            if _opens_with_subject(previous, prev):
                if _opens_with_subject(text, prev):
                    score -= 4.0
                else:
                    score += 3.0
                    if prev in _norm(text):
                        score += 1.0
    return score


def _best_form(forms, source, previous=None):
    """The highest-fluency form; the earliest wins a tie."""
    best = forms[0]
    best_score = _fluency(best, source, previous)
    for f in forms[1:]:
        sc = _fluency(f, source, previous)
        if sc > best_score:
            best, best_score = f, sc
    return best


def _realisations(sentence, first=False, previous=None):
    """Every honest shape of one claim, verbatim first.

    A movable modifier may go to the front, into a comma aside, or behind
    a comma; the first claim of an answer may also carry a discourse
    opener, and a claim that follows one with the same subject may invert
    so the subject is not named twice in a row. Nothing is generated:
    every form is built from the sentence's own words (a relative "that"
    may become "which", both stopwords), and any form the content-token
    gate rejects is dropped.
    """
    s = (sentence or "").strip().rstrip(" .")
    if not s:
        return []
    repaired = _repair_copula(s)
    base = repaired or s
    forms = [base]
    parts = _reorder_parts(base)
    for part in parts:
        subj, cop, core = part["subj"], part["cop"], part["core"]
        aside = part["aside"]
        if part["kind"] == "participle":
            forms.append("%s, %s, %s %s" % (subj, aside, cop, core))
            forms.append("%s %s %s, %s" % (subj, cop, core, aside))
            forms.append("%s, %s %s %s" % (_cap(aside), subj, cop, core))
        elif part["kind"] == "relative":
            rel = re.sub(r"^(?:that|which)\b", "which", aside, flags=re.I)
            # the clause stays next to the noun it modifies; it only
            # becomes non-restrictive, which is the one move that cannot
            # reassign its antecedent
            forms.append("%s %s %s, %s" % (subj, cop, core, rel))
        elif part["kind"] == "parenthetical":
            forms.append("%s %s %s %s" % (subj, aside, cop, core))
            forms.append("%s %s %s %s" % (subj, cop, core, aside))
        elif part["kind"] == "appositive":
            forms.append("%s %s %s, %s" % (subj, cop, core, aside))
    if previous and _shared_subject(previous, s):
        m = COPULA.match(base)
        if m:
            core = m.group("rest").strip()
            if _proper_subject(m.group("subj")) and _invertible(core):
                forms.append("%s %s %s" % (_cap(core), m.group("cop"),
                                           m.group("subj").strip()))
    if first and (parts or repaired):
        forms.extend(op + base for op in OPENERS)
    out = []
    for f in forms:
        if f not in out and _gate(f, s) and _no_extra_repeats(f, s):
            out.append(f)
    return out


def _realise(sentence, first=False, previous=None):
    """One honest rendering of a claim, chosen by fluency.

    Deterministic: the same claim in the same context always reads the
    same, and the choice is a score over the gated forms, not a hash of
    the source URL. The chosen form is then gated once more by the
    grounding tier and falls back to the verbatim sentence rather than
    being emitted.
    """
    forms = _realisations(sentence, first, previous)
    if not forms:
        return (sentence or "").strip()
    return _best_form(forms, sentence, previous)


_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060\ufeff]")


def _clean_prose(text):
    """One claim as prose a person would write.

    Invisible formatting characters are dropped, whitespace is collapsed,
    a space after a hyphen before a number is closed up ("spin- 1/2"),
    dangling separators go, and the sentence opens with a capital and ends
    with a full stop. Only presentation changes: no word is added,
    removed or replaced, so the claim says exactly what the source said.
    """
    s = _INVISIBLE.sub("", text or "")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=[A-Za-z0-9])-\s+(?=\d)", "-", s)
    s = s.strip(" ,;:-")
    if not s:
        return ""
    s = s[:1].upper() + s[1:]
    if s[-1] not in ".!?":
        s += "."
    return s


def _predicate(sentence):
    """The part of a claim after its leading subject and copula, or ""."""
    m = COPULA.match((sentence or "").strip())
    if not m:
        return ""
    pred = m.group("rest").strip().rstrip(" .!?")
    words = pred.split()
    if (words and words[0][:1].isupper()
            and words[0].lower() in STOPWORDS | {"the", "a", "an"}):
        words[0] = words[0].lower()
        pred = " ".join(words)
    return pred


def _compose_answer(claims):
    """[(title, sentence, url)] -> one written answer paragraph.

    The first cited claim is the lead, a complete sentence in the product's
    voice. A claim that follows it and names the same subject is folded into
    a second sentence with an anaphoric subject ("It is ... [2] and ... [3]")
    instead of being pasted as another lead, so the answer reads as prose.
    Every [n] stays attached to the words it supports and the numbering is
    the source numbering. Nothing is generated: the folded predicates are the
    claims' own words, and only the pronouns and the conjunction are new.
    """
    if not claims:
        return ""
    lead = _clean_prose(_realise(claims[0][1].rstrip(" ."), first=True))
    if not lead:
        return ""
    lead_key = _subject_key(_leading_subject(lead))
    merged = []   # (predicate, marker, copula)
    rest = []     # (sentence, marker)
    merging = True
    for i, (_title, sent, _url) in enumerate(claims[1:], 2):
        m = COPULA.match((sent or "").strip())
        key = _subject_key(_leading_subject(sent))
        pred = _predicate(sent)
        cop = m.group("cop").lower() if m else ""
        if (merging and lead_key and key == lead_key and pred
                and (not merged or merged[0][2] == cop)):
            merged.append((pred, i, cop))
        else:
            merging = False
            rest.append((sent, i))
    out = ["%s [1]." % lead.rstrip(" .!?")]
    if merged:
        cop = merged[0][2]
        pronoun = "They" if cop in ("are", "were") else "It"
        body = " and ".join("%s [%d]" % (pred, n)
                            for pred, n, _c in merged)
        out.append("%s %s %s." % (pronoun, cop, body))
    previous = out[-1]
    for sent, n in rest:
        written = _clean_prose(_realise(sent.rstrip(" ."),
                                        previous=previous))
        previous = written
        out.append("%s [%d]." % (written.rstrip(" .!?"), n))
    return " ".join(out)


def _chosen_sources(query, hits):
    """The sources a condensation will cite, in citation order.

    Split out of digest() because the caller also reports the first source
    as the answer's provenance: the ranked rows and the cited rows are not
    the same list (duplicates, unusable snippets and a second language are
    dropped), so taking hits[0] as the citation handed the reader a URL that
    [1] did not name.
    """
    question_lang = _language(query)
    subject = _subject_words(query)
    accepted = []
    seen = set()
    for h in hits or []:
        url = _clean_url((h or {}).get("url"))
        title = (h or {}).get("title") or ""
        snip = re.sub(r"\s+", " ", ((h or {}).get("snippet") or "")).strip()
        if not url or not snip:
            continue
        if _list_page(title, snip):
            continue
        if not _snippet_usable(snip, subject, title):
            continue
        if not _language_allowed(snip, question_lang):
            continue
        if url in seen:
            continue
        if any(_same_claim(snip, s) for _t, s, _u, _l in accepted):
            continue
        seen.add(url)
        accepted.append((title, snip, url, _language(snip)))
    # Prefer one source per language before a second source in the same one.
    kept = []
    deferred = []
    seen_langs = set()
    for item in accepted:
        lang = item[3]
        if lang and lang in seen_langs:
            deferred.append(item)
        else:
            if lang:
                seen_langs.add(lang)
            kept.append(item)
    kept.extend(deferred)
    kept = kept[:TOP]
    if not kept:
        return []
    chosen = []
    for title, snip, url, _lang in kept:
        sent = _lead_sentence(snip, title)
        # every claim is written, not only the first: a later fragment gets
        # the subject as its grammatical subject too, and a claim that
        # already names the subject is never prefixed with it again
        sent = _definition_sentence(sent, title, subject)
        sent = _clean_prose(sent)
        if not sent or not _snippet_usable(sent, subject, title):
            continue
        chosen.append((title, sent, url))
    return chosen


def _digest(query, hits):
    """digest() plus the chosen sources, for the caller that cites them."""
    chosen = _chosen_sources(query, hits)
    if not chosen:
        return ("", "", [])
    summary = _compose_answer(chosen)
    if not summary:
        return ("", "", [])
    sources = "\n".join("%d. [%s](%s)" % (i, _md_label(t, u), _md_url(u))
                        for i, (t, _s, u) in enumerate(chosen, 1))
    return (summary, sources, chosen)


def digest(query, hits):
    """hits -> (summary_markdown, sources_markdown). Deterministic
    extractive summary, docs-layer doctrine: one leading finished
    sentence per distinct source, each cited ``[n]``, and the numbered
    source list underneath. No generation, no ranking invention."""
    summary, sources, _chosen = _digest(query, hits)
    return (summary, sources)
