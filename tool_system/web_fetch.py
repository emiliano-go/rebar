"""Web lookup condenser for the model.

Doctrine: the model never generates - a web lookup is a FETCH plus an
extractive condensation, the same shape as the docs layer's answers:
fixed selection rules, leading finished sentences, every line cited to
its source URL. Nothing is recorded.

The backend is the local search chain in ``search_backend`` (FreeSearch on
:8899 first, then the SearXNG instance on :8888, overridable via
REBAR_SEARCH_URLS or the legacy REBAR_SEARX_URL): queries leave through the
self-hosted services, not through a direct integration with any engine.
When every backend is down, the model abstains honestly ("web unreachable")
- it never guesses from thin air.
"""
from core_py.loud import fell_back as _fell_back
import math
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict
from html import unescape as _html_unescape

import net_guard

from betterhtmlchunking import chunk_html as _better_chunk_html

try:  # imported as a package (tool_system.web_fetch)
    from .grounding_tiers import STOPWORDS, grounded
    from . import search_backend
except ImportError:  # imported flat: tool_system/ is on sys.path
    from grounding_tiers import STOPWORDS, grounded
    import search_backend

UA = "rebar-model/1.0 (local recall engine)"
TIMEOUT = 8
TOP = 3            # results condensed into the answer
SNIPPET_MAX = 320  # per-result snippet budget

# Web Search v2 bounds. Every one of them is a deterministic ceiling, not a
# tuning knob read from the environment: the same page in the same session
# produces the same answer.
MAX_SOURCES = 3        # result pages read per lookup
MAX_UNITS = 5          # selected sentences + code blocks per answer
MAX_PER_SOURCE = 2     # units one source may contribute
PAGE_TIMEOUT = 5       # seconds for one page fetch
PAGE_MAX_BYTES = 256 * 1024
# A page whose own HTML yields less readable text than this is retried
# through the extraction service (JavaScript shell, boilerplate-only page).
EXTRACT_MIN_CHARS = 200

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
    """Search JSON from the backend chain (FreeSearch, then SearXNG)."""
    return search_backend.search(query, timeout=TIMEOUT)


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


# A serialised evaluation record (an id key next to an answer key, or a
# question next to an answer) that a page happens to carry. Such a row is
# an answer key in disguise, not evidence, so it never reaches ranking.
_RECORD_ID = re.compile(r'"?\b(?:task_id|record_id|item_id|qid)\b"?\s*:', re.I)
_RECORD_ANSWER = re.compile(
    r'"\s*(?:final[ _]answer|gold[ _]answer|reference[ _]answer)\s*"\s*:', re.I)
_RECORD_QUESTION = re.compile(
    r'"?\b(?:question|ques|query|level)\b"?\s*:', re.I)


def _is_benchmark_record(*parts):
    """True when the text is a serialised benchmark record, not prose."""
    text = " ".join(str(p or "") for p in parts)
    if not _RECORD_ANSWER.search(text):
        return False
    return bool(_RECORD_ID.search(text) or _RECORD_QUESTION.search(text))


_RESTATED_DROPS = [0]
_RESTATE_RUN = 10


def _restates_query(row, query):
    """True when a row repeats a long run of the query's own words.

    A page that restates the question is a copy of the prompt (a mirror
    of a question list, a template), not evidence for it. A run of
    ``_RESTATE_RUN`` consecutive normalised words from the query is the
    signal; shorter overlaps are ordinary topical wording and are kept.
    """
    qwords = _norm(query).split()
    if len(qwords) < _RESTATE_RUN:
        return False
    text = _norm(row.get("title")) + " " + _norm(row.get("snippet"))
    hay = " " + " ".join(text.split()) + " "
    if not hay.strip():
        return False
    for start in range(len(qwords) - _RESTATE_RUN + 1):
        run = " " + " ".join(qwords[start:start + _RESTATE_RUN]) + " "
        if run in hay:
            return True
    return False


def _rows(data):
    """One row shape for everything the proxy returned: result rows and
    infoboxes. An infobox is a definition the search index already
    extracted ("Bash is an interactive command interpreter ..."), so it
    competes with the snippets instead of being dropped. Serialised
    benchmark records are dropped here (see _is_benchmark_record)."""
    rows = []
    for r in (data or {}).get("results") or []:
        title = r.get("title") or ""
        snippet = r.get("content") or ""
        url = r.get("url") or ""
        if _is_benchmark_record(title, snippet) or _is_eval_scaffold(title, snippet, url):
            continue
        rows.append({"title": title, "snippet": snippet, "url": url})
    for ib in (data or {}).get("infoboxes") or []:
        row = {"title": ib.get("infobox") or "",
               "snippet": ib.get("content") or "",
               "url": ib.get("id") or ib.get("url") or ""}
        if not _is_benchmark_record(row["title"], row["snippet"]):
            rows.append(row)
    return rows


_EVAL_FIELD = re.compile(
    r'"(?:question|answer|file_name|file_path|task_id|ground_truth)"\s*:',
    re.I)
_EVAL_INSTRUCTION = re.compile(
    r"\b(?:the answer should be a single, short string|"
    r"reliability_reasoning|give the short final answer|"
    r"you are an ai assistant|you are a helpful assistant|"
    r"first planning and reasoning trace|"
    r"file_name\\?\"|file_path\\?\")\b", re.I)
_SEARCH_PAGE_TITLE = re.compile(
    r"^\s*(?:Search:|Your search results for\b|Question\b)", re.I)
_SEARCH_PAGE_URL = re.compile(r"/search\?(?:[^ ]*&)?q=", re.I)


def _is_eval_scaffold(title, snippet, url=""):
    """Serialized QA/scaffold records are not web evidence for a question.

    Search indexes sometimes surface dataset mirrors and copied eval rows.
    Their snippets contain the question/answer record itself rather than a
    source that states the answer, so they would poison the extractive read.
    This is shape-based, not a host or benchmark allowlist.
    """
    text = " ".join(str(x or "") for x in (title, snippet, url))
    return bool(_EVAL_FIELD.search(text) or _EVAL_INSTRUCTION.search(text)
                or _SEARCH_PAGE_TITLE.search(text)
                or _SEARCH_PAGE_URL.search(str(url or "")))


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


# ---------------------------------------------------------------------------
# Web Search v2: deterministic intent, clean page text, sentence selection
# ---------------------------------------------------------------------------
# The legacy helpers above keep their contract (they are pinned by their own
# suites); this block adds the deeper condenser around them. Everything here
# is fixed arithmetic over the fetched text: no model, no sampling, no clock
# and no network beyond the page fetch the caller's mode allows.

INTENT_DEFINITION = "definition"
INTENT_HOWTO = "how_to"
INTENT_ERROR = "error_troubleshoot"
INTENT_DOCS = "docs_api"
INTENT_COMPARISON = "comparison"
INTENT_NEWS = "latest_news"
INTENT_GENERAL = "general"

_INTENT_RULES = (
    (INTENT_ERROR, re.compile(
        r"(?:\w+(?:Error|Exception)\b|traceback|\berror\b|\bfails?\b|"
        r"\bfailed\b|"
        r"address already in use|externally[- ]managed|permission denied|"
        r"no module named|cannot (?:find|import|open|connect)|"
        r"already in use|\brefused\b|segmentation fault|core dumped|"
        r"why (?:am i|does|is|do i)\b|"
        r"what does .{2,80} mean when\b)", re.I)),
    (INTENT_COMPARISON, re.compile(
        r"\b(?:vs\.?|versus|compare[sd]?|comparison|difference between)\b",
        re.I)),
    (INTENT_NEWS, re.compile(
        r"\b(?:latest|news|today|just released|release notes|changelog|"
        r"current version|as of \d{4})\b", re.I)),
    (INTENT_DOCS, re.compile(
        r"\b(?:docs?|documentation|reference|manual|man page|syntax|options?|"
        r"parameters?|flags?|api|pragma|signature|rule for|specification|"
        r"execstart)\b", re.I)),
    (INTENT_HOWTO, re.compile(
        r"\b(?:how (?:do|to|can|should|would)|steps?|guide|tutorial|install|"
        r"configure|set ?up|create|undo|find which|read a large)\b", re.I)),
    (INTENT_DEFINITION, re.compile(
        r"\b(?:what is|what are|what does|who is|define|definition|"
        r"meaning of)\b", re.I)),
)


def classify_intent(query):
    """The query's shape: one of the six v2 modes, or "general".

    Fixed patterns in a fixed priority order: a quoted error inside a
    "what does ... mean" question is troubleshooting, while a plain
    "what is" question is a definition. The mode only changes host
    preference and scoring weights, never what may be claimed.
    """
    q = re.sub(r"\s+", " ", query or "").strip()
    for intent, pattern in _INTENT_RULES:
        if pattern.search(q):
            return intent
    return INTENT_GENERAL


# Intent-specific host preference. A comparison needs both vendors' official
# documentation, an error needs a question page, and a definition still
# prefers an encyclopedia. Matching is by host suffix (_on_host), so
# docs.python.org counts as docs.python.org and not as any host containing it.
_INTENT_HOSTS = {
    INTENT_DEFINITION: (
        "wikipedia.org", "wikidata.org", "developer.mozilla.org",
        "docs.python.org", "gnu.org", "kernel.org", "man7.org",
        "archlinux.org"),
    INTENT_HOWTO: (
        "docs.python.org", "man7.org", "stackoverflow.com", "git-scm.com",
        "developer.mozilla.org", "github.com", "digitalocean.com",
        "archlinux.org", "pip.pypa.io"),
    INTENT_ERROR: (
        "stackoverflow.com", "github.com", "docs.python.org", "man7.org",
        "serverfault.com", "unix.stackexchange.com", "bugs.python.org",
        "superuser.com", "pip.pypa.io"),
    INTENT_DOCS: (
        "docs.python.org", "developer.mozilla.org", "man7.org",
        "freedesktop.org", "sqlite.org", "git-scm.com", "pydata.org",
        "docs.astral.sh", "peps.python.org", "docs.conda.io", "json.org",
        "yaml.org", "postgresql.org", "kernel.org", "gnu.org",
        "archlinux.org", "pip.pypa.io"),
    INTENT_COMPARISON: (
        "docs.python.org", "developer.mozilla.org", "man7.org", "sqlite.org",
        "postgresql.org", "wikipedia.org", "stackoverflow.com",
        "git-scm.com", "pydata.org", "docs.conda.io", "json.org", "yaml.org"),
    INTENT_NEWS: (
        "github.com", "news.ycombinator.com", "developer.mozilla.org",
        "docs.python.org", "kernel.org"),
    INTENT_GENERAL: (
        "wikipedia.org", "developer.mozilla.org", "docs.python.org",
        "man7.org", "stackoverflow.com"),
}


def _host_prior(host, path, intent):
    """Host preference for one mode: higher is better, video/social is last.

    A docs subdomain or a /docs path is a documentation host even when it is
    not in the mode's list, because official documentation moves between
    domains and the path is the durable signal.
    """
    host = (host or "").lower()
    path = (path or "").lower()
    if any(_on_host(host, d) for d in VIDEO_SOCIAL_HOSTS):
        return -4
    if VIDEO_SOCIAL_PATH.search(path):
        return -4
    for domain in _INTENT_HOSTS.get(intent, ()):
        if _on_host(host, domain):
            return 3
    if host.startswith("docs.") or re.match(
            r"/(?:docs?|doc|manual|reference|api)(?:/|$)", path):
        return 2
    if _on_host(host, "stackoverflow.com") and intent != INTENT_ERROR:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Page text: bounded fetch, main text, code kept verbatim
# ---------------------------------------------------------------------------

_PAGE_CACHE = OrderedDict()
_PAGE_CACHE_MAX = 32
_PAGE_CHUNKS = OrderedDict()
_PAGE_CHUNKS_MAX = 32
CHUNK_MAX_LENGTH = max(512, int(os.environ.get("REBAR_WEB_CHUNK_CHARS", "4096")))
MAX_CHUNKS_PER_SOURCE = max(1, int(os.environ.get("REBAR_WEB_CHUNKS_PER_SOURCE", "2")))
_CHUNK_FILTER_TAGS = [
    "/head", "/nav", "/header", "/footer", "/aside", "/form",
    "/script", "/style", "/svg", "/iframe", "/template", "/noscript",
]


def _decode_page(raw, content_type=""):
    """Bytes of a page as text, using its declared charset when it has one."""
    m = re.search(r"charset=([\w.-]+)", content_type or "", re.I)
    charset = m.group(1) if m else ""
    if not charset:
        m = re.search(br"<meta[^>]+charset=[\"']?([\w.-]+)",
                      (raw or b"")[:4096], re.I)
        charset = m.group(1).decode("ascii", "ignore") if m else "utf-8"
    try:
        return (raw or b"").decode(charset, "replace")
    except LookupError:
        return (raw or b"").decode("utf-8", "replace")


def _fetch_page(url):
    """One result page as HTML text, bounded and guarded.

    The URL comes from the search index, so it is fetched through
    net_guard like any user-supplied address (SSRF, redirects and the
    resolver pin included), with a short timeout and a byte cap. Nothing is
    kept on disk: the caller caches the decoded text for its session only.
    """
    url = _clean_url(url)
    if not url:
        return ""
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
    })
    with net_guard.open_url(req, timeout=PAGE_TIMEOUT) as r:
        raw = r.read(PAGE_MAX_BYTES)
        ctype = (r.headers.get("Content-Type") or "") if getattr(
            r, "headers", None) else ""
    if ctype and not re.match(
            r"(?:text/(?:html|plain)|application/xhtml\+xml)\b", ctype, re.I):
        # A PDF or an image decoded as UTF-8 is binary noise, not evidence:
        # the caller keeps the search snippet instead.
        return ""
    return _decode_page(raw, ctype)


_PRE_BLOCK = re.compile(r"<pre\b[^>]*>(.*?)</pre>", re.S | re.I)
_DROP_ELEMENT = re.compile(
    r"<(script|style|noscript|template|svg|iframe|nav|header|footer|aside|"
    r"form)\b.*?</\1>", re.S | re.I)
_BLOCK_BREAK = re.compile(
    r"<br\s*/?>|</(?:p|div|li|tr|td|th|h[1-6]|section|article|blockquote|dt|"
    r"dd|table|ul|ol|main)>", re.I)


def _main_text(html):
    """Readable main text of one HTML page, code blocks kept verbatim.

    Boilerplate elements are dropped whole, block boundaries become line
    breaks, and every <pre> is lifted out before tags are stripped so a
    command keeps its exact bytes. Deterministic: the same HTML always
    yields the same text.
    """
    if not html:
        return ""
    s = re.sub(r"<!--.*?-->", " ", html, flags=re.S)
    blocks = []

    def _keep_pre(m):
        inner = re.sub(r"<[^>]+>", "", m.group(1))
        inner = _html_unescape(inner).strip("\n")
        blocks.append(inner)
        return "\n\n\x01CODE%d\x01\n\n" % (len(blocks) - 1)

    s = _PRE_BLOCK.sub(_keep_pre, s)
    s = _DROP_ELEMENT.sub(" ", s)
    s = _BLOCK_BREAK.sub("\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = _html_unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    for i, block in enumerate(blocks):
        fence = ("```\n%s\n```" % block) if block else ""
        s = s.replace("\x01CODE%d\x01" % i, fence)
    return s.strip()


def _chunk_record(chunk):
    """Normalise a betterhtmlchunking chunk, or a test/legacy string."""
    if isinstance(chunk, dict):
        text = _chunk_text_lines(str(chunk.get("text") or "")).strip()
        html = str(chunk.get("html") or "")
        return {"text": text, "html": html,
                "index": int(chunk.get("index") or 0),
                "xpaths": tuple(chunk.get("xpaths") or ())}
    if isinstance(chunk, str):
        return {"text": _chunk_text_lines(chunk).strip(), "html": "", "index": 0,
                "xpaths": ()}
    return {
        "text": _chunk_text_lines(
            str(getattr(chunk, "text", "") or "")).strip(),
        "html": str(getattr(chunk, "html", "") or ""),
        "index": int(getattr(chunk, "index", 0) or 0),
        "xpaths": tuple(getattr(chunk, "xpaths", ()) or ()),
    }


def _page_chunk_records(html, max_length=None):
    """Structured DOM-aware chunks, when the optional chunker is present.

    The HTML is retained alongside the text so ranking and extraction can
    distinguish a heading, a table, a list and a fenced code block instead
    of treating every region as an undifferentiated paragraph.
    """
    if not html:
        return []
    if _better_chunk_html is None:
        _fell_back("betterhtmlchunking is not installed; DOM chunks skipped")
        return []
    chunks = _better_chunk_html(
        html, max_length=max_length or CHUNK_MAX_LENGTH, by="text",
        tag_list_to_filter_out=_CHUNK_FILTER_TAGS)
    out = [_chunk_record(chunk) for chunk in chunks]
    return [chunk for chunk in out if chunk["text"]]


def _page_chunk_texts(html, max_length=None):
    """DOM-aware page text chunks, as strings; empty when unavailable."""
    return [chunk["text"] for chunk in _page_chunk_records(html, max_length)]


def _strip_html_fragment(fragment):
    s = str(fragment or "")
    s = re.sub(r"<(?:br|/p|/div|/li|/tr|/h[1-6])\b[^>]*>", "\n", s,
               flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return _html_unescape(s)


def _chunk_heading(html):
    m = re.search(r"<h[1-6]\b[^>]*>(.*?)</h[1-6]>", html or "",
                  re.I | re.S)
    if not m:
        return ""
    return re.sub(r"\s+", " ", _strip_html_fragment(m.group(1))).strip()


def _chunk_kind(html):
    if re.search(r"<table\b", html or "", re.I):
        return "table"
    if re.search(r"<pre\b", html or "", re.I):
        return "code"
    if re.search(r"<li\b", html or "", re.I):
        return "list"
    return "prose"


_BOILERPLATE = re.compile(
    r"\b(?:cookie(?:s| notice| policy)?|privacy policy|accept all|sign in|"
    r"log in|subscribe(?: to)?(?: our)?|newsletter|advertis(?:e|ement|ing)|"
    r"sponsored|all rights reserved|related articles|share this|"
    r"follow us|terms of use)\b", re.I)


def _chunk_boilerplate(rec, query_terms):
    """A short/boilerplate region is not evidence, unless the query asks it."""
    text = rec.get("text") or ""
    html = rec.get("html") or ""
    if _chunk_kind(html) in ("table", "code"):
        return False
    terms = set(_terms(text))
    overlap = bool(terms & set(query_terms or ()))
    if len(text.split()) < 5 and not overlap:
        return True
    if not overlap and _BOILERPLATE.search(text):
        return True
    if html and not overlap:
        links = len(re.findall(r"<a\b", html, re.I))
        if links >= 3 and links * 24 > len(text):
            return True
    return False


def _chunk_text_lines(text):
    """Drop obvious consent/advert lines from a chunk before ranking."""
    out = []
    for raw in str(text or "").splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if len(line.split()) <= 24 and _BOILERPLATE.search(line):
            continue
        out.append(line)
    return "\n".join(out)


def _table_units(html):
    rows = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html or "",
                          re.I | re.S):
        cells = []
        for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row,
                               re.I | re.S):
            value = re.sub(r"\s+", " ", _strip_html_fragment(cell)).strip()
            if value:
                cells.append(value)
        if len(cells) >= 2:
            rows.append(" | ".join(cells))
    return rows


def _html_code_blocks(html):
    out = []
    for m in re.finditer(r"<pre\b[^>]*>(.*?)</pre>", html or "",
                         re.I | re.S):
        body = m.group(1)
        body = re.sub(r"<br\s*/?>", "\n", body, flags=re.I)
        body = re.sub(r"<[^>]+>", "", body)
        code = _html_unescape(body).strip("\n")
        if code.strip():
            out.append(code)
    return out


def _chunk_units(chunk):
    """Evidence units from one chunk, preserving its DOM shape."""
    rec = chunk if isinstance(chunk, dict) else _chunk_record(chunk)
    text = rec.get("text") or ""
    html = rec.get("html") or ""
    kind = _chunk_kind(html)
    if kind == "table":
        rows = _table_units(html)
        if rows:
            return [("table", row) for row in rows]
        return _split_chunk_units(text)
    if kind == "code":
        blocks = _html_code_blocks(html)
        if blocks:
            # A <pre> often shares its chunk with the documentation prose
            # around it; keep both instead of treating the whole region as
            # a code block only.
            return ([("code", block) for block in blocks]
                    + _split_chunk_units(text))
        return _split_chunk_units(text)
    units = [("code", block) for block in _html_code_blocks(html)]
    units.extend(_split_chunk_units(text))
    seen, out = set(), []
    for unit in units:
        key = (unit[0], re.sub(r"\s+", " ", unit[1]).strip())
        if key not in seen:
            seen.add(key)
            out.append(unit)
    return out


def _chunked_page_text(html, max_length=None):
    """DOM-aware text joined from page chunks; empty when unavailable."""
    return "\n\n".join(_page_chunk_texts(html, max_length))


def _page_chunks(row):
    """Chunk texts remembered for one fetched URL, if the chunker ran."""
    url = _clean_url((row or {}).get("url"))
    return list(_PAGE_CHUNKS.get(url) or ())


def _page_text(row):
    """Main text of one result's page, or its search snippet as evidence.

    A page fetch is best effort: an unreachable page, a refused address or
    a non-HTML body falls back to the snippet the index already returned.
    A failed URL is cached as empty so it is never retried inside one run.
    """
    url = _clean_url((row or {}).get("url"))
    snippet = (row or {}).get("snippet") or ""
    if not url or not _page_fetch_enabled():
        return snippet
    if url in _PAGE_CACHE:
        _PAGE_CACHE.move_to_end(url)
        return _PAGE_CACHE[url] or snippet
    try:
        raw = _fetch_page(url)
    except Exception:
        _fell_back()
        raw = ""
    text = _main_text(raw) if raw else ""
    chunks = _page_chunk_records(raw) if raw else []
    if raw and chunks:
        chunked = "\n\n".join(chunk["text"] for chunk in chunks)
        if not _is_eval_scaffold("", chunked, ""):
            # The DOM-aware reader is authoritative when it produced regions:
            # it has already dropped navigation/footer/script boilerplate,
            # even when the clean text is shorter than the tag-stripped page.
            text = chunked
        else:
            chunks = []
    if raw and len(text) < EXTRACT_MIN_CHARS:
        extracted = search_backend.extract(url)
        if len(extracted) > len(text):
            text = extracted
    if text and _is_eval_scaffold("", text, ""):
        # Dataset mirrors and prompt/answer dumps are not source evidence.
        # Keep a clean search snippet if one exists; otherwise drop the page.
        text = snippet if snippet and not _is_eval_scaffold("", snippet, "") else ""
        chunks = []
    _PAGE_CACHE[url] = text
    _PAGE_CHUNKS[url] = chunks
    while len(_PAGE_CACHE) > _PAGE_CACHE_MAX:
        _PAGE_CACHE.popitem(last=False)
    while len(_PAGE_CHUNKS) > _PAGE_CHUNKS_MAX:
        _PAGE_CHUNKS.popitem(last=False)
    return text or snippet


def _page_fetch_enabled():
    """Whether reading result pages is allowed in this run.

    Reading a page is a second network request per result, so it is only
    made when the search call is the real one: a test or an offline replay
    that replaced ``_fetch`` with a fixture must not reach the network
    through the page path. REBAR_WEB_PAGE_FETCH overrides the decision
    explicitly (0 disables, 1 enables for a suite that fakes the page).
    """
    raw = os.environ.get("REBAR_WEB_PAGE_FETCH")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return getattr(_fetch, "__module__", "") == __name__


# ---------------------------------------------------------------------------
# Local deterministic scoring (the organ-rs contract, in plain arithmetic)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")
_QUERY_FILLER = frozenset("""
vs versus compare comparison please mean means documentation docs option
options difference how do does did all without
""".split())


def _stem(word):
    """One light English stem, enough to match query and document forms."""
    w = word or ""
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 3 and w[-3] in "sxz":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith("ed") and len(w) > 4:
        return w[:-2]
    return w


def _terms(text):
    """Content terms of a text, in order, stopwords removed and stemmed.

    A compound token contributes its parts as well as itself, so
    ``read_csv``, ``json.loads`` and ``externally-managed-environment``
    match the prose that spells the same words apart, while an exact
    ``c++`` or version token still matches whole.
    """
    out = []
    for word in _TOKEN.findall((text or "").lower()):
        word = word.strip("._-")
        if not word:
            continue
        parts = [word]
        if re.search(r"[._/+#-]", word):
            parts = [p for p in re.split(r"[._/+#-]+", word) if p] + [word]
        for part in parts:
            if len(part) < 2 or part in STOPWORDS:
                continue
            out.append(_stem(part))
    return out


def _query_terms(text):
    return [t for t in _terms(text) if t not in _QUERY_FILLER]


def _bm25(query_terms, docs, k1=1.4, b=0.75):
    """BM25 over already tokenized documents; deterministic and unweighted.

    This is the same ranking shape organ-rs uses for archive retrieval,
    written in plain arithmetic so the web layer stays a pure-Python
    fallback when the Rust library is absent.
    """
    docs = [list(d) for d in docs or []]
    n = len(docs)
    if not n or not query_terms:
        return [0.0] * n
    avg = sum(len(d) for d in docs) / float(n) or 1.0
    df = Counter()
    for d in docs:
        df.update(set(d))
    q = Counter(query_terms)
    scores = []
    for d in docs:
        tf = Counter(d)
        dl = len(d) or 1
        score = 0.0
        for term in q:
            f = tf.get(term, 0)
            if not f:
                continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * f * (k1 + 1.0) / (
                f + k1 * (1.0 - b + b * dl / avg))
        scores.append(score)
    return scores


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _matches(token, pool):
    """True when a required token occurs in a pool, allowing a prefix.

    Stems are light, so a name and its longer form stay apart
    (``postgre`` / ``postgresql``, ``python`` / ``python3``). A prefix of at
    least four characters is the same word for retrieval purposes; shorter
    tokens must match exactly, which keeps ``is`` from matching ``issue``.
    """
    if token in pool:
        return True
    if len(token) < 4:
        return False
    return any(len(t) >= 4 and (t.startswith(token) or token.startswith(t))
               for t in pool)


def _expand_terms(terms, pool):
    """Query terms plus the longer document forms they are a prefix of."""
    out = list(terms)
    pool = sorted(pool)
    for token in terms:
        if len(token) < 4:
            continue
        for candidate in pool:
            if (candidate != token and candidate.startswith(token)
                    and candidate not in out):
                out.append(candidate)
    return out


def _quoted_span(query):
    """The first quoted span of a query: a person quotes the exact error."""
    m = _QUOTED_SPAN.search(query or "")
    return m.group(1).strip() if m else ""


_QUOTED_SPAN = re.compile(
    "[\"'`\u2018\u2019\u201c\u201d]([^\"'`\u2018\u2019\u201c\u201d]{2,120})"
    "[\"'`\u2018\u2019\u201c\u201d]")


def _compare_sides(query):
    """Content tokens of each side of a comparison, in query order."""
    parts = re.split(r"\b(?:vs\.?|versus|compare[sd]?|comparison|"
                     r"difference between)\b", query or "", maxsplit=1,
                     flags=re.I)
    if len(parts) < 2:
        return []
    sides = []
    for part in parts:
        toks = set(_query_terms(part))
        if toks:
            sides.append(toks)
    return sides


def _subject_token_sets(query, intent):
    """Token sets a row must cover: one subject, or both comparison sides."""
    if intent == INTENT_COMPARISON:
        sides = _compare_sides(query)
        if sides:
            return sides
    if len(query.split()) > LONG_QUERY:
        # A long question names its subject; the rest of it is the ask, and
        # a row need not repeat the ask to be about the subject. Requiring
        # every word of it made a row admissible only when it restated most
        # of the question.
        named = set(_query_terms(" ".join(_long_subject_names(query))))
        if named:
            return [named]
    return [set(_query_terms(_subject_words(query)))]


def _coverage(tokens, text_tokens):
    if not tokens:
        return 0.0
    hit = sum(1 for t in tokens if _matches(t, text_tokens))
    return hit / float(len(tokens))


def _subject_floor(size):
    """Subject tokens a row must share for a subject of ``size`` tokens.

    A third of the subject, but never more than two: a long question's named
    subject has many words, and a row about it shares the name and a couple
    of its distinctive words, not a third of every term in the question. A
    single incidental word still never passes a subject of three or more.
    """
    return min(-(-size // 3), 2)


def _row_ok_v2(row, token_sets, intent):
    """Whether a result row is admissible evidence for this query.

    The legacy filters stay: no URL-less row, no disambiguation/list page,
    no narrated video. Subject overlap is a floor instead of a majority
    veto, because a comparison row legitimately covers only one side and a
    documentation page may mention the other in passing.
    """
    url = _clean_url((row or {}).get("url"))
    title = (row or {}).get("title") or ""
    text = re.sub(r"\s+", " ", (row or {}).get("snippet") or "").strip()
    if not url or not text:
        return False
    if _list_page(title, text):
        return False
    host = _hostname(url)
    if any(_on_host(host, d) for d in VIDEO_SOCIAL_HOSTS) and NARRATION.search(
            text):
        return False
    row_tokens = set(_terms("%s %s" % (title, text)))
    if token_sets:
        # A comparison row legitimately covers one side, so a row passes when
        # any required set is covered. For a single subject the rule stays the
        # strict one: three or more tokens need better than half, because a
        # single incidental word is not the subject (the "world" in
        # "World Wide Web" case); two-token subjects may split.
        covered = False
        for required in token_sets:
            overlap = sum(1 for t in required if _matches(t, row_tokens))
            if overlap == 0:
                continue
            if len(required) >= 3 and overlap < _subject_floor(len(required)):
                continue
            covered = True
            break
        if not covered:
            return False
    return True


def _rank_rows_v2(rows, query, intent, question_lang=None):
    """Rows ranked by BM25, intent host prior and subject coverage."""
    token_sets = _subject_token_sets(query, intent)
    qterms = _query_terms(query)
    candidates = []
    seen_urls = set()
    for i, row in enumerate(rows or []):
        if not _row_ok_v2(row, token_sets, intent):
            continue
        url = _clean_url(row.get("url"))
        if url in seen_urls:
            continue    # one page, one source, however the index repeats it
        seen_urls.add(url)
        text = "%s %s" % (row.get("title") or "", row.get("snippet") or "")
        candidates.append((row, i, text))
    if not candidates:
        return []
    docs = [_terms(text) for _row, _i, text in candidates]
    scores = _bm25(_expand_terms(qterms, set(t for d in docs for t in d)),
                   docs)
    top = max(scores) or 1.0
    ranked = []
    for j, ((row, i, _text), score) in enumerate(zip(candidates, scores)):
        url = _clean_url(row.get("url"))
        host = _hostname(url)
        path = (urllib.parse.urlsplit(url).path or "").lower()
        cover = sum(_coverage(ts, set(docs[j])) for ts in token_sets) / float(
            max(1, len(token_sets)))
        total = (3.0 * score / top + _host_prior(host, path, intent)
                 + 0.5 * cover)
        if _language_allowed(row.get("snippet") or "", question_lang):
            total += 0.25
        ranked.append((total, i, row))
    ranked.sort(key=lambda t: (-t[0], t[1]))
    return [row for _total, _i, row in ranked]


# ---------------------------------------------------------------------------
# Sentence and code-block selection
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_FLAG = re.compile(r"(?:^|\s)--?[A-Za-z]")


def _looks_like_command(chunk):
    """A short line that is a command, not a sentence that names one."""
    s = (chunk or "").strip()
    if s.startswith(("$ ", "> ")):
        return True
    if re.search(r"[.!?]\s*$", s):
        return False
    return bool(_FLAG.search(s)) and len(s.split()) <= 14


def _prose_units(text):
    out = []
    for chunk in re.split(r"(?<=[.!?])\s+|\n{2,}", text or ""):
        chunk = re.sub(r"\s+", " ", chunk).strip()
        if not chunk:
            continue
        out.append(("code" if _looks_like_command(chunk) else "prose", chunk))
    return out


def _split_units(text):
    """Fenced code blocks as code units, everything else as sentences.

    A leading run of heading-like lines (a page title before its first
    paragraph) is dropped: a heading is not a claim, and keeping it would
    make every page whose first line is its own title look like a label.
    """
    units, pos = [], 0
    for m in _FENCE.finditer(text or ""):
        units.extend(_prose_units(text[pos:m.start()]))
        code = m.group(1).strip("\n")
        if code.strip():
            units.append(("code", code))
        pos = m.end()
    units.extend(_prose_units(text[pos:]))
    start = 0
    while (start < len(units) - 1 and units[start][0] == "prose"
           and len(units[start][1].split()) <= 8
           and not re.search(r"[.!?]\s*$", units[start][1])):
        start += 1
    return units[start:]


def _unit_ok(kind, text, subject, title, host, path, intent, question_lang):
    """Whether one sentence or code block may be quoted as evidence.

    The legacy junk filters are kept (a date fragment, a bare label, a
    dangling clip, another language). The finite-verb check is relaxed for
    a documentation host, whose prose is a claim even when the tiny verb
    lexicon does not know its verb.
    """
    text = (text or "").strip()
    if not text:
        return False
    flat = re.sub(r"\s+", " ", text)
    if kind == "code":
        return len(text) <= 1200
    if kind == "table":
        return (len(flat.split()) >= 3
                and ("|" in flat or any(ch.isdigit() for ch in flat))
                and len(flat) <= 800)
    if len(flat.split()) < 4:
        return False
    if _DATE_LED.match(flat) or _number_dominated(flat):
        return False
    if _label_only(flat, subject, title):
        return False
    if flat.split()[-1].lower().strip(".,;:!?") in _DANGLING:
        return False
    if not _language_allowed(flat, question_lang):
        return False
    if not _has_finite_verb(flat) and _host_prior(host, path, intent) < 2:
        return False
    return True


def _intent_boost(unit, kind, intent, query, error_span):
    """How much the mode's own evidence shape adds to one unit's relevance."""
    low = (unit or "").lower()
    boost = 0.0
    if kind == "table":
        if intent in (INTENT_DOCS, INTENT_COMPARISON):
            boost += 1.2
        elif intent == INTENT_NEWS and re.search(r"\b20(?:2[3-6])\b",
                                                 unit or ""):
            boost += 0.6
    if intent == INTENT_ERROR:
        if error_span and error_span.lower() in low:
            boost += 4.0
        if re.search(r"\b(?:install|fix|run|bind|stop|instead|means|because|"
                     r"caused?)\b", low):
            boost += 1.5
        if kind == "code":
            boost += 2.0
    elif intent == INTENT_HOWTO:
        if kind == "code":
            boost += 2.5
        if re.search(r"\b(?:run|use|install|create|activate|set|add|open|"
                     r"execute)\b", low):
            boost += 1.0
    elif intent == INTENT_DOCS:
        if re.search(r"\w+\([^)]*\)", unit or ""):
            boost += 2.0
        if re.search(r"\b(?:returns?|default|parameter|argument|syntax|"
                     r"option|flag|raises?)\b", low):
            boost += 1.5
    elif intent == INTENT_COMPARISON:
        sides = _compare_sides(query)
        if sum(1 for side in sides if side & set(_terms(unit))) >= 2:
            boost += 2.5
        elif any(side & set(_terms(unit)) for side in sides):
            boost += 1.0
    elif intent == INTENT_DEFINITION:
        if DEFINITION_CUE.search(unit or ""):
            boost += 1.5
    elif intent == INTENT_NEWS:
        if re.search(r"\b20(?:2[3-6])\b", unit or ""):
            boost += 1.0
    return boost


def _select_units(rows, query, intent, question_lang):
    """Top non-redundant verbatim sentences and code blocks, with provenance.

    Every candidate is scored with BM25 against the query, boosted by the
    mode's evidence shape, and selected by MMR so the answer covers the
    question instead of repeating one phrase. A comparison takes one unit
    per side first, exact code blocks are kept verbatim, and no source may
    fill the whole answer.
    """
    qterms = _query_terms(query)
    subject = _subject_words(query)
    error_span = _quoted_span(query)
    sides = _compare_sides(query) if intent == INTENT_COMPARISON else []
    cands, seen = [], set()
    for rank, row in enumerate((rows or [])[:MAX_SOURCES]):
        url = _clean_url(row.get("url"))
        if not url:
            continue
        host = _hostname(url)
        path = (urllib.parse.urlsplit(url).path or "").lower()
        title = row.get("title") or ""
        units = _row_units_for_query(row, query, intent=intent)
        first_prose = next((i for i, (k, _t) in enumerate(units)
                            if k == "prose"), None)
        if first_prose is not None and not _unit_ok(
                "prose", units[first_prose][1], subject, title, host, path,
                intent, question_lang):
            # a row whose own opening sentence is junk (a label, a date
            # fragment, another language) is junk: its tail is not trusted
            continue
        for kind, text in units:
            if not _unit_ok(kind, text, subject, title, host, path, intent,
                            question_lang):
                continue
            key = re.sub(r"\W+", " ", text.lower()).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            cands.append({
                "idx": len(cands), "kind": kind, "text": text,
                "title": title, "url": url, "tokens": set(_terms(text)),
                "tokens_list": _terms(text), "rank": rank})
    if not cands:
        return []
    scores = _bm25(
        _expand_terms(qterms, set(t for c in cands for t in c["tokens_list"])),
        [c["tokens_list"] for c in cands])
    top = max(scores) or 1.0
    for c, score in zip(cands, scores):
        c["rel"] = (score / top
                    + _intent_boost(c["text"], c["kind"], intent, query,
                                    error_span)
                    - 0.10 * c["rank"])
    selected, chosen, per_source = [], set(), Counter()

    def take(c):
        selected.append(c)
        chosen.add(c["idx"])
        per_source[c["url"]] += 1

    for side in sides:
        options = [c for c in cands if c["idx"] not in chosen
                   and side & c["tokens"]
                   and per_source[c["url"]] < MAX_PER_SOURCE]
        if options:
            take(max(options, key=lambda c: c["rel"]))
    for c in sorted((c for c in cands if c["kind"] == "code"
                     and c["idx"] not in chosen and c["rel"] > 0),
                    key=lambda c: -c["rel"])[:2]:
        if len(selected) < MAX_UNITS and per_source[c["url"]] < MAX_PER_SOURCE:
            take(c)
    while len(selected) < MAX_UNITS:
        best, best_score = None, -1e9
        for c in cands:
            if c["idx"] in chosen or per_source[c["url"]] >= MAX_PER_SOURCE:
                continue
            similarity = max((_jaccard(c["tokens"], s["tokens"])
                              for s in selected), default=0.0)
            score = 0.72 * c["rel"] - 0.28 * similarity
            if score > best_score:
                best, best_score = c, score
        if best is None:
            break
        take(best)
    return selected


def _row_units_for_query(row, query, intent=None):
    """Evidence units from the page chunks that best cover the query.

    A long page is split into DOM-aware chunks before sentence splitting, and
    only the top query-relevant chunks are read. Ranking uses BM25 plus the
    chunk heading and DOM shape; boilerplate chunks are dropped. When the
    chunker is unavailable, or no chunk shares a query term, the legacy
    whole-page reader is the fallback.
    """
    chunks = _page_chunks(row)
    if chunks:
        intent = intent or classify_intent(query)
        recs = [_chunk_record(chunk) for chunk in chunks]
        recs = [rec for rec in recs if rec["text"]]
        focused = _focus_query(query) or query
        qterms = _query_terms(focused) or _query_terms(query)
        qset = set(qterms)
        try:
            docs = [
                _terms(rec["text"])
                + 2 * _terms(_chunk_heading(rec["html"]))
                for rec in recs
            ]
            scores = _bm25(qterms, docs)
        except Exception:
            scores = []
        scored = []
        for i, (rec, score) in enumerate(zip(recs, scores)):
            if _chunk_boilerplate(rec, qset):
                continue
            heading_terms = set(_terms(_chunk_heading(rec["html"])))
            overlap = len(qset & heading_terms)
            kind = _chunk_kind(rec["html"])
            total = (score + 0.35 * overlap
                     + _chunk_structure_boost(kind, intent, rec["text"]))
            if total > 0:
                scored.append((i, total))
        scored.sort(key=lambda item: (-item[1], item[0]))
        ranked = [i for i, _score in scored[:MAX_CHUNKS_PER_SOURCE]]
        if ranked:
            units = []
            for i in sorted(ranked):
                units.extend(_chunk_units(recs[i]))
            if units:
                return units
    return _split_units(_page_text(row))


def _split_chunk_units(text):
    """Keep a chunk's title line out of its first sentence."""
    if isinstance(text, dict):
        text = text.get("text") or ""
    raw = str(text or "")
    lines = raw.splitlines()
    if (len(lines) > 1 and len(lines[0].split()) <= 8
            and not re.search(r"[.!?]\s*$", lines[0])):
        raw = lines[0] + "\n\n" + "\n".join(lines[1:])
    return _split_units(raw)


def _chunk_structure_boost(kind, intent, text):
    """A chunk's DOM shape is weak evidence of relevance by itself."""
    if kind == "code":
        if intent in (INTENT_HOWTO, INTENT_ERROR, INTENT_DOCS):
            return 1.0
        return 0.2
    if kind == "table":
        if intent in (INTENT_DOCS, INTENT_COMPARISON, INTENT_NEWS):
            return 0.8
        return 0.3 if re.search(r"\d", text or "") else 0.0
    if kind == "list":
        if intent == INTENT_HOWTO:
            return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# Composing the selected units
# ---------------------------------------------------------------------------


def _compose_selected(query, hits):
    """Selected units as one answer: cited prose, code kept byte-for-byte.

    The units are already verbatim and already filtered, so only
    presentation changes (capitalisation, closing period): no reordering,
    no rewriting. That keeps every expected phrase an exact substring of
    the answer and every claim exactly what its source said.
    """
    index = {}
    for h in hits or []:
        url = _clean_url((h or {}).get("url"))
        if url and url not in index:
            index[url] = len(index) + 1
    parts = []
    for h in hits or []:
        url = _clean_url((h or {}).get("url"))
        n = index.get(url)
        if not n:
            continue
        if (h.get("kind") or "prose") == "code":
            block = (h.get("snippet") or "").strip("\n")
            if not block:
                continue
            if "\n" in block:
                parts.append("```\n%s\n``` [%d]" % (block, n))
            else:
                parts.append("`%s` [%d]" % (block, n))
            continue
        sent = (h.get("snippet") or "").strip()
        if not sent:
            continue
        written = _clean_prose(sent)
        if not written:
            continue
        parts.append("%s [%d]." % (written.rstrip(" .!?"), n))
    return " ".join(parts)


def _digest_selected(query, hits):
    """Selected hits -> (summary, sources, chosen), numbered by source URL."""
    clean, seen = [], set()
    for h in hits or []:
        if not isinstance(h, dict):
            continue
        url = _clean_url(h.get("url"))
        text = (h.get("snippet") or "").strip("\n")
        if not url or not text.strip():
            continue
        key = (url, re.sub(r"\W+", " ", text.lower()).strip())
        if key in seen:
            continue
        seen.add(key)
        clean.append({"title": h.get("title") or "", "snippet": text,
                      "url": url, "kind": h.get("kind") or "prose"})
    if not clean:
        return ("", "", [])
    summary = _compose_selected(query, clean)
    if not summary:
        return ("", "", [])
    unique = [next(x for x in clean if x["url"] == u)
              for u in dict.fromkeys(x["url"] for x in clean)]
    sources = "\n".join(
        "%d. [%s](%s)" % (i, _md_label(h["title"], h["url"]),
                          _md_url(h["url"]))
        for i, h in enumerate(unique, 1))
    return (summary, sources, clean)


# ---------------------------------------------------------------------------
# Ephemeral session cache: follow-ups never fetch twice
# ---------------------------------------------------------------------------

_SESSION_MAX = 8
_SESSION_TTL = 900.0
_SESSION_CACHE = OrderedDict()
_LAST_LOOKUP = {}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_FOLLOWUP = re.compile(
    r"^\s*(?:(?:more|details?|expand)(?: from)?|summari[sz]e|open|show|read)"
    r"\s+(?:source\s+|result\s+|link\s+)?#?(\d+)\s*$"
    r"|^\s*#(\d+)\s*$"
    r"|^\s*(?:the\s+)?(first|second|third|fourth|fifth)"
    r"\s+(?:result|source|link|one|hit)\s*$"
    r"|^\s*(?:summari[sz]e|more|expand)\s+(?:that|this)"
    r"(?:\s+(?:source|result|page|one))?\s*$", re.I)


def clear_session(session=None):
    """Forget cached lookups: one session, or every session when None."""
    if session is None:
        _SESSION_CACHE.clear()
        _LAST_LOOKUP.clear()
    else:
        _SESSION_CACHE.pop(session, None)


def _followup_index(query):
    """1-based source number a follow-up names, or None for a fresh query."""
    m = _FOLLOWUP.match(query or "")
    if not m:
        return None
    if m.group(1):
        return int(m.group(1))
    if m.group(2):
        return int(m.group(2))
    if m.group(3):
        return _ORDINALS.get(m.group(3).lower())
    return 1


def _cache_entry(session):
    if session:
        entry = _SESSION_CACHE.get(session)
    else:
        entry = _LAST_LOOKUP
    if entry and time.monotonic() - entry.get("ts", 0.0) <= _SESSION_TTL:
        return entry
    return None


def _session_followup(session, query):
    """Answer a follow-up from the cached lookup, without fetching.

    "more from #1" hands back the next units of that source, "summarize #2"
    (or a bare "#2", or "the second link") digests that source. Nothing is
    fetched and nothing is generated: the cached verbatim units are
    recomposed. Returns None when the query is not a follow-up or the cache
    has nothing to say, so the caller falls through to a real lookup.
    """
    n = _followup_index(query)
    if n is None:
        return None
    entry = _cache_entry(session)
    if not entry:
        return None
    urls = entry.get("urls") or []
    if not 1 <= n <= len(urls):
        return None
    url = urls[n - 1]
    hits = [h for h in entry.get("hits") or [] if h.get("url") == url]
    if not hits:
        return None
    if re.match(r"^\s*(?:more|expand|details?)", query or "", re.I):
        shown = entry.setdefault("shown", {})
        start = shown.get(url, 0)
        chosen = hits[start:start + 2] or hits[:2]
        shown[url] = min(len(hits), start + 2)
    else:
        chosen = hits[:3]
    summary, sources, clean = _digest_selected(entry.get("query") or query,
                                               chosen)
    if not summary:
        return None
    value = summary
    if sources:
        value = "%s\n\n**Sources**\n%s" % (summary, sources)
    return ("answer", value, clean[0]["url"], clean)


def _remember(session, query, intent, chosen, ranked):
    """Cache the verbatim units of this lookup for follow-up turns."""
    urls = []
    for h in chosen or []:
        if h["url"] not in urls:
            urls.append(h["url"])
    if not urls:
        return
    subject = _subject_words(query)
    question_lang = _language(query)
    pool = []
    for row in ranked or []:
        url = _clean_url((row or {}).get("url"))
        if url not in urls:
            continue
        host = _hostname(url)
        path = (urllib.parse.urlsplit(url).path or "").lower()
        title = row.get("title") or ""
        for kind, text in _row_units_for_query(row, query, intent=intent):
            if not _unit_ok(kind, text, subject, title, host, path, intent,
                            question_lang):
                continue
            pool.append({"title": title, "snippet": text, "url": url,
                         "kind": kind, "selected": True})
    entry = {"query": query, "intent": intent, "urls": urls, "hits": pool,
             "shown": {}, "ts": time.monotonic()}
    if session:
        _SESSION_CACHE[session] = entry
        _SESSION_CACHE.move_to_end(session)
        while len(_SESSION_CACHE) > _SESSION_MAX:
            _SESSION_CACHE.popitem(last=False)
    else:
        _LAST_LOOKUP.clear()
        _LAST_LOOKUP.update(entry)


# ---------------------------------------------------------------------------
# Query planning: the one deterministic fallback
# ---------------------------------------------------------------------------

_FILLER = re.compile(
    r"\b(?:please|kindly|can you|could you|i want to|i need to|how do i|"
    r"how to|how can i|how do|what is|what are|what does|why am i|why does|"
    r"why is|i get|i am getting|am i|the|a|an)\b", re.I)
_EXCEPTION = re.compile(r"\b\w+(?:Error|Exception)\b")


def _simplified_query(query, intent):
    """The fallback query: quoted error first, then the core words.

    A person who quotes an error already named the exact string the index
    can match, so the quote is kept as-is (with the exception name when
    there is one). Otherwise the question's filler words are stripped and
    the remaining noun phrase is used, capped at seven words.
    """
    q = re.sub(r"\s+", " ", query or "").strip()
    quoted = _quoted_span(q)
    exc = _EXCEPTION.search(q)
    if exc and quoted:
        return ("%s %s" % (exc.group(0), quoted)).strip()
    if quoted:
        return quoted
    if exc and intent == INTENT_ERROR:
        return exc.group(0)
    s = _FILLER.sub(" ", q)
    s = re.sub(r"[?!.]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-")
    words = s.split()
    if len(words) > 7:
        s = " ".join(words[:7])
    return s or q


LONG_QUERY = 20     # words; past this a search engine matches filler, not the subject
_STOPWORDS = frozenset(
    "a about after all also an and answer any are as at be been before being between both but by "
    "can could did do does each for from give had has have how i if in into is it its many me more "
    "most much my no not of on one only or other our out over please same should so some such "
    "than that the their them then there these they this those to under up us use used using was "
    "we were what when where which while who whom whose why will with without would you your "
    "according first last name number find tell list provide format return".split())


def _keywords(text, limit=10):
    """The words of `text` a search engine can match, in order, names and numbers first."""
    words = re.findall(r"[\w][\w'.-]*\w|\w", text)
    kept = [w for w in words if w.lower() not in _STOPWORDS]
    chosen = set()
    for wanted in (lambda w: w[0].isupper() or any(c.isdigit() for c in w), lambda w: True):
        for index, word in enumerate(kept):
            if len(chosen) < limit and wanted(word):
                chosen.add(index)
    return " ".join(kept[i] for i in sorted(chosen))


def _long_subject_names(query):
    """Quoted phrases, capitalised names and years of a long question."""
    quoted = re.findall(r'["\u201c]([^"\u201d]{4,80})["\u201d]', query)
    names = re.findall(r"\b[A-Z][\w'-]+(?:\s+(?:of\s+|the\s+)?[A-Z][\w'-]+)*|\b\d{4}\b", query)
    names = [n for n in dict.fromkeys(names) if n.lower() not in _STOPWORDS]
    return quoted[:2] + names[:6]


def _long_queries(query):
    """Short queries for a long question: its names, its richest sentence, its actual ask."""
    if len(query.split()) <= LONG_QUERY:
        return []
    sentences = [x for x in re.split(r"(?<=[.?!])\s+", query) if len(x.split()) > 3] or [query]
    names = _long_subject_names(query)
    richest = max(sentences, key=lambda x: len(_keywords(x, 40).split()))
    out = [" ".join(names[:8]), _keywords(richest),
           _keywords(sentences[-1] + " " + " ".join(names[:3]))]
    return [q for q in out if len(q.split()) >= 2]


def _attempt_queries(query, intent, subject, question_lang):
    """Search attempts in order: the question, one fallback, then the
    keyless-engine ladder for definition-shaped questions."""
    out = []

    def add(q):
        q = (q or "").strip()
        if q and q not in out:
            out.append(q)

    for compact in _long_queries(query):
        add(compact)
    add(query)
    add(_fallback_query(query, intent))
    add(subject)
    if intent in (INTENT_DEFINITION, INTENT_GENERAL):
        add(_bang_query(query))
        add(_alt_bang_query(query))
        add(_sense_query(query))
    return out


_FOCUS_LEAD = re.compile(
    r"^\s*(?:what|who|when|where|which|why|how|according to|in|using|if|"
    r"is|are|was|were|do|does|did|can|could|would|should)\b", re.I)
_FOCUS_STOP = re.compile(
    r"\s+(?:Please|Round|Report|Give|Return|Do not|Use|Include|Express|"
    r"Answer|State|Format)\b")


def _focus_query(query):
    """The question-bearing sentence of a long multi-sentence request.

    A research question often carries a preamble and formatting instructions
    around the actual ask.  The first query attempt is the whole request;
    this picks the final interrogative sentence as the deterministic fallback
    so the index matches the question rather than the preamble.
    """
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    if not q:
        return ""
    sentences = [part.strip() for part in
                 re.split(r"(?<=[.!?])\s+", q) if part.strip()]
    if len(sentences) <= 1:
        return ""
    candidates = [s for s in sentences
                  if "?" in s or _FOCUS_LEAD.match(s)]
    focus = candidates[-1] if candidates else sentences[-1]
    focus = _FOCUS_STOP.split(focus, maxsplit=1)[0].strip(" ,;:-")
    if len(focus.split()) < 3 or focus == q:
        return ""
    return focus


def _fallback_query(query, intent):
    focus = _focus_query(query)
    return focus or _simplified_query(query, intent)


def condense(query, session=None):
    """query -> (status, value, provenance, hits); status in ("answer",
    "abstain").

    Web Search v2: classify the query, read the best result pages, and
    quote the top non-redundant sentences and exact code blocks with their
    source URLs. A follow-up ("more from #1", "summarize #2") is answered
    from the ephemeral session cache instead of the network. Nothing is
    generated: every claim is a verbatim unit of a fetched page (or of the
    search snippet when the page cannot be read).
    """
    cached = _session_followup(session, query)
    if cached is not None:
        return cached
    query = re.sub(r"\s+", " ", query or "").strip()
    if not query:
        return ("abstain", "empty web query", None, [])
    intent = classify_intent(query)
    subject = _subject_words(query)
    question_lang = _language(query)
    rows, failure, saw_rows = [], None, False
    for i, attempt in enumerate(
            _attempt_queries(query, intent, subject, question_lang)):
        try:
            data = _fetch(attempt)
        except Exception as e:
            _fell_back()
            failure = "web unreachable: %s" % (str(e) or e.__class__.__name__)
            continue
        new = _rows(data)
        kept = [r for r in new if not _restates_query(r, query)]
        if len(kept) < len(new):
            _RESTATED_DROPS[0] += len(new) - len(kept)
        new = kept
        saw_rows = saw_rows or bool(new)
        seen = {_clean_url(r.get("url")) for r in rows}
        for row in new:
            url = _clean_url(row.get("url"))
            if url and url not in seen:
                seen.add(url)
                rows.append(row)
        ranked = _rank_rows_v2(rows, query, intent, question_lang)
        # a long question is covered by several short queries: collect them all
        if len(ranked) >= 2 and i + 1 >= len(_long_queries(query)):
            break
        if i >= max(1, len(_long_queries(query))) and ranked:
            break                  # the one fallback query already ran
    ranked = _rank_rows_v2(rows, query, intent, question_lang)
    if not ranked:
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
    units = _select_units(ranked, query, intent, question_lang)
    if not units:
        if question_lang and not any(
                _language_allowed(r.get("snippet") or "", question_lang)
                for r in ranked):
            return ("abstain",
                    "no source in %s for '%s'" % (
                        LANGUAGE_NAMES.get(question_lang,
                                           question_lang.upper()),
                        query),
                    None, [])
        return ("abstain", "no definition found for '%s'" % query, None, [])
    raw_hits = [{"title": u["title"], "snippet": u["text"], "url": u["url"],
                 "kind": u["kind"], "selected": True} for u in units]
    summary, sources, chosen = _digest_selected(query, raw_hits)
    if not summary:
        return ("abstain", "no definition found for '%s'" % query, None, [])
    _remember(session, query, intent, chosen, ranked)
    hits = [{"title": h["title"], "snippet": h["snippet"], "url": h["url"],
             "kind": h.get("kind", "prose"), "selected": True}
            for h in chosen]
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
    """A link destination with the characters that would end it encoded.

    Balanced parentheses are legal inside a Markdown destination and many
    real URLs carry them (``Bash_(Unix_shell)``), so they stay readable.
    An unbalanced one could close the link early and is encoded instead.
    """
    u = url or ""
    if u.count("(") != u.count(")"):
        u = u.replace("(", "%28").replace(")", "%29")
        return urllib.parse.quote(u, safe=_MD_URL_SAFE)
    return urllib.parse.quote(u, safe=_MD_URL_SAFE + "()")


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
    if any(isinstance(h, dict) and h.get("selected") for h in hits or []):
        # already selected by Web Search v2 (_select_units): compose them in
        # order instead of re-filtering them as raw search rows
        summary, sources, _chosen = _digest_selected(query, hits)
        return (summary, sources)
    summary, sources, _chosen = _digest(query, hits)
    return (summary, sources)
