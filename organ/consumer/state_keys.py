"""State keys: append-only updates, supersedes chains and latest-valid reads.

A question about a person's state ("how many bikes do I currently own",
"where do I keep my old sneakers now", "what was my previous personal best")
is not one retrieval window: it is a history of statements about the same
entity and attribute, each said at some time, where a later statement
replaces an earlier one.  Plain retrieval ranks windows by word overlap, so
it happily returns the *old* value first - and the answer stage reads the
first span, so the old value wins.

This module is the state layer over that history:

``StateKey``
    The identity of one statement: the owner plus the content stems of the
    entity/attribute the question names (``key_stems``).  A mention joins
    the key when it covers half of those stems, so "personal best time" and
    "my 5K personal best" chain while "favorite color" and "favorite food"
    do not.

``StateMention``
    One statement read from one archive section: the statement text, where
    it came from, the *mention time* (the session date it was said), the
    *event time* (a date the sentence itself states, when it has one), a
    confidence, and the links ``supersedes`` / ``superseded_by`` / 
    ``conflicts``.  Event time and mention time differ exactly when a later
    session talks about an earlier event, and the chain orders by event time
    while the tie-break uses mention time.

``StateIndex``
    An append-only list of mentions.  ``reindex`` links each mention to the
    older one it replaces and assigns validity intervals
    ``[valid_from, valid_to)``; nothing is ever deleted, a correction is a
    new mention plus a link.  ``resolve`` selects the latest value valid at
    the question's date for a current-state question, the value before it
    for a "previous" question, and the first value for an "initially"
    question.  Mentions with the same event time are conflicts, not
    supersessions, and are recorded as such.  Ties break on the speaker
    (a user's statement over the assistant's restatement), proximity of the
    asked value to the key, the answer shape, then confidence.

The archive integration (``rank_package``) runs one extra search for the
question's state key, builds the chain from its hits, and moves the
selected section to the front of the context package (the answer stage
reads the first span).  It never invents text: the injected evidence is an
archive hit with its real doc_id/section/offsets, and it is a no-op when the
question has no state shape or the chain has one mention.
"""
from core_py.loud import fell_back as _fell_back
import re

try:  # package import (normal)
    from .consumer_text import STOPQ, token_stem
except ImportError:  # flat import (script/test path inserts the package dir)
    from consumer_text import STOPQ, token_stem


# --------------------------------------------------------------- question

# The cue classes are ordered by strength: an explicit "previous" wins over
# "currently" ("what did I currently have before..." asks for the old value).
_AS_OF = re.compile(r"\bas of\s+([A-Za-z0-9][A-Za-z0-9/, .-]{3,30})", re.I)
_PREVIOUS = re.compile(
    r"\b(?:previous(?:ly)?|before|used to|earlier|prior)\b", re.I)
_CURRENT = re.compile(
    r"\b(?:current(?:ly)?|now|nowadays|these days|most recent|latest|"
    r"newest|still|at the moment|so far|recent(?:ly)?|after)\b", re.I)
_EARLIEST = re.compile(
    r"\b(?:initially|originally|at first|in the beginning|earliest)\b", re.I)

# Words that carry the *question frame*, not the state key.  They are
# removed before matching so "currently" cannot make every sentence look
# like a mention of the same attribute.
_CUE_WORDS = (
    "current currently now nowadays previous previously before after used "
    "earlier prior originally initially first latest most recent recently "
    "newest still moment far initial"
).split()
_CUE_STEMS = frozenset(token_stem(w) for w in _CUE_WORDS)
_KEY_STOP = frozenset(STOPQ) | _CUE_STEMS | {
    token_stem(w) for w in
    ("have has had own owns owned keep kept live lives move moved go went "
     "get got make made take took").split()}


def _tokens(text):
    return re.findall(r"[a-z]+[0-9][a-z0-9]*|[a-z]{2,}", str(text or "").lower())


def stems(text):
    """Content stems of a phrase (no stopwords dropped)."""
    return {token_stem(w) for w in _tokens(text)}


def key_stems(question):
    """The attribute stems a state question names, in question order.

    Question-frame and state-cue words are removed; the rest is the key.
    A two-letter token is kept only with a digit ("5k"), because the
    stemmer turns bare short words into one-letter noise.
    """
    out = []
    for w in _tokens(question):
        st = token_stem(w)
        if w in STOPQ or st in _CUE_STEMS or st in _KEY_STOP:
            continue
        if len(st) < 2 and not any(ch.isdigit() for ch in w):
            continue
        if st not in out:
            out.append(st)
    return out


# A question whose answer is a computation over many events (a count of them,
# a span between two of them, a total) is not a state read: its evidence is a
# set of statements, not the latest one.  "How many bikes do I currently own"
# is state (the cue says so); "how many concerts did I attend" is not.
_MULTI_EVENT = re.compile(
    r"\bhow many (?:times|days|weeks|months|years|hours|minutes)\b|"
    r"\bbetween\b|\bdifference\b|\bcompared (?:to|with)\b|"
    r"\bhow (?:much|many) (?:more|less|fewer)\b|\btotal\b|\baverage\b|"
    r"\bversus\b|\bvs\.?\b", re.I)


def is_state_question(question):
    """Whether the question asks about the current/previous value of a state.

    An explicit state cue (currently/previous/initially/as of) is enough.
    Without one the question must be about the asker's own attribute ("my")
    and must not be a computation over many events: counts of attended events,
    spans between two events and totals are answered from the set, and
    keeping only the latest statement would lose their operands.
    """
    q = str(question or "")
    if intent(q):
        return True
    if _MULTI_EVENT.search(q):
        return False
    if re.search(r"\bhow (?:many|much|long)\b", q, re.I):
        # a bare count is an event tally; the possessive is what makes it a
        # state count ("how many bikes of MY OWN"), and a real state question
        # usually carries a cue (currently/so far) that already returned above
        return bool(re.search(r"\b(?:my|mine)\b", q, re.I))
    return bool(re.search(r"\b(?:i|my|me|mine)\b", q, re.I))


def intent(question):
    """How the question asks for the state: ``current``/``previous``/
    ``initial``/``as_of``/``None``.

    ``None`` is not "no state": it is a question with no explicit
    time-direction cue, which the caller may still treat as current when the
    chain is unambiguous (``rank_package`` does).  A "previous" cue beats
    "current" because the two often co-occur ("what was my previous... now").
    """
    q = str(question or "")
    if _PREVIOUS.search(q):
        return "previous"
    if _EARLIEST.search(q):
        return "initial"
    if _AS_OF.search(q):
        return "as_of"
    if _CURRENT.search(q):
        return "current"
    return None


def as_of_time(question):
    """The date an "as of <date>" question is anchored to, or None."""
    m = _AS_OF.search(str(question or ""))
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------- mentions

def _iso_day(text):
    """First date-like day in text as YYYY-MM-DD, or None.

    The session dates arrive as ``2023/05/25 (Thu) 20:21`` from the
    dataset and as plain ISO from other callers; both must compare with
    the event dates the sentences state, so the mention time is
    normalized here instead of relying on lexical luck.
    """
    s = str(text or "")
    m = re.search(r"\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", s)
    if m:
        return "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
    return None


def _iso_date(text):
    """First explicit calendar date in text, as YYYY-MM-DD, or None.

    Accepts ISO ``2023-05-25``/``2023/05/25``, ``May 25, 2023`` and
    ``May 2023`` (the month becomes the first of the month: an event time
    only needs to sort before later events, not to be exact).
    """
    s = str(text or "")
    m = re.search(r"\b(19|20)\d{2}[-/](\d{1,2})[-/](\d{1,2})\b", s)
    if m:
        return "%s-%02d-%02d" % (m.group(0)[:4], int(m.group(2)), int(m.group(3)))
    months = ("january february march april may june july august september "
              "october november december").split()
    m = re.search(r"\b(%s)\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b"
                  % "|".join(months), s, re.I)
    if m:
        return "%s-%02d-%02d" % (m.group(3), months.index(m.group(1).lower()) + 1,
                                 int(m.group(2)))
    m = re.search(r"\b(%s)\s+((?:19|20)\d{2})\b" % "|".join(months), s, re.I)
    if m:
        return "%s-%02d-01" % (m.group(2), months.index(m.group(1).lower()) + 1)
    m = re.search(r"\b((?:19|20)\d{2})\b", s)
    if m:
        return "%s-01-01" % m.group(1)
    return None


_VALUE_RX = re.compile(
    r"\d|[$\u20ac\u00a3]|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|fifteen|twenty|thirty|forty|fifty|hundred)\b|"
    r"\b(?:minutes?|hours?|weeks?|months?|years?|pounds?|kilos?|miles?)\b", re.I)


def _value_hint(text):
    """Whether a section states a value (a number, money or a unit).

    A mention without one ("I'm hoping to beat my personal best time") is a
    reference to the attribute, not an update of it; it stays in the chain
    but loses to a value-bearing mention of the same time.
    """
    return bool(_VALUE_RX.search(str(text or "")))


# What shape of answer the question asks for.  The question's own words
# decide it, so a mention carrying that shape outranks one that only names
# the attribute: "my personal best time of 25:50" beats "my personal best
# time" for "what was my personal best time", while both stay in the chain.
_SHAPE_RX = {
    "duration": re.compile(
        r"\d{1,2}:\d{2}|\b\d+(?:\.\d+)?\s*(?:seconds?|minutes?|hours?|days?|"
        r"weeks?|months?|years?)\b|\b(?:one|two|three|four|five|ten|twenty|"
        r"thirty)\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\b", re.I),
    "money": re.compile(r"[$€£]\s?\d|\b\d[\d,]*\s*(?:dollars?|euros?|usd|eur)\b",
                        re.I),
    "date": re.compile(
        r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b|\b(?:january|february|march|"
        r"april|may|june|july|august|september|october|november|december)\s+"
        r"\d{1,2}\b", re.I),
    "count": re.compile(
        r"\b\d+\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|twenty|thirty)\b", re.I),
    "where": re.compile(r"\b(?:in|at|under|on|inside|near|to)\s+(?:the|my|a|an)\b",
                        re.I),
    "who": re.compile(r"\b[A-Z][a-z]+\b"),
}


def answer_shape(question):
    """The kind of value a question asks for: duration/money/date/count/
    where/who/other.

    Ordered by specificity: a question that says "how long" is a duration
    even though it also contains "how"; "where" is checked before the
    generic count because a place phrase may contain a number.
    """
    q = str(question or "")
    low = q.lower()
    if re.search(r"\bhow (?:long|many (?:days?|weeks?|months?|years?|hours?|"
                 r"minutes?)|old)\b|\bwhat time\b|\bwhen did\b.*\bhow long\b|"
                 r"\btime\b|\bhow fast\b|\bpace\b", low):
        return "duration"
    if re.search(r"\bhow much\b|\bprice\b|\bcost\b|\bpay\b|\bspend\b", low):
        return "money"
    if re.search(r"\b(?:what|which) (?:day|date|month|year)\b|\bwhen\b", low):
        return "date"
    if re.search(r"\bwhere\b", low):
        return "where"
    if re.search(r"\bwho\b", low):
        return "who"
    if re.search(r"\bhow many\b|\bhow often\b|\bnumber of\b", low):
        return "count"
    return "other"


def _shape_score(text, shape):
    """1.0 when the mention carries the answer shape the question wants."""
    if shape == "other":
        return 0.5
    rx = _SHAPE_RX.get(shape)
    return 1.0 if rx is not None and rx.search(str(text or "")) else 0.0


def _value_proximity(text, key, shape):
    """1.0 when a value of the asked shape sits next to the key phrase.

    A section can contain the answer shape somewhere in an aside ("20-30
    seconds of sprinting") while the statement about the attribute has no
    value at all.  The value that belongs to the attribute is the one whose
    neighbourhood (60 chars either side) contains a key stem, so "personal
    best time of 25:50" scores and a stray "10:20" in prose does not.
    """
    rx = _SHAPE_RX.get(shape)
    if rx is None:
        return 0.0
    text = str(text or "")
    key = set(key)
    for m in rx.finditer(text):
        window = text[max(0, m.start() - 60):m.end() + 60]
        if stems(window) & key:
            return 1.0
    return 0.0


def _confidence(score, rank):
    """Confidence in (0, 1] from the organ's rank and its unbounded score.

    Rank says the organ as a whole preferred this section; the score says how
    strongly the words matched.  Half of each keeps a top-ranked weak match
    from beating a lower-ranked exact one on the same date.
    """
    base = 1.0 / (1.0 + rank)
    try:
        s = float(score or 0.0)
    except (TypeError, ValueError):
        s = 0.0
    return round(0.5 * base + 0.5 * min(1.0, s / 10.0), 4)


def _body(text):
    """The section text without its ``## role (date)`` header line.

    The header carries a clock time ("## 10 User (2023/05/27 10:20)") and a
    date, which would otherwise make every section look like a duration
    answer and date every event to the session itself.  Derived fields are
    read from the body; the full text stays on the mention for evidence.
    """
    lines = str(text or "").split("\n")
    if lines and lines[0].lstrip().startswith("##"):
        return "\n".join(lines[1:])
    return str(text or "")


def _statements(text):
    """The declarative sentences of a turn (questions dropped).

    A state update is a statement.  A turn often mixes one ("...my old
    sneakers are in a shoe rack...") with a question ("any tips on how to
    keep them clean?"), and the question's words are exactly the ones a
    value detector would otherwise latch onto.  Splitting on sentence ends
    and keeping the non-interrogative part is language-independent enough
    for the English extractors here.
    """
    parts = re.split(r"(?<=[.!?])\s+", str(text or ""))
    return " ".join(p for p in parts if not p.rstrip().endswith("?"))


def _role(text):
    """The speaker of a turn section ("user"/"assistant"/""), from its header."""
    m = re.match(r"##\s+(?:\d+\s+)?(\w+)", str(text or ""))
    return m.group(1).lower() if m else ""


def mention_from_hit(hit, mention_time=None, owner="default", rank=0,
                     shape="other", key=()):
    """One ``StateMention`` dict from an archive search hit.

    The hit is the organ's own row (doc_id/version/start/end/section/text/
    score); nothing is rewritten except the derived fields.  ``mention_time``
    is the session date of the document, which the archive does not store.
    """
    text = str(hit.get("text") or "")
    body = _statements(_body(text))
    mt = _iso_day(mention_time) or (str(mention_time or "")[:10] or None)
    et = _iso_date(body)
    if et is None or (mt and et > mt):
        et = mt
    return {
        "id": "%s:%s:%s" % (hit.get("doc_id"), hit.get("start"),
                           hit.get("end")),
        "doc_id": hit.get("doc_id"),
        "version": int(hit.get("version") or 1),
        "start": int(hit.get("start") or 0),
        "end": int(hit.get("end") or 0),
        "section": str(hit.get("section") or ""),
        "text": text,
        "score": float(hit.get("score") or 0.0),
        "owner": str(owner or "default"),
        "role": _role(text),
        "mention_time": mt,
        "event_time": et,
        "value_hint": _value_hint(body),
        "shape_score": _shape_score(body, shape),
        "proximity": _value_proximity(body, key, shape),
        "confidence": _confidence(hit.get("score"), rank),
        "supersedes": "",
        "superseded_by": "",
        "conflicts": [],
        "valid_from": None,
        "valid_to": None,
    }


# ---------------------------------------------------------------- the index

class StateIndex:
    """Append-only mentions with supersedes links and validity intervals.

    ``add`` never removes or rewrites a mention: a correction arrives as a
    new mention, and ``reindex`` derives the links and intervals from the
    whole list.  The class is deliberately independent of the archive so a
    test can build a history by hand and check the chain, the intervals and
    the selection without a tool server.
    """

    def __init__(self, mentions=None):
        self.mentions = list(mentions or [])
        self._linked = False

    def add(self, mention):
        self.mentions.append(mention)
        self._linked = False
        return mention

    def add_hits(self, hits, doc_dates=None, owner="default", shape="other",
                 key=None):
        dates = doc_dates or {}
        out = []
        for rank, hit in enumerate(hits):
            mt = dates.get(hit.get("doc_id"))
            out.append(self.add(mention_from_hit(
                hit, mention_time=mt, owner=owner, rank=rank, shape=shape,
                key=key or ())))
        return out

    # -- chain -------------------------------------------------------
    def _overlap(self, mention, key):
        """(coverage of the key, shared stems).

        Coverage is asymmetric on purpose: a long section that mentions the
        attribute is still about it, while a union-based Jaccard would
        punish every long retrieval window for its length.
        """
        got = stems(mention.get("text"))
        inter = len(got & key)
        return inter / float(len(key) or 1), inter

    def candidates(self, key, owner="default", min_cover=0.5, min_shared=2):
        """Mentions that speak about the key, best first.

        A mention qualifies when it shares at least two stems with the key
        (one for a one-stem key) and covers half of it: a sentence sharing
        only "time" is not about my best time.
        """
        key = set(key)
        if not key:
            return []
        need = 1 if len(key) == 1 else min_shared
        out = []
        for m in self.mentions:
            if owner is not None and m.get("owner") not in (owner, "default"):
                continue
            cover, shared = self._overlap(m, key)
            if shared >= need and cover >= min_cover:
                out.append((cover, shared, m))
        out.sort(key=lambda t: (-t[0], -t[1], -t[2].get("score", 0.0),
                                t[2].get("mention_time") or "",
                                t[2].get("start") or 0))
        return [m for _j, _s, m in out]

    def reindex(self, key, owner="default"):
        """Link the candidates of ``key`` into one chain, oldest first.

        Ordering is by event time, then mention time, then confidence: a
        sentence about an old event said today sorts where the event
        happened, and two statements of the same event sort by when they
        were said and how sure the reader was.  The list stays append-only -
        only ``supersedes``/``superseded_by``/``valid_from``/``valid_to`` of
        the candidates are (re)written, and every mention keeps its row.
        """
        chain = self.candidates(key, owner=owner)
        for m in chain:
            m["supersedes"] = ""
            m["superseded_by"] = ""
            m["conflicts"] = []
            m["valid_from"] = None
            m["valid_to"] = None
        chain.sort(key=lambda m: (m.get("event_time") or "",
                                  m.get("mention_time") or "",
                                  1 if m.get("role") == "user" else 0,
                                  m.get("proximity") or 0.0,
                                  m.get("shape_score") or 0.0,
                                  m.get("confidence") or 0.0,
                                  -(m.get("start") or 0)))
        for i, cur in enumerate(chain):
            if i:
                prev = chain[i - 1]
                cur["supersedes"] = prev["id"]
                prev["superseded_by"] = cur["id"]
            cur["valid_from"] = cur.get("event_time")
            cur["valid_to"] = (chain[i + 1].get("event_time")
                               if i + 1 < len(chain) else None)
        # two statements with the SAME event time but different text are a
        # conflict, not a supersession: neither is newer, so the chain keeps
        # both and the answer stage must see the disagreement.
        by_time = {}
        for m in chain:
            by_time.setdefault(m.get("event_time"), []).append(m)
        for group in by_time.values():
            if len(group) < 2:
                continue
            for m in group:
                m["conflicts"] = [o["id"] for o in group
                                  if o is not m and o.get("text") != m.get("text")]
        self._linked = True
        return chain

    # -- selection ---------------------------------------------------
    def resolve(self, key, owner="default", intent=None, as_of=None):
        """The selected mention for ``intent`` at ``as_of`` plus the chain.

        ``current`` is the latest mention whose event time is not after the
        question date (a future-dated statement is not yet true); a tie on
        event time prefers the value-bearing, then the most confident, then
        the latest-said mention.  ``previous`` is the distinct statement
        before it, ``initial`` the first, and ``as_of`` the latest valid at a
        named date.  Selection is deterministic for a fixed chain.
        """
        chain = self.reindex(key, owner=owner)
        if not chain:
            return {"intent": intent, "selected": None, "chain": [],
                    "conflict": False}
        cutoff = str(as_of or "")[:10] or None
        eligible = [m for m in chain
                    if not cutoff or (m.get("event_time") or "") <= cutoff]
        if not eligible:
            eligible = chain
        if intent == "initial":
            pool = eligible
            best = min(pool, key=lambda m: (m.get("event_time") or "",
                                           m.get("mention_time") or "",
                                           -(m.get("confidence") or 0.0)))
        elif intent == "previous":
            # the value before the current one: the last distinct statement
            # older than the newest event time, not merely the second row
            newest = max((m.get("event_time") or "") for m in eligible)
            older = [m for m in eligible
                     if (m.get("event_time") or "") < newest]
            pool = older or eligible
            best = max(pool, key=lambda m: (
                m.get("event_time") or "", m.get("mention_time") or "",
                1 if m.get("role") == "user" else 0,
                m.get("proximity") or 0.0, m.get("shape_score") or 0.0,
                m.get("value_hint") or False,
                m.get("confidence") or 0.0))
        else:  # current / as_of / None
            best = max(eligible, key=lambda m: (
                m.get("event_time") or "", m.get("mention_time") or "",
                1 if m.get("role") == "user" else 0,
                m.get("proximity") or 0.0, m.get("shape_score") or 0.0,
                m.get("value_hint") or False,
                m.get("confidence") or 0.0))
        # A history is a set of mentions from DIFFERENT sessions.  Several
        # statements inside one session are one conversation, not an update
        # sequence: their event dates can differ (a sentence may name an old
        # year) and treating that as a conflict let a single-session question
        # be reordered by an unrelated sentence.
        times = {m.get("mention_time") or m.get("event_time") for m in chain}
        return {"intent": intent, "selected": best, "chain": chain,
                "conflict": len(times) > 1}


# ------------------------------------------------------------- integration

def _hit_evidence(hit, budget):
    text = str(hit.get("text") or "")
    return {
        "doc_id": hit.get("doc_id"),
        "version": int(hit.get("version") or 1),
        "start": int(hit.get("start") or 0),
        "end": int(hit.get("end") or 0),
        "section": str(hit.get("section") or ""),
        "excerpt": text[:max(0, int(budget))],
        "score": float(hit.get("score") or 0.0),
    }


def _ev_key(ev):
    return (ev.get("doc_id"), ev.get("version"), ev.get("start"), ev.get("end"))


def rank_package(query, rust, pkg, doc_ids=None, doc_dates=None,
                 budget=32768, owner="default", k=20, enabled=True):
    """Move the selected state mention to the front of a context package.

    One extra search for the question's key; the chain is built from those
    hits and resolved by intent (``current`` when the question has no cue
    but the chain conflicts).  The selected hit is inserted first unless it
    is already there, and the rest of the package keeps its order and
    content.  Returns the package unchanged on any miss, on a one-value
    chain, or on any organ error: this is an ordering repair, never a
    replacement for retrieval.
    """
    if not enabled or not isinstance(pkg, dict) or rust is None:
        return pkg
    try:
        if not is_state_question(query):
            return pkg
        key = key_stems(query)
        if len(key) < 1:
            return pkg
        hits = rust.search_hits(" ".join(key), k=max(int(k), 20),
                                doc_ids=doc_ids)
        if not hits:
            return pkg
        idx = StateIndex()
        idx.add_hits(hits, doc_dates=doc_dates, owner=owner,
                     shape=answer_shape(query), key=key)
        it = intent(query)
        res = idx.resolve(key, owner=owner, intent=it,
                          as_of=_iso_date(as_of_time(query)) or None)
        sel = res.get("selected")
        if sel is None or not res.get("conflict"):
            return pkg
        ev = list(pkg.get("evidence") or [])
        _before_docs = sorted({str(e.get("doc_id")) for e in ev
                               if e.get("doc_id") is not None})
        # For a current-state read, the older statements in the chain are
        # no longer true; leaving them in the package lets the answer stage
        # quote the replaced value.  Drop exactly the chain rows that the
        # package also holds (same doc/version/offsets) and that are on the
        # wrong side of the selected one.  For "previous"/"initial" the
        # wrong side is the newer statements.  Nothing outside the chain is
        # touched, so multi-hop evidence keeps its rows.
        sel_t = sel.get("event_time") or ""
        if it in ("previous", "initial"):
            stale = {_ev_key(m) for m in res["chain"]
                     if (m.get("event_time") or "") > sel_t}
        else:
            stale = {_ev_key(m) for m in res["chain"]
                     if (m.get("event_time") or "") < sel_t}
        if stale:
            ev = [e for e in ev if _ev_key(e) not in stale]
        want = _hit_evidence(sel, budget)
        have = {_ev_key(e) for e in ev}
        if _ev_key(want) in have:
            # already present: just move it to the front
            ev = [e for e in ev if _ev_key(e) != _ev_key(want)]
            ev.insert(0, want)
        else:
            ev.insert(0, want)
        used = 0
        kept = []
        for e in ev:
            n = len(e.get("excerpt") or "")
            if kept and used + n > int(budget):
                continue
            kept.append(e)
            used += n
        out = dict(pkg)
        out["evidence"] = kept
        ver = dict(pkg.get("verification") or {})
        ver["state"] = {
            "key": sorted(key), "intent": it or "current",
            "selected": sel.get("id"), "event_time": sel.get("event_time"),
            "mention_time": sel.get("mention_time"),
            "chain": len(res.get("chain") or []),
            "conflict": bool(res.get("conflict")),
        }
        out["verification"] = ver
        try:
            from . import coverage_trace as _ct
        except ImportError:
            import coverage_trace as _ct
        _ct.trace("state_key", q=query, docs_before=_before_docs,
                  docs_after=sorted({str(e.get("doc_id")) for e in kept
                                     if e.get("doc_id") is not None}),
                  dropped=len(ev) - len(kept), selected=sel.get("id"),
                  intent=it or "current", chain=len(res.get("chain") or []),
                  conflict=bool(res.get("conflict")))
        return out
    except Exception:
        _fell_back()
        return pkg
