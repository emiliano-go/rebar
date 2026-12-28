"""Latent tool context: a typed store, compact mounts, and exact replay.

The idea this organ implements is the one the small-models-heads finding
records: a small model should not have to carry a retrieved page in its
token stream.  It issues a short typed call, a deterministic source
executes it, and the result is mounted as a compact structured state that
the answer layer reads.  The source is the archive the caller already
ingested; nothing here trains, and nothing here looks an answer up.

Three parts, all deterministic:

``Store``   typed records compiled from the archive's section text:
            personal facts (``workplace = Acme``), dated events, numbers
            with units, and money.  Every record keeps the document, turn
            and date it came from, so a mount can cite its source.  The
            revision is a hash of the records, not of the filesystem.

``Call``    the typed request parsed from a question: an operation
            (``span_days``, ``choice_order``, ``latest``, ``fact``) plus
            the content terms and the as-of date.  Parsing is grammar and
            vocabulary only; no benchmark name or answer enters it.

``Mount``   the executed result: at most a handful of records, an optional
            computed value with the records that justify it, a compact
            token encoding, a fixed-width hashed state vector, and the
            source table.  ``mount_id`` is the SHA-256 of the canonical
            mount, so ``replay`` can prove that the bytes returned later are
            the bytes that were mounted earlier (a cache that cannot prove
            that is reported as ``content_changed``, never silently used).

The decoder/KV path is deliberately not claimed here.  Rebar's byte decoder
is a separate serving path; this organ mounts at the consumer boundary and
keeps the state-vector form for a future KV reader.  The exact-replay cache
is what makes the mount reproducible in the meantime.

Opt-in only: ``REBAR_LATENT_CONTEXT`` selects the modes (``mount``,
``answer``, or ``1``/``on``/``all`` for both), ``REBAR_LATENT_CONTEXT_CACHE``
names the replay directory and ``REBAR_BASE_DATE`` supplies the as-of date
for "days ago" questions.  With the variable unset nothing in this module
runs.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field

try:
    from . import depth_state as _depth
except ImportError:  # flat import path
    try:
        import depth_state as _depth
    except ImportError:
        _depth = None

ENV = "REBAR_LATENT_CONTEXT"
CACHE_ENV = "REBAR_LATENT_CONTEXT_CACHE"
STORE_ENV = "REBAR_LATENT_CONTEXT_STORE"
#: Representation depth of the mounted state (see depth_state.py).
DEPTH_ENV = "REBAR_LATENT_DEPTH"
#: Direct-answer policy: which ops may answer, and at what confidence.
MIN_CONF_ENV = "REBAR_LATENT_MIN_CONF"
DIRECT_OPS_ENV = "REBAR_LATENT_DIRECT_OPS"
STATE_DIM = 64
MAX_RECORDS = 8
MAX_MOUNT_CHARS = 1600
#: A mount is mounted next to ordinary spans; more than this many synthetic
#: sections would spend more attention than the page it replaces.
MAX_MOUNT_SPANS = 4
#: Only a computed mount whose value is derived from two dated records is
#: offered as a direct answer.  ``latest``/``earliest`` mount a whole
#: sentence: that is evidence for a reader, never an answer, and the measured
#: override accuracy for them was 0/38 on the dev split.  ``span_days`` is
#: kept out of the default set for the same measured reason (13/31 correct,
#: but the cases it fixed were already answered, and it broke 5 correct
#: answers); an experiment can opt it back in with REBAR_LATENT_DIRECT_OPS.
DIRECT_OPS = ("choice_order",)
MIN_DIRECT_CONF = 0.9

# ---------------------------------------------------------------- vocabulary

_STOP = set("""a an the of for with given and to in is are was were that this
these those from on or be by as at it its using use can could you me my your
mine i we our us please find get calculate compute return returns number
string value name specified needs need wants want based should would must also
which into without per each when where what who whom whose how many much did
do does done have has had happened happen between before after during first
last latest earliest oldest most recent new old long take took tooks
there their they them he she his her about over under again more less than
then once twice time times day days week weeks month months year years hour
hours minute minutes ago later earlier while still just only very really
something anything everything nothing one two three four five six seven
eight nine ten""".split())

#: Question framing that names the task, not the subject.
_FILLER = set("""remember recall tell know think maybe perhaps actually
question answer according notes note record records file files document
documents session sessions conversation conversations said say says mentioned
mention mentioned remember""".split())

_FACT_PATTERNS = [
    (re.compile(r"\bmy ([a-z][a-z0-9' ]{2,40}?) (?:is|are|was) ([^.,;!?\"']{1,80})",
                re.I), lambda m: (m.group(1), m.group(2))),
    (re.compile(r"\bi (?:work|working) (?:at|for) ([^.,;!?\"']{2,60})", re.I),
     lambda m: ("workplace", m.group(1))),
    (re.compile(r"\bi live in ([^.,;!?\"']{2,60})", re.I),
     lambda m: ("city", m.group(1))),
    (re.compile(r"\bi(?:'m| am) allergic to ([^.,;!?\"']{2,60})", re.I),
     lambda m: ("allergy", m.group(1))),
    (re.compile(r"\bi (?:like|love|prefer|enjoy) ([^.,;!?\"']{2,60})", re.I),
     lambda m: ("preference", m.group(1))),
    (re.compile(r"\bi (?:don't like|dont like|hate|dislike) ([^.,;!?\"']{2,60})",
                re.I), lambda m: ("dislike", m.group(1))),
    (re.compile(r"\bi (?:bought|got|purchased|ordered) (?:a|an|the) "
                r"([^.,;!?\"']{2,60})", re.I), lambda m: ("owned item", m.group(1))),
    (re.compile(r"\bi (?:moved|relocated) to ([^.,;!?\"']{2,60})", re.I),
     lambda m: ("city", m.group(1))),
    (re.compile(r"\bi (?:have|got|adopted) an? ([a-z ]{2,30}?) named "
                r"([A-Za-z][^.,;!?\"']{1,40})", re.I),
     lambda m: (m.group(1), m.group(2))),
    (re.compile(r"\bi am (?:a|an) ([a-z][a-z ]{2,50})", re.I),
     lambda m: ("profession", m.group(1))),
]

_UNIT = (r"(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|"
         r"dollars?|euros?|bucks|km|kilometers?|miles?|pages?|times?)")
_NUM_UNIT_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(%s)\b" % _UNIT, re.I)
_MONEY_RE = re.compile(r"[$€£¥]\s?(\d+(?:[.,]\d+)?)")
_DATE_RE = re.compile(
    r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b|"
    r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b|"
    r"\b(\d{1,2})/(\d{1,2})\b|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})"
    r"(?:st|nd|rd|th)?"
    r"(?:,?\s+(\d{4}))?\b", re.I)
_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}


def _words(text):
    return re.findall(r"[a-z0-9][a-z0-9'._-]*", str(text).lower())


def stem(word):
    """A small, fixed suffix fold: enough that 'meetings' finds 'meeting'."""
    w = str(word).lower().strip("'._-")
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def terms(text):
    """Content terms of a question or record, stemmed and de-duplicated."""
    out = []
    for w in _words(text):
        if w in _STOP or w in _FILLER or len(w) < 2:
            continue
        s = stem(w)
        if s and s not in out:
            out.append(s)
    return out


def _parse_date(text, default_year=None):
    """First date in ``text`` as ``YYYY-MM-DD`` (None when there is none)."""
    m = _DATE_RE.search(str(text))
    if not m:
        return None
    if m.group(1):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    elif m.group(4):
        mo, d, y = int(m.group(4)), int(m.group(5)), int(m.group(6))
    elif m.group(7):
        mo, d = int(m.group(7)), int(m.group(8))
        y = int(default_year or 0)
        if not y:
            return None
    else:
        mo, d = _MONTHS[m.group(9).lower()[:3]], int(m.group(10))
        y = int(m.group(11) or default_year or 0)
        if not y:
            return None
    if not (1 <= mo <= 12 and 1 <= d <= 31 and 1900 <= y <= 2200):
        return None
    return "%04d-%02d-%02d" % (y, mo, d)


def _days_between(a, b):
    import datetime as _dt
    da = _dt.date.fromisoformat(a)
    db = _dt.date.fromisoformat(b)
    return (db - da).days


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday")
_REL_AGO_RE = re.compile(
    r"\b(?:(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?"
    r"(days?|weeks?|months?|years?)\s+ago\b", re.I)
_REL_LAST_RE = re.compile(r"\blast\s+(week|month|year)\b", re.I)
_REL_WEEKDAY_RE = re.compile(
    r"\b(last|this|next)?\s*(%s)\b" % "|".join(_WEEKDAYS), re.I)
_REL_MONTH_DAY_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_REL_MID_MONTH_RE = re.compile(
    r"\b(mid|early|late)[- ]?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    re.I)
_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10}


def resolve_date(text, base_date):
    """The date a sentence states or implies, relative to the session date.

    Explicit dates win. Otherwise "yesterday", "N weeks ago", "last Sunday"
    and "March 3" are resolved against the session's date, because a chat
    turn is written on the day it happens but it talks about other days -
    using the session date for every event makes two events in one session
    look simultaneous and a "days between" answer zero.
    """
    import datetime as _dt
    explicit = _parse_date(text, default_year=(
        int(base_date[:4]) if base_date else None))
    if explicit:
        return explicit
    if not base_date:
        return None
    try:
        base = _dt.date.fromisoformat(base_date)
    except ValueError:
        return None
    low = str(text).lower()
    if re.search(r"\byesterday\b", low):
        return (base - _dt.timedelta(days=1)).isoformat()
    if re.search(r"\btoday\b", low):
        return base.isoformat()
    m = _REL_AGO_RE.search(low)
    if m:
        n = _WORD_NUM.get((m.group(1) or "1").lower(), 1)
        unit = m.group(2).lower()
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit.rstrip("s")]
        return (base - _dt.timedelta(days=n * days)).isoformat()
    m = _REL_LAST_RE.search(low)
    if m:
        days = {"week": 7, "month": 30, "year": 365}[m.group(1).lower()]
        return (base - _dt.timedelta(days=days)).isoformat()
    m = _REL_WEEKDAY_RE.search(low)
    if m:
        want = _WEEKDAYS.index(m.group(2).lower())
        delta = (base.weekday() - want) % 7
        if (m.group(1) or "").lower() == "next":
            delta = -((want - base.weekday()) % 7 or 7)
        return (base - _dt.timedelta(days=delta)).isoformat()
    m = _REL_MONTH_DAY_RE.search(low)
    if m:
        mo, day = _MONTHS[m.group(1).lower()[:3]], int(m.group(2))
        try:
            got = _dt.date(base.year, mo, day)
        except ValueError:
            return None
        if got > base + _dt.timedelta(days=30):
            got = got.replace(year=base.year - 1)
        return got.isoformat()
    m = _REL_MID_MONTH_RE.search(low)
    if m:
        mo = _MONTHS[m.group(2).lower()[:3]]
        day = {"mid": 15, "early": 5, "late": 25}[m.group(1).lower()]
        try:
            got = _dt.date(base.year, mo, day)
        except ValueError:
            return None
        if got > base + _dt.timedelta(days=30):
            got = got.replace(year=base.year - 1)
        return got.isoformat()
    return None


def _sha(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------- source

@dataclass(frozen=True, order=True)
class Source:
    """Where one record was read: document, session, turn and date."""

    doc: str
    session: str
    turn: int
    role: str
    date: str

    def label(self):
        return "%s#%d" % (self.doc, self.turn)

    def to_obj(self):
        return {"doc": self.doc, "session": self.session, "turn": self.turn,
                "role": self.role, "date": self.date}

    @classmethod
    def from_obj(cls, obj):
        return cls(str(obj.get("doc") or ""), str(obj.get("session") or ""),
                   int(obj.get("turn") or 0), str(obj.get("role") or ""),
                   str(obj.get("date") or ""))


# ------------------------------------------------------------------- record

@dataclass(frozen=True)
class Record:
    """One typed fact, dated event, number or amount, with its source."""

    rid: str
    kind: str
    key: str
    value: str
    date: str
    source: Source
    text: str

    def tokens(self):
        got = _TOKEN_CACHE.get(self.rid)
        if got is None:
            got = frozenset(terms(" ".join((self.key, self.value, self.text))))
            if len(_TOKEN_CACHE) >= 200_000:
                _TOKEN_CACHE.clear()
            _TOKEN_CACHE[self.rid] = got
        return got

    def to_obj(self):
        return {"rid": self.rid, "kind": self.kind, "key": self.key,
                "value": self.value, "date": self.date,
                "source": self.source.to_obj(), "text": self.text}

    @classmethod
    def from_obj(cls, obj):
        return cls(str(obj["rid"]), str(obj["kind"]), str(obj["key"]),
                   str(obj["value"]), str(obj.get("date") or ""),
                   Source.from_obj(obj["source"]), str(obj.get("text") or ""))


#: Record tokens are a pure function of immutable fields, and a query scores
#: every record several times; recomputing the stem set each time made the
#: organ slower than the retrieval it mounts beside.
_TOKEN_CACHE = {}


def _record(kind, key, value, date, source, text):
    key = " ".join(str(key).lower().split())[:80]
    value = " ".join(str(value).split())[:160]
    canonical = "\x1f".join((kind, key, value, date, source.doc,
                             str(source.turn), source.role))
    return Record(_sha(canonical)[:16], kind, key, value, date, source,
                  " ".join(str(text).split())[:240])


# -------------------------------------------------------------------- store

class Store:
    """Typed records plus an inverted term index; revision is content-only."""

    def __init__(self, records):
        self.records = tuple(sorted(records, key=lambda r: (
            r.date, r.source.doc, r.source.turn, r.kind, r.key, r.value, r.rid)))
        index = {}
        for i, rec in enumerate(self.records):
            for tok in rec.tokens():
                index.setdefault(tok, []).append(i)
        self.index = {k: tuple(v) for k, v in sorted(index.items())}
        self.revision = _sha("\n".join(
            json.dumps(r.to_obj(), sort_keys=True, ensure_ascii=False)
            for r in self.records))[:16]
        n = len(self.records)
        self.idf = {t: math.log(1.0 + n / (1.0 + len(ids)))
                    for t, ids in self.index.items()}

    def __len__(self):
        return len(self.records)

    def find(self, term):
        return [self.records[i] for i in self.index.get(stem(term), ())]

    def to_obj(self):
        return {"revision": self.revision,
                "records": [r.to_obj() for r in self.records]}

    @classmethod
    def from_obj(cls, obj):
        return cls([Record.from_obj(r) for r in obj.get("records") or []])

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp.%d" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_obj(), fh, sort_keys=True, ensure_ascii=False)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_obj(json.load(fh))


_SECTION_SESSION_RE = re.compile(r"^#\s*(?:Session\s+)?(\S+)\s*[-\u2013]\s*(.*)$",
                                 re.M)
_TURN_HEAD_RE = re.compile(r"^##\s+(\d+)\s+([A-Za-z]+)\s*\((.*?)\)\s*$", re.M)


def _section_meta(doc, text, doc_date):
    """(session, date) for one archive section."""
    session = ""
    date = doc_date or ""
    m = _SECTION_SESSION_RE.search(text)
    if m:
        session = m.group(1)
        date = _parse_date(m.group(2)) or date
    if not session:
        session = os.path.splitext(os.path.basename(doc))[0]
    return session, date


def _turn_blocks(text):
    """``(turn, role, heading_date, body)`` for every turn in a section.

    A section is normally one turn, but the same reader must also work when
    a caller hands it a whole session: taking only the first heading would
    attribute every later turn (and its dates) to the first speaker.
    """
    heads = list(_TURN_HEAD_RE.finditer(text))
    if not heads:
        return [(0, "", "", text)]
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out.append((int(m.group(1)), m.group(2).lower(), m.group(3),
                    text[m.end():end]))
    return out


def _sentences(text):
    # headings are section structure, not claims: a turn heading left in the
    # body would become an "event" whose key is a date and a role.
    text = "\n".join(line for line in str(text).splitlines()
                     if not line.lstrip().startswith("#"))
    protected = re.sub(
        r"\b(St|Mr|Mrs|Ms|Dr|Jr|Sr|vs|etc|e\.g|i\.e|approx|No)\.", r"\1<DOT>",
        text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [s.replace("<DOT>", ".").strip() for s in parts
            if len(s.strip()) > 8]


_CLAUSE_END = re.compile(
    r"\s+(?:and|but|because|so|while|when|which|that|then)\s+", re.I)


def _short_value(value):
    """A fact value stops at the next clause; a sentence is not an attribute."""
    value = " ".join(str(value).split()).strip(" .,;:!?\"'")
    return _CLAUSE_END.split(value, 1)[0].strip(" .,;:!?\"'")[:160]


def _records_from_section(doc, text, doc_date=""):
    """The typed records one section (one turn) contributes."""
    out = []
    session, header_date = _section_meta(doc, text, doc_date)
    for turn, role, heading_date, body in _turn_blocks(text):
        date = _parse_date(heading_date) or header_date
        src = Source(doc=doc, session=session, turn=turn, role=role, date=date)
        # One date for the turn when a sentence does not state its own: a
        # turn says "my coffee maker ... I bought it three weeks ago", and
        # the pronoun sentence is where the date lives. The first resolvable
        # date is the turn's best guess, never better than an explicit one.
        turn_date = resolve_date(body, date) or date
        for sent in _sentences(body):
            clean = " ".join(sent.split())
            for pat, fn in _FACT_PATTERNS:
                for m in pat.finditer(clean):
                    key, value = fn(m)
                    key = re.sub(r"\s+", " ", key).strip().lower()
                    value = _short_value(value)
                    if key and value and "'" not in key:
                        out.append(_record("fact", key, value, date, src,
                                           clean))
            for m in _NUM_UNIT_RE.finditer(clean):
                out.append(_record("number", m.group(2).lower(),
                                   m.group(1).replace(",", ""), date, src,
                                   clean))
            for m in _MONEY_RE.finditer(clean):
                out.append(_record("money", "amount",
                                   m.group(1).replace(",", ""), date, src,
                                   clean))
            stated = resolve_date(clean, date) or turn_date
            event_date = stated or date
            key = " ".join(terms(clean)[:4])
            if key:
                out.append(_record("event", key, clean, event_date, src,
                                   clean))
    return out


def compile_sections(sections, dates=None):
    """Build a :class:`Store` from ``(doc_name, text)`` sections.

    ``dates`` maps a document name to its session date when the section
    text does not carry one.  Duplicate records (the same turn fetched
    twice by two overlapping spans) collapse by ``rid``.
    """
    dates = dates or {}
    seen = {}
    for doc, text in sections:
        for rec in _records_from_section(doc, text, dates.get(doc, "")):
            seen.setdefault(rec.rid, rec)
    return Store(seen.values())


def store_from_ctx(ctx):
    """The store for a consumer context, compiled once per document view.

    The cache lives on the context, not in the process: a context is one
    owner's view of one archive, so a second question over the same view
    reuses the records while two owners (or a masked/shuffled haystack)
    can never read each other's store.  A process-global cache keyed by
    span offsets and file names was the earlier design; two archives with
    the same layout and dates collided, which is an isolation bug, not a
    slow path.
    """
    if not isinstance(ctx, dict):
        return None
    cached = ctx.get("_latent_store")
    if cached is not None:
        return cached
    span_list = ctx.get("spans") or []
    doc = ctx.get("doc")
    if doc is None or not span_list:
        return None
    filemap = ctx.get("rust_filemap") or {}
    dates = {}
    for did, fname in filemap.items():
        d = (ctx.get("rust_doc_dates") or {}).get(did)
        if d:
            dates[fname] = str(d)[:10]
    sections = []
    # One materialization beats one daemon round trip per section. The cap
    # keeps a very large archive streaming through the bounded LRU instead
    # of pinning all of it in memory for an optional organ.
    full = None
    try:
        if len(doc) <= 32_000_000:
            full = bytes(doc)
    except Exception:
        _fell_back()
        full = None
    for a, b, _h in span_list:
        try:
            text = full[a:b] if full is not None else doc[a:b]
        except Exception:
            _fell_back()
            continue
        if isinstance(text, (bytes, bytearray, memoryview)):
            text = bytes(text).decode("latin-1")
        sections.append((_h, text))
    store = compile_sections(sections, dates)
    ctx["_latent_store"] = store
    return store


# --------------------------------------------------------------------- call

@dataclass(frozen=True)
class Call:
    op: str
    terms: tuple = ()
    groups: tuple = ()
    as_of: str = ""
    order: str = ""          # "first" / "last" for choice_order
    unit: str = "days"
    labels: tuple = ()
    window: tuple = ()       # (start, end) when the question names a month

    def to_obj(self):
        return {"op": self.op, "terms": list(self.terms),
                "groups": [list(g) for g in self.groups], "as_of": self.as_of,
                "order": self.order, "unit": self.unit,
                "labels": list(self.labels), "window": list(self.window)}

    @classmethod
    def from_obj(cls, obj):
        return cls(str(obj.get("op") or "fact"),
                   tuple(obj.get("terms") or ()),
                   tuple(tuple(g) for g in obj.get("groups") or ()),
                   str(obj.get("as_of") or ""), str(obj.get("order") or ""),
                   str(obj.get("unit") or "days"),
                   tuple(obj.get("labels") or ()),
                   tuple(obj.get("window") or ()))

    def key(self):
        return json.dumps(self.to_obj(), sort_keys=True)


_SPAN_RE = re.compile(
    r"how (?:many|much) (days?|weeks?|months?|years?|hours?|minutes?)", re.I)
_BETWEEN_RE = re.compile(r"(?:between|from)\s+(.+?)\s+(?:and|to)\s+(.+)", re.I)
_BEFORE_RE = re.compile(
    r"how many \w+ (before|after)\s+(.+?)\s+(?:did|was|were|had)\s+(.+)", re.I)
_TAKE_RE = re.compile(
    r"how many \w+ did it take (?:for me )?to\s+(.+?)\s+(?:after|from)\s+(.+)",
    re.I)
_AGO_RE = re.compile(r"how many \w+ ago\s+(.+)", re.I)
_QUOTED_RE = re.compile(r"['\"]([^'\"]{2,80})['\"]")
_OR_RE = re.compile(r"\bthe\s+(.+?)\s+or\s+the\s+(.+?)(?:\?|$)", re.I)
_ORDER_FIRST = re.compile(r"\b(first|earliest|oldest|before|sooner)\b", re.I)
_ORDER_LAST = re.compile(r"\b(last|later|latest|newest|after|most recent)\b", re.I)
_IN_MONTH_RE = re.compile(
    r"\bin\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"(?:\s+(\d{4}))?\b", re.I)
#: A quoted item is often named by a noun after the quote ("the 'Data
#: Analysis using Python' webinar"); a preposition or verb after it is the
#: question's grammar, not part of the name.
_LABEL_STOP = set("""in at on from for to and or did was were is are happened
happen first last before after that which the a an of by with during
event workshop? session? about""".split())


def _candidate_labels(q):
    """The alternative names a choice question offers, longest honest form."""
    out = []
    for m in re.finditer(r"['\"]([^'\"]{2,80})['\"]\s*([A-Za-z][A-Za-z-]*)?", q):
        base = m.group(1).strip()
        nxt = (m.group(2) or "").strip()
        if nxt and nxt.lower() not in _LABEL_STOP:
            base = (base + " " + nxt).strip()
        if base.lower() not in {x.lower() for x in out}:
            out.append(base)
    if len(out) < 2:
        om = _OR_RE.search(q)
        if om:
            out = [om.group(1).strip(), om.group(2).strip()]
    return out


def _month_window(q, as_of):
    """First and last day of a month the question names, in the as-of year."""
    m = _IN_MONTH_RE.search(q)
    if not m:
        return ()
    import calendar
    import datetime as _dt
    mo = _MONTHS[m.group(1).lower()[:3]]
    year = int(m.group(2) or (as_of[:4] if as_of else 0))
    if not year:
        return ()
    last = calendar.monthrange(year, mo)[1]
    return ("%04d-%02d-01" % (year, mo), "%04d-%02d-%02d" % (year, mo, last))


def parse_call(question, as_of=""):
    """Question -> typed call, using grammar and vocabulary only."""
    q = " ".join(str(question).split())
    low = q.lower()
    qterms = tuple(terms(q))
    window = _month_window(q, as_of)
    unit = "days"
    m = _SPAN_RE.search(low)
    if m:
        unit = m.group(1).lower().rstrip("s") + "s"
        b = _BETWEEN_RE.search(q)
        if b:
            g1, g2 = terms(b.group(1)), terms(b.group(2))
            if g1 and g2:
                return Call("span_days", qterms, (tuple(g1), tuple(g2)),
                            as_of, unit=unit)
        before = _BEFORE_RE.search(q)
        if before:
            anchor, target = terms(before.group(2)), terms(before.group(3))
            if anchor and target:
                return Call("span_days", qterms,
                            (tuple(anchor), tuple(target)), as_of,
                            order=before.group(1).lower(), unit=unit)
        take = _TAKE_RE.search(q)
        if take:
            target, anchor = terms(take.group(1)), terms(take.group(2))
            if target and anchor:
                return Call("span_days", qterms,
                            (tuple(anchor), tuple(target)), as_of,
                            order="after", unit=unit)
        ago = _AGO_RE.search(q)
        if ago:
            g = terms(ago.group(1))
            if g:
                return Call("span_days", qterms, (tuple(g),), as_of,
                            order="ago", unit=unit)
        # "how many X between A and B" without a between phrase: fall back
        # to the two strongest dated records matching the whole question.
        if qterms:
            return Call("span_days", qterms, (), as_of, unit=unit)
    if re.search(r"\b(first|earlier|before|sooner|last|later|after|newest|"
                 r"most recent)\b", low) and (" or " in low or _QUOTED_RE.search(q)):
        cands = _candidate_labels(q)
        if len(cands) >= 2:
            order = "first" if _ORDER_FIRST.search(low) else "last"
            return Call("choice_order", qterms,
                        tuple(tuple(terms(c)) for c in cands[:2]), as_of,
                        order=order, labels=tuple(cands[:2]),
                        window=window)
    if re.search(r"\b(latest|most recent|newest|last)\b", low):
        return Call("latest", qterms, (), as_of, window=window)
    if re.search(r"\b(earliest|oldest|first)\b", low):
        return Call("earliest", qterms, (), as_of)
    return Call("fact", qterms, (), as_of)


# ------------------------------------------------------------------ execute

@dataclass
class Mount:
    """The executed call: records, computed values, sources and state."""

    call: Call
    store_revision: str
    records: tuple = ()
    computed: tuple = ()
    sources: tuple = ()
    confidence: float = 0.0
    reason: str = ""
    #: Optional depth-split representation of this mount (opt-in).
    depth: object = None

    def mount_id(self):
        return _sha(self.canonical())[:16]

    def canonical(self):
        obj = {
            "call": self.call.to_obj(),
            "store": self.store_revision,
            "records": [r.to_obj() for r in self.records],
            "computed": [dict(c) for c in self.computed],
        }
        if self.depth is not None:
            obj["depth"] = json.loads(self.depth.canonical())
        return json.dumps(obj, sort_keys=True, ensure_ascii=False)

    def tokens(self):
        out = ["@M|%s|%s" % (self.call.op, self.store_revision)]
        for rec in self.records:
            out.append("@R|%s|%s|%s|%s|%s" % (
                rec.kind, rec.date or "?", rec.key, rec.value,
                rec.source.label()))
        for comp in self.computed:
            out.append("@C|%s|%s|%s" % (
                comp["name"], comp["value"],
                ",".join(comp.get("refs") or ())))
        return out

    def state(self, dim=STATE_DIM):
        """A fixed-width hashed vector: a KV-like handle, not a model state."""
        vec = [0.0] * dim
        for i, tok in enumerate(self.tokens()):
            digest = hashlib.sha256(("%d|%s" % (i, tok)).encode()).digest()
            for j in range(0, min(len(digest), 16), 2):
                idx = digest[j] % dim
                sign = 1.0 if digest[j + 1] & 1 else -1.0
                vec[idx] += sign
        for rec in self.records:
            if not rec.date:
                continue
            import datetime as _dt
            d = _dt.date.fromisoformat(rec.date).toordinal()
            vec[d % dim] += math.sin(2 * math.pi * d / 365.25)
            vec[(d + 7) % dim] += math.cos(2 * math.pi * d / 365.25)
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return tuple(round(x / norm, 6) for x in vec)

    def text(self):
        head = "[latent %s op=%s conf=%.2f]" % (
            self.mount_id(), self.call.op, self.confidence)
        lines = [head]
        for rec in self.records:
            lines.append("- %s %s = %s [%s]" % (
                rec.date or "undated", rec.key, rec.value,
                rec.source.label()))
        if self.depth is not None:
            lines.extend(self.depth.lines())
        for comp in self.computed:
            lines.append("= %s %s [%s]" % (
                comp["name"], comp["value"],
                ",".join(comp.get("refs") or ())))
        if self.reason:
            lines.append("! %s" % self.reason)
        return "\n".join(lines)[:MAX_MOUNT_CHARS]

    def to_obj(self):
        return json.loads(self.canonical()) | {
            "mount_id": self.mount_id(),
            "confidence": self.confidence,
            "reason": self.reason,
            "tokens": self.tokens(),
            "state": list(self.state()),
            "text": self.text(),
        } | ({"depth": self.depth.to_obj()} if self.depth is not None else {})


def _record_score(store, rec, wanted, role_prior=True):
    toks = rec.tokens()
    hit = [t for t in wanted if t in toks]
    if not hit:
        return 0.0
    score = sum(store.idf.get(t, 0.5) for t in hit)
    score *= 1.0 + 0.5 * len(hit) / max(1, len(wanted))
    key_hit = [t for t in hit if t in frozenset(terms(rec.key))]
    score += 0.35 * len(key_hit)
    # A date resolved from the sentence is about the event; the session date
    # is only when the turn was written. Two mentions in one session differ
    # exactly by this, and without it the chatty one wins.
    if rec.date and rec.source.date and rec.date != rec.source.date:
        score += 0.5
    if role_prior and rec.source.role == "user":
        score += 0.25
    if rec.kind == "fact":
        score += 0.15
    return score


def _best_dated(store, wanted, k=3, min_score=1.0, dedupe_date=False,
                window=()):
    scored = []
    for rec in store.records:
        if not rec.date:
            continue
        if window and not (window[0] <= rec.date <= window[1]):
            continue
        s = _record_score(store, rec, wanted)
        if s >= min_score:
            scored.append((s, len(rec.tokens()), rec))
    scored.sort(key=lambda t: (-t[0], t[1], t[2].date, t[2].rid))
    out, seen = [], set()
    for s, _n, rec in scored:
        key = rec.date if dedupe_date else (
            rec.source.doc, rec.source.turn, rec.key, rec.value)
        if key in seen:
            continue
        seen.add(key)
        out.append((s, rec))
        if len(out) >= k:
            break
    return out


def _top_records(store, wanted, k=MAX_RECORDS, min_score=0.8):
    scored = []
    for rec in store.records:
        s = _record_score(store, rec, wanted)
        if s >= min_score:
            scored.append((s, rec))
    scored.sort(key=lambda t: (-t[0], t[1].date, t[1].rid))
    out, seen = [], set()
    for s, rec in scored:
        key = (rec.kind, rec.key, rec.value, rec.date)
        if key in seen:
            continue
        seen.add(key)
        out.append((s, rec))
        if len(out) >= k:
            break
    return out


def _sources(records):
    seen, out = set(), []
    for rec in records:
        src = rec.source
        if src.doc in seen:
            continue
        seen.add(src.doc)
        out.append(src)
    return tuple(out)


def _valid_days(n):
    return 0 < n <= 3660


def execute(store, call):
    """Run one typed call against the store and return a :class:`Mount`."""
    wanted = list(call.terms)

    def mount(records, computed=(), confidence=0.0, reason=""):
        return Mount(call=call, store_revision=store.revision,
                     records=tuple(records), computed=tuple(computed),
                     sources=_sources(records), confidence=confidence,
                     reason=reason)

    if call.op == "span_days":
        pairs = []
        groups = [list(g) for g in call.groups if g]
        if len(groups) >= 2:
            for g in groups[:2]:
                pairs.append(_best_dated(store, g, k=4))
        elif len(groups) == 1:
            pairs.append(_best_dated(store, groups[0], k=4))
        if len(pairs) == 1 and call.order == "ago" and call.as_of:
            best = pairs[0]
            if best:
                s, rec = best[0]
                days = _days_between(rec.date, call.as_of)
                if _valid_days(days):
                    comp = {"name": "days_before", "value": "%d days" % days,
                            "refs": [rec.rid, "as_of:%s" % call.as_of]}
                    return mount([rec], [comp], min(0.9, 0.4 + s / 10),
                                 "one event and the question date")
        if len(pairs) == 2 and pairs[0] and pairs[1]:
            cands = []
            for s1, r1 in pairs[0]:
                for s2, r2 in pairs[1]:
                    if r1.rid == r2.rid:
                        continue
                    if call.order == "before":
                        days = _days_between(r2.date, r1.date)  # anchor - target
                    elif call.order == "after":
                        days = _days_between(r1.date, r2.date)  # target - anchor
                    else:
                        days = abs(_days_between(r1.date, r2.date))
                    if not _valid_days(days):
                        continue
                    score = s1 + s2 - (1.0 if days == 0 else 0.0)
                    cands.append((score, -days if days else 0, r1, r2, days))
            if cands:
                cands.sort(key=lambda t: (-t[0], t[1], t[2].rid, t[3].rid))
                _sc, _neg, r1, r2, days = cands[0]
                if call.unit and call.unit != "days":
                    days = {"weeks": days // 7, "months": days // 30,
                            "years": days // 365, "hours": days * 24,
                            "minutes": days * 24 * 60}.get(call.unit, days)
                comp = {"name": "span", "value": "%d %s" % (days, call.unit),
                        "refs": [r1.rid, r2.rid]}
                return mount([r1, r2], [comp],
                             min(0.95, 0.3 + (cands[0][0]) / 20),
                             "two dated events")
            return mount([r for p in pairs for _s, r in p[:2]], (), 0.2,
                         "no ordered pair of dated events")
        # one group matched, the other did not: never guess the missing date
        got = [r for pair in pairs for _s, r in pair]
        if got:
            return mount(got[:MAX_RECORDS], (), 0.1, "only one side of the span")
        return mount([], (), 0.0, "no dated event matched")

    if call.op == "choice_order":
        picks = []
        for g in call.groups:
            best = _best_dated(store, g, k=3, min_score=1.0,
                               window=call.window)
            picks.append(best or None)
        if all(picks):
            best = None
            for s1, r1 in picks[0]:
                for s2, r2 in picks[1]:
                    if r1.date == r2.date or r1.rid == r2.rid:
                        continue
                    score = s1 + s2
                    if best is None or score > best[0]:
                        best = (score, r1, r2)
            if best:
                _sc, r1, r2 = best
                first = r1 if r1.date < r2.date else r2
                chosen = first if call.order == "first" else (
                    r1 if first is r2 else r2)
                idx = 0 if chosen.rid == r1.rid else 1
                label = (call.labels[idx] if idx < len(call.labels)
                         else " ".join(call.groups[idx]))
                comp = {"name": call.order, "value": label,
                        "refs": [r1.rid, r2.rid]}
                return mount([r1, r2], [comp],
                             min(0.95, 0.3 + _sc / 20),
                             "two dated candidates")
            return mount([r for p in picks for _s, r in p[:1]], (), 0.2,
                         "candidates share a date")
        got = [r for p in picks if p for _s, r in p[:1]]
        return mount(got[:MAX_RECORDS], (), 0.0, "one candidate undated")

    if call.op in ("latest", "earliest"):
        dated = _best_dated(store, wanted, k=6, min_score=1.0,
                            dedupe_date=True)
        if dated:
            ordered = sorted(dated, key=lambda t: t[1].date,
                             reverse=(call.op == "latest"))
            _s, rec = ordered[0]
            comp = {"name": call.op, "value": rec.value, "refs": [rec.rid]}
            return mount([r for _s, r in dated[:4]], [comp],
                         min(0.9, 0.3 + dated[0][0] / 10),
                         "dated records")
        return mount([], (), 0.0, "no dated record")

    top = _top_records(store, wanted)
    if top:
        return mount([r for _s, r in top], (), min(0.8, 0.3 + top[0][0] / 10),
                     "ranked records")
    return mount([], (), 0.0, "no record matched")


# ------------------------------------------------------------------- replay

def cache_dir():
    return (os.environ.get(CACHE_ENV)
            or os.path.join(tempfile.gettempdir(), "rebar-latent-cache"))


def save_mount(mount, directory=None):
    """Write the exact mount bytes; return the path (atomic replace)."""
    directory = directory or cache_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "%s.json" % mount.mount_id())
    if path in _SAVED:
        return path
    # An existing file is only a hit when its bytes still hash to the id:
    # trusting the name alone would keep a corrupted cache forever, and a
    # later replay would refuse it after the caller believed it was saved.
    try:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
    except OSError:
        raw = None
    if raw is not None and _sha(raw)[:16] == mount.mount_id():
        _SAVED.add(path)
        return path
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(mount.canonical())
    os.replace(tmp, path)
    _SAVED.add(path)
    return path


_SAVED = set()


def replay(mount_id, directory=None):
    """The exact mount saved under ``mount_id``, or ``content_changed``.

    The id is the hash of the bytes, so a hit is proof that the mounted
    state can be reconstructed exactly; a corrupted or edited file is
    refused rather than half-read.
    """
    directory = directory or cache_dir()
    path = os.path.join(directory, "%s.json" % mount_id)
    try:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
    except OSError:
        return {"error": "not_found", "mount_id": mount_id, "path": path}
    if _sha(raw)[:16] != mount_id:
        return {"error": "content_changed", "mount_id": mount_id,
                "path": path}
    return json.loads(raw)


# ---------------------------------------------------------------- opt-in use

def modes():
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in ("", "0", "off", "none", "false"):
        return set()
    if raw in ("1", "on", "all", "true", "yes"):
        return {"mount", "answer"}
    return {p for p in re.split(r"[,\s]+", raw) if p}


def enabled(mode=None):
    got = modes()
    return bool(got) if mode is None else mode in got


def direct_ops():
    """The ops allowed to answer directly (REBAR_LATENT_DIRECT_OPS)."""
    raw = (os.environ.get(DIRECT_OPS_ENV) or "").strip().lower()
    if not raw:
        return frozenset(DIRECT_OPS)
    if raw in ("0", "off", "none", "false"):
        return frozenset()
    return frozenset(p for p in re.split(r"[,\s]+", raw) if p)


def min_direct_conf():
    """The direct-answer confidence floor (REBAR_LATENT_MIN_CONF)."""
    raw = (os.environ.get(MIN_CONF_ENV) or "").strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return MIN_DIRECT_CONF


def direct_answer(mount):
    """The typed value ``mount`` may answer with, or None to fall back.

    A mount that does not clear every bar returns None and the ordinary
    answer path runs unchanged: an uncertain mount is context, never a
    short-circuit.  The value is a string so a caller can compare it with
    the answer layer's own rendering without knowing the op.
    """
    if mount is None or not mount.computed:
        return None
    if mount.call.op not in direct_ops():
        return None
    if mount.confidence < min_direct_conf():
        return None
    value = str(mount.computed[0].get("value") or "").strip()
    return value or None


def as_of():
    """The question's date, from the deployment knob the harness sets."""
    return _parse_date(os.environ.get("REBAR_BASE_DATE") or "") or ""


def depth_level():
    """The requested depth tier, or '' when the split is off.

    ``REBAR_LATENT_DEPTH`` accepts a level name (``exact``/``typed``/
    ``summary``) or a number: 0/off, 1 (the default split), 2 (exact).
    """
    if _depth is None:
        return ""
    raw = (os.environ.get(DEPTH_ENV) or "").strip()
    if not raw:
        return ""
    return _depth._norm_level(raw)


def mount_for_question(store, question, as_of_date=None):
    """Parse, execute, persist and return one mount (None without a store)."""
    if store is None or not question:
        return None
    call = parse_call(question, as_of_date if as_of_date is not None
                      else as_of())
    mount = execute(store, call)
    level = depth_level()
    if level:
        mount.depth = _depth.DepthState.build(mount.records, level)
    try:
        save_mount(mount)
    except OSError:
        pass
    return mount
