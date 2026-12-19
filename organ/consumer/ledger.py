"""EvidenceLedger: a structured event/state sidecar over the ingested archive.

Retrieval answers a question by finding a window that shares words with it.
A question about a history ("how many weddings did I attend", "what is my
phone number now", "how long between the move and the new job") is not one
window: its evidence is a set of statements spread over sessions, each with
a date, a speaker and a value, and the answer is a computation over them.
Asking the text reader to do that computation means re-parsing the archive
on every question, and the parse is lost the moment the archive grows.

This module is the parse: at ingest, every document is read once into
ledger entries - a typed statement with the fields a memory question needs
(who said it, when, about what, which value, in which unit, positive or
negated, since when, replacing what, and where the evidence is). Entries
are kept per document, so a sequential ingest replaces one document's
entries instead of duplicating them, and the whole sidecar travels with
the consumer context as ``ctx["ledger"]``.

Beside the entries the ledger keeps a CLAIM LOG: the same documents read by
the general claim extractor (``claim_rules``) into claims carrying their
sentence, character span, extractor, rule id and modality. The log is what
``evidence`` renders back into the reader's evidence channel, so a fact the
retrieval window missed can still reach the reader as the sentence it was
said in. It is kept per document under the same replacement rule as the
entries, and a document that the claim extractor cannot read leaves the
entries (and the previous log) untouched rather than failing the ingest.

Query operations are the computation the question needs, not a search:
``lookup`` (entries about a subject), ``filter_date`` (a time window),
``count``/``sum`` (aggregation), ``latest``/``earliest`` (current state and
its history), ``order`` (which came first) and ``interval`` (how long
between two events).

General mechanisms only: the extraction rules are English statement
shapes and the English calendar, the query side is stem matching against
the question's own words. Nothing here knows a benchmark, a question id or
an answer text; the archive is the only input.
"""
import datetime
import hashlib
import os
import re

try:
    from . import consumer_calendar as CAL
    from .claims import Claim, resolve_stream, stems as claim_stems
    from .consumer_text import token_stem
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from claims import Claim, resolve_stream, stems as claim_stems
    from consumer_text import token_stem

try:
    from . import claim_rules
except ImportError:  # loaded flat
    import claim_rules

# The entry shape. Every field is present on every entry (empty string / 0
# when the document did not say), so a consumer can read one field without
# asking whether this entry happens to carry it.
FIELDS = ("event_id", "session_id", "turn_index", "date", "speaker",
          "kind", "subject", "predicate", "value", "unit", "polarity",
          "valid_from", "supersedes", "evidence_span", "confidence")

KINDS = ("event", "state", "count", "sum", "preference", "attribute",
         "temporal")

# A statement is only remembered when it says something: a subject of one
# or two letters, or a value that is only a question mark, is noise that
# would outvote a real entry in a count.
_MIN_WORDS = 1
_MAX_SUBJECT = 64
_MAX_VALUE = 120
# A ledger is a sidecar for readable text. A document past this cap is an
# archive payload (a scanned book, a data dump), not a conversation, and
# parsing it sentence by sentence would cost more than it can ever answer.
MAX_DOC_BYTES = 4 << 20

# A claim log is a sidecar for readable text too. A document long enough to
# produce this many claims keeps the first ones: the cap bounds the ingest
# cost of one huge file without changing the entries, and the first claims are
# the document's own order.
MAX_CLAIMS_PER_DOC = 4000

_ISO = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_HEAD_DATE = re.compile(
    r"\(?\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[^)\n]*)\)?")
_SESSION = re.compile(r"^#\s+(.+?)\s*-\s*(.+?)\s*$", re.M)
_TURN = re.compile(r"^##\s+(?:\d+\s+)?([A-Za-z]+)\s*\((.*)\)\s*$", re.M)

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
              "fifteen": 15, "sixteen": 16, "seventeen": 17,
              "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
              "forty": 40, "fifty": 50, "hundred": 100, "a couple": 2,
              "a few": 3, "several": 4, "a dozen": 12}
_NUMWORD = "|".join(sorted((re.escape(w) for w in _NUM_WORDS), key=len,
                           reverse=True))
_NUM = r"(?:\d[\d,]*(?:\.\d+)?|%s)" % _NUMWORD
_MONEY = r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:dollars?|bucks|usd)"
_DUR_UNIT = (r"(?:seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|"
             r"years?)")
_DUR = r"(%s)\s*(%s)" % (_NUM, _DUR_UNIT)

# The unit a duration is stored in: one base per dimension, so a sum over
# "2 weeks" and "3 days" is 17 days rather than 5 of something.
_DAYS = {"second": 1 / 86400, "minute": 1 / 1440, "min": 1 / 1440,
         "hour": 1 / 24, "hr": 1 / 24, "day": 1, "week": 7,
         "month": 30, "year": 365}


def _num(raw):
    """A number the text wrote, as a float (None when it is not one)."""
    if raw is None:
        return None
    s = str(raw).strip().lower().replace(",", "")
    if s in _NUM_WORDS:
        return float(_NUM_WORDS[s])
    try:
        return float(s)
    except ValueError:
        return None


def _unit_base(unit):
    u = (unit or "").lower().rstrip("s")
    return _DAYS.get(u)


def _iso(date):
    """(y, m, d) tuple, ISO string or regex match -> 'YYYY-MM-DD' or ''."""
    if not date:
        return ""
    if isinstance(date, str):
        m = _ISO.search(date)
        return _iso(m) if m else ""
    try:
        groups = date.groups() if hasattr(date, "groups") else date[:3]
        return "%04d-%02d-%02d" % tuple(int(x) for x in groups[:3])
    except (TypeError, ValueError, IndexError):
        return ""


def _tuple(iso):
    m = _ISO.search(iso or "")
    return tuple(int(x) for x in m.groups()) if m else None


def _clean(text, limit):
    s = " ".join(str(text or "").split())
    s = s.strip(" .,;:!?-\u2013\u2014\"'")
    return s[:limit]


def _stems(text):
    return {token_stem(w) for w in re.findall(r"[a-z0-9']+", str(text).lower())
            if len(w) > 1}


# Question words and closed-class filler share no content with a statement:
# counting them as overlap would make every sentence evidence for every
# question and the ranking meaningless.
_QSTOP = set("""
the a an and or but if then of to in on at for with from by as is are was
were be been am do does did have has had i my me we our you your it its this
that these those what when where who which how why not no so just also about
can could would should will may might there here much many any some
""".split())
_QSTOP_STEMS = {token_stem(w) for w in _QSTOP}


def _claim_terms(text):
    return {s for s in claim_stems(text) if s not in _QSTOP_STEMS}


def entry_date(entry):
    """The (y, m, d) an entry became valid, or None when it is undated.

    Public because every consumer ordering (latest, first, between) needs the
    same reading, and a second implementation of "which date counts" would be
    a second answer to the same question.
    """
    return _tuple((entry or {}).get("valid_from") or (entry or {}).get("date"))


# ------------------------------------------------------------------ entries

def make_entry(kind, subject, predicate, value, *, doc_id="", session_id="",
               turn_index=0, date="", speaker="", unit="", polarity=1,
               valid_from="", evidence_span=None, confidence=0.5, seq=0):
    """One ledger entry with every field set.

    ``event_id`` is derived from what the entry says, not from its position
    in a list: rebuilding the same document yields the same ids, so a
    ``supersedes`` link survives a re-ingest and a test can address an entry
    by name.
    """
    kind = kind if kind in KINDS else "event"
    subject = _clean(subject, _MAX_SUBJECT).lower()
    predicate = _clean(predicate, 40).lower()
    value = _clean(value, _MAX_VALUE)
    digest = hashlib.sha1(("|".join((doc_id, str(turn_index), kind, subject,
                                    predicate, value, unit, str(seq))))
                          .encode("utf-8")).hexdigest()[:16]
    return {
        "event_id": "e" + digest,
        "session_id": session_id,
        "turn_index": int(turn_index),
        "date": _iso(date),
        "speaker": speaker or "",
        "kind": kind,
        "subject": subject,
        "predicate": predicate,
        "value": value,
        "unit": unit or "",
        "polarity": 1 if polarity >= 0 else -1,
        "valid_from": _iso(valid_from) or _iso(date),
        "supersedes": "",
        "evidence_span": dict(evidence_span or {}),
        "confidence": round(float(confidence), 3),
    }


# ---------------------------------------------------------------- structure

def _paragraphs(text):
    """(offset, paragraph) units: blank-line separated runs of lines."""
    out, start = [], 0
    for m in re.finditer(r"\n\s*\n", text):
        chunk = text[start:m.start()]
        if chunk.strip():
            out.append((start, chunk))
        start = m.end()
    tail = text[start:]
    if tail.strip():
        out.append((start, tail))
    return out


def segments(text, doc_id=""):
    """Read a document as dated, speaker-tagged segments.

    The archive's own transcript shape is understood first (a session
    heading dates the turns under it, a turn heading carries the speaker
    and often its own stamp); a document without headings is read as
    paragraphs with the nearest preceding date as their date. Every
    segment is a dict with session_id/date/speaker/turn_index/text and the
    offset of the text in the document, which is what an entry's evidence
    span points at.
    """
    text = str(text or "")
    turns = list(_TURN.finditer(text))
    sessions = list(_SESSION.finditer(text))
    if turns:
        out = []
        for i, m in enumerate(turns):
            end = turns[i + 1].start() if i + 1 < len(turns) else len(text)
            body_start = m.end()
            body = text[body_start:end]
            # the session this turn belongs to: the last heading above it
            sess, sdate = "", ""
            for s in sessions:
                if s.start() < m.start():
                    sess, sdate = _clean(s.group(1), 80), _clean(s.group(2), 80)
            out.append({
                "session_id": sess or doc_id,
                "date": _iso(_HEAD_DATE.search(m.group(2) or ""))
                        or _iso(_HEAD_DATE.search(sdate or ""))
                        or _iso(sdate),
                "speaker": m.group(1).lower(),
                "turn_index": i,
                "text": body,
                "offset": body_start,
            })
        return out
    # no turn headings: paragraphs, dated by the nearest date line above
    out = []
    date = _iso(_HEAD_DATE.search(text[:600]))
    for i, (off, para) in enumerate(_paragraphs(text)):
        if para.lstrip().startswith("#"):
            date = _iso(_HEAD_DATE.search(para)) or date
        out.append({"session_id": doc_id, "date": date, "speaker": "",
                    "turn_index": i, "text": para, "offset": off})
    return out


# ---------------------------------------------------------------- sentences

_ABBREV = re.compile(
    r"\b(?:mr|mrs|ms|dr|st|vs|etc|e\.g|i\.e|no|inc|ltd|jr|sr|approx|"
    r"fig|al|ca|cf)\.$", re.I)


def sentences(text):
    """Sentence units: split on terminal stops, keep list lines whole."""
    out = []
    for line in str(text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        if re.match(r"^(?:[-*+]\s|\d+[.)]\s|\|)", line):
            out.append(line)
            continue
        start = 0
        for m in re.finditer(r"(?<=[.!?])\s+", line):
            piece = line[start:m.start()]
            if _ABBREV.search(piece):
                continue
            out.append(piece)
            start = m.end()
        if line[start:].strip():
            out.append(line[start:])
    return [s for s in out if len(s.strip()) > 1]


# ------------------------------------------------------------------- rules
#
# Each rule is (pattern, builder). A builder receives (match, sentence,
# seg) and returns a partial entry dict or None. The patterns are English
# statement shapes; the value validation lives in make_entry and in the
# per-rule builders, not in a table of known answers.

_NEG = re.compile(r"\b(?:not|never|no longer|n't|without|gave up|stopped)\b",
                  re.I)
# A counterfactual is not a statement about the world ("if I had stayed in
# Boston, ..."). Plans and wants ARE recorded ("I'm planning to stay in
# Oahu"), because a memory question can ask about them and a later turn
# supersedes them like any other state.
_HYPOTHETICAL = re.compile(
    r"\b(?:if|would|could|might|suppose|imagine|otherwise|in case|"
    r"wish i|should have|might have|could have|would have)\b", re.I)

_ATTR = re.compile(
    r"\bmy ([a-z][a-z0-9' -]{1,40}?) (is|are|was|were|has|have|had|"
    r"has been|had been|changed to|became|now is|is now) "
    r"([^.;!?]{1,80})", re.I)
_YOUR = re.compile(
    r"\byour ([a-z][a-z0-9' -]{1,40}?) (is|are|was|were|has|have|had) "
    r"([^.;!?]{1,80})", re.I)
_IAM = re.compile(r"\bi(?:'m| am) (?:a|an) ([a-z][a-z '-]{2,40})", re.I)
_LIVE = re.compile(r"\bi live (?:in|at) ([^.,;!?]{2,60})", re.I)
_WORK = re.compile(r"\bi (?:work|working) (?:at|for) ([^.,;!?]{2,60})", re.I)
_ALLERGY = re.compile(r"\bi(?:'m| am) allergic to ([^.,;!?]{2,60})", re.I)
_MOVED = re.compile(r"\bi (?:moved|relocated|switched|changed) to "
                    r"([^.,;!?]{2,60})", re.I)
_POSSESS = re.compile(
    r"\bi (?:now |currently |also |still |no longer )?"
    r"(?:have|own|got|adopted|bought|purchased|acquired) "
    r"(?:(\d[\d,]*|%s) )?([a-z][a-z0-9' -]{2,40}?)"
    r"(?: (?:named|called) ([a-z][a-z0-9' -]{1,30}))?(?=[.,;!?]|$|\s(?:and|but|"
    r"which|that|so|because)\b)" % _NUMWORD, re.I)
_START = re.compile(r"\bi (started|began|stopped|quit|gave up|finished|"
                    r"completed) ([^.,;!?]{2,70})", re.I)
_PREF = re.compile(
    r"\bi (?:really |absolutely |also |just )?(like|love|prefer|enjoy|hate|"
    r"dislike|avoid) ([^.,;!?]{2,70})", re.I)
_INTO = re.compile(r"\bi(?:'m| am) (?:really |also |so |very )?(?:into|fond of) "
                   r"([^.,;!?]{2,70})", re.I)
_RATHER = re.compile(r"\bi(?:'d| would) rather ([^.,;!?]{2,70})", re.I)
_RECO = re.compile(r"\b(?:recommend(?:ed|ing)?|suggest(?:ed|ing)?) "
                   r"(?:the |a |an )?([^.;!?]{2,60})", re.I)
_FAN = re.compile(r"\bi(?:'m| am) (?:a )?(?:big |huge )?fan of "
                  r"([^.,;!?]{2,60})", re.I)
_MONEY_VERB = re.compile(
    r"\b(?:bought|purchased|ordered|got|paid(?: for)?|spent) "
    r"(?P<obj>[^.;!?$]{2,70}?)(?: for| on)? (?:\$\s?(?P<amt>\d[\d,]*(?:\.\d+)?)"
    r"|(?P<amt2>\d[\d,]*(?:\.\d+)?)\s*(?:dollars?|bucks|usd))", re.I)
_COST = re.compile(
    r"(?P<obj>[a-z][a-z0-9' -]{2,50}?) (?:cost|costs|costing)(?: me)? "
    r"(?:\$\s?)?(?P<amt>\d[\d,]*(?:\.\d+)?)\b", re.I)
_ACT_NUM = re.compile(
    r"\bi (read|watched|ran|walked|drove|studied|practiced|attended|visited|"
    r"completed|wrote|cooked|baked|played|finished|saw) "
    r"(%s) ([a-z][a-z '-]{1,30})" % _NUM, re.I)
_SPEND_TIME = re.compile(
    r"\bi (?:spent|took|used) (%s) (%s)(?: (?:on|in|doing|at|for|with))? "
    r"([^.,;!?]{0,60})" % (_NUM, _DUR_UNIT), re.I)
_FOR_TIME = re.compile(r"\bfor (%s) (%s)" % (_NUM, _DUR_UNIT), re.I)
_COUNTED = re.compile(r"\b(%s) (pages?|episodes?|chapters?|books?|movies?|"
                      r"songs?|miles?|km|hours?|minutes?)" % _NUM, re.I)


def _pol(sent, pos):
    """Polarity of the clause the match at ``pos`` belongs to.

    The window stops at the previous clause break: "I no longer have 3 cats,
    now I have 2" states a negation and then a positive, and a sentence-wide
    read would mark both negative.
    """
    window = sent[max(0, pos - 48):pos]
    window = re.split(r"[,;:]|\b(?:but|and|now|so|though|however)\b", window)[-1]
    return -1 if _NEG.search(window) else 1


def _value_ok(value):
    v = _clean(value, _MAX_VALUE)
    if not v or len(v.split()) < _MIN_WORDS:
        return ""
    if v.endswith("?") or re.match(r"^(?:if|whether|that|which|who|what)\b",
                                   v, re.I):
        return ""
    return v


_SUBJ_TAIL = re.compile(r"\s+(?:and|but|so|because|which|that|who|while)\b.*$",
                       re.I)


def _subj(text):
    """A subject phrase: no trailing clause, no leading possessive filler.

    "my niece's birthday party and it was a huge hit" states an attribute of
    the party, not of "the party and it": letting the conjunction into the
    subject would attach the rest of the sentence to the wrong entity and a
    later matching entry would answer with the tail clause.
    """
    s = _clean(text, _MAX_SUBJECT).lower()
    s = _SUBJ_TAIL.sub("", s)
    return s.strip(" ,;:-")


def _b_attr(m, sent, seg):
    subj, verb, val = _subj(m.group(1)), m.group(2), _value_ok(m.group(3))
    if not val or not subj:
        return None
    return dict(kind="attribute", subject=subj, predicate=verb, value=val,
                confidence=0.9)


def _b_iam(m, sent, seg):
    val = _value_ok(m.group(1))
    return val and dict(kind="attribute", subject="i", predicate="is a",
                        value=val, confidence=0.7)


def _b_live(m, sent, seg):
    val = _value_ok(m.group(1))
    return val and dict(kind="attribute", subject="home", predicate="live in",
                        value=val, confidence=0.8)


def _b_work(m, sent, seg):
    val = _value_ok(m.group(1))
    return val and dict(kind="attribute", subject="work", predicate="work at",
                        value=val, confidence=0.8)


def _b_allergy(m, sent, seg):
    val = _value_ok(m.group(1))
    return val and dict(kind="attribute", subject="allergy",
                        predicate="allergic to", value=val, confidence=0.85)


def _b_moved(m, sent, seg):
    val = _value_ok(m.group(1))
    return val and dict(kind="state", subject="home", predicate="moved to",
                        value=val, confidence=0.75)


_ABSTRACT = set(
    "question idea feeling problem doubt clue sense point chance reason "
    "moment time while lot bit thing way plan dream goal option choice "
    "opinion thought memory surprise break look try seat spot second "
    "minute hour day week month year".split())


def _b_possess(m, sent, seg):
    n_raw, noun, name = m.group(1), m.group(2), m.group(3)
    noun = _clean(noun, 40)
    head = noun.split()[-1].lower() if noun else ""
    if not noun or head in _ABSTRACT:
        return None
    if name:
        return dict(kind="attribute", subject=noun, predicate="named",
                    value=_clean(name, 40), confidence=0.8)
    if n_raw:
        return dict(kind="state", subject=noun, predicate="have",
                    value=str(n_raw), unit="count", confidence=0.75)
    return dict(kind="state", subject=noun, predicate="have", value="yes",
                confidence=0.5)


def _b_start(m, sent, seg):
    verb, what = m.group(1).lower(), _value_ok(m.group(2))
    if not what:
        return None
    pol = -1 if verb in ("stopped", "quit", "gave up") else 1
    return dict(kind="state", subject=what, predicate=verb, value="",
                polarity=pol, confidence=0.7)


def _b_pref(m, sent, seg):
    verb, what = m.group(1).lower(), _value_ok(m.group(2))
    if not what:
        return None
    pol = -1 if verb in ("hate", "dislike", "avoid") else 1
    return dict(kind="preference", subject=what, predicate=verb, value=verb,
                polarity=pol, confidence=0.8)


def _b_your(m, sent, seg):
    subj, verb, val = _subj(m.group(1)), m.group(2), _value_ok(m.group(3))
    if not val or not subj:
        return None
    # the assistant restating the person's fact is a second source, never
    # the person's own new value: lower confidence, and supersession skips
    # assistant turns for exactly this reason.
    return dict(kind="attribute", subject=subj, predicate=verb, value=val,
                confidence=0.55 if seg["speaker"] == "assistant" else 0.6)


def _b_pref_into(m, sent, seg):
    what = _value_ok(m.group(1))
    return what and dict(kind="preference", subject=what, predicate="into",
                         value="into", confidence=0.7)


def _b_rather(m, sent, seg):
    what = _value_ok(m.group(1))
    return what and dict(kind="preference", subject=what, predicate="rather",
                         value="rather", confidence=0.7)


def _b_reco(m, sent, seg):
    what = _value_ok(m.group(1))
    if not what:
        return None
    return dict(kind="event", subject=what, predicate="recommended",
                value=what, confidence=0.5)



def _b_fan(m, sent, seg):
    what = _value_ok(m.group(1))
    return what and dict(kind="preference", subject=what, predicate="fan of",
                         value="fan of", confidence=0.7)


def _money(m):
    amt = m.group("amt") or m.group("amt2")
    return _num(amt)


def _b_money(m, sent, seg):
    amt = _money(m)
    if amt is None:
        return None
    obj = _clean(m.group("obj"), 60)
    obj = re.sub(r"^(?:a|an|the|some|my|our)\s+", "", obj, flags=re.I)
    return dict(kind="sum", subject=obj or "purchase", predicate="paid",
                value="%g" % amt, unit="dollars", confidence=0.8)


def _b_cost(m, sent, seg):
    amt = _num(m.group("amt"))
    obj = _clean(m.group("obj"), 60)
    if amt is None or not obj:
        return None
    return dict(kind="sum", subject=obj, predicate="cost",
                value="%g" % amt, unit="dollars", confidence=0.75)


def _b_act(m, sent, seg):
    verb, n_raw, unit = m.group(1), m.group(2), m.group(3)
    n = _num(n_raw)
    if n is None:
        return None
    return dict(kind="count", subject=unit, predicate=verb.lower(),
                value="%g" % n, unit="count", confidence=0.7)


def _b_spend_time(m, sent, seg):
    n, unit, what = _num(m.group(1)), m.group(2), _clean(m.group(3), 60)
    if n is None:
        return None
    return dict(kind="sum", subject=what or "time", predicate="spent",
                value="%g" % n, unit=unit.lower(), confidence=0.7)


def _b_for_time(m, sent, seg):
    n, unit = _num(m.group(1)), m.group(2)
    if n is None:
        return None
    return dict(kind="sum", subject="time", predicate="for",
                value="%g" % n, unit=unit.lower(), confidence=0.45)


def _b_counted(m, sent, seg):
    n, unit = _num(m.group(1)), m.group(2)
    if n is None:
        return None
    return dict(kind="count", subject=unit, predicate="counted",
                value="%g" % n, unit="count", confidence=0.65)


_FIRST = re.compile(
    r"\bi(?:'ve|'m|'d|'ll|\s+have|\s+had|\s+was|\s+am)?"
    r"(?:\s+(?:now|currently|also|still|just|recently|actually|finally|"
    r"then|already|usually|probably|maybe|really|honestly|definitely))?"
    r"\s+([a-z]+)\b", re.I)
# A verb that states no event (a thought, a wish, a copula, an auxiliary).
_EVENT_SKIP = set(
    "think thought guess mean wonder know remember hope want wanted need "
    "needed would could should can will just also really actually recently "
    "finally then still already usually probably maybe have had has was "
    "were am is are be been being do did does don't didn't not never seem "
    "seems seemed feel feels felt look looks looked".split())
_OBJ_CUT = re.compile(
    r"\s+(?:on|in|at|from|for|with|about|of|and|but|because|when|while|"
    r"during|last|this|next|yesterday|today|tomorrow|after|before|since)\b.*$",
    re.I)
_LEAD_OBJ = re.compile(r"^(?:to|a|an|the|my|your|our|his|her|their|some|any|"
                      r"another|this|that|these|those|up|out|back|over|"
                      r"around|through|down|into|it|them)\s+", re.I)


def _head_obj(text):
    """The head noun phrase of an event object: "wedding of a friend on
    February 11" is the wedding, not the friend or the date."""
    s = " ".join(str(text or "").split()).strip(" .,;:!?\"'()")
    prev = None
    while prev != s:
        prev = s
        s = _LEAD_OBJ.sub("", s)
    s = _OBJ_CUT.sub("", s).strip(" .,;:!?\"'()")
    return s


def _b_event(m, sent, seg):
    verb = m.group(1).lower()
    if verb in _EVENT_SKIP or len(verb) < 2:
        return None
    obj = _head_obj(sent[m.end():])
    if len(obj) < 3 or len(obj.split()) > 12:
        return None
    return dict(kind="event", subject=obj, predicate=verb, value="",
                confidence=0.4)


_RULES = (
    (_FIRST, _b_event),
    (_ATTR, _b_attr),
    (_YOUR, _b_your),
    (_IAM, _b_iam),
    (_LIVE, _b_live),
    (_WORK, _b_work),
    (_ALLERGY, _b_allergy),
    (_MOVED, _b_moved),
    (_POSSESS, _b_possess),
    (_START, _b_start),
    (_PREF, _b_pref),
    (_INTO, _b_pref_into),
    (_RATHER, _b_rather),
    (_FAN, _b_fan),
    (_RECO, _b_reco),
    (_MONEY_VERB, _b_money),
    (_COST, _b_cost),
    (_ACT_NUM, _b_act),
    (_SPEND_TIME, _b_spend_time),
    (_FOR_TIME, _b_for_time),
    (_COUNTED, _b_counted),
)

_PREP_TAIL = re.compile(
    r"\b(?:on|in|at|by|since|from|during|after|before|around|until|"
    r"through|near|over)\s*$", re.I)
_LEAD = re.compile(r"^(?:i|we|and|but|so|then|also|actually|finally|"
                   r"yesterday|today|last|this|next)\s+", re.I)


def _event_phrase(sent, m):
    """The event a date mention dates: the clause it sits in, no date."""
    before = sent[:m["start"]].strip()
    after = sent[m["end"]:].strip()
    phrase = before if len(before.split()) >= 2 else after
    phrase = _LEAD.sub("", phrase.strip(" ,;:-"))
    phrase = _PREP_TAIL.sub("", phrase).strip(" ,;:-")
    return _clean(phrase, _MAX_SUBJECT)


def _extract_sentence(sent, seg, doc_id, seq):
    """Entries for one sentence, with the date its mention resolves to."""
    out = []
    ref = _tuple(seg["date"]) or CAL.today()
    mentions = CAL.mentions(sent, ref) if ref else []
    for pat, build in _RULES:
        for m in pat.finditer(sent):
            part = build(m, sent, seg)
            if not part:
                continue
            seq += 1
            valid = ""
            if mentions:
                near = min(mentions, key=lambda x: abs(x["start"] - m.start()))
                valid = _iso(near["date"])
            if "polarity" not in part and _pol(sent, m.end()) < 0:
                part = dict(part, polarity=-1)
            out.append(make_entry(
                doc_id=doc_id, session_id=seg["session_id"],
                turn_index=seg["turn_index"], date=seg["date"],
                speaker=seg["speaker"], valid_from=valid or seg["date"],
                evidence_span={"doc_id": doc_id,
                               "start": seg["offset"] + m.start(),
                               "end": seg["offset"] + m.end(),
                               "text": _clean(sent, 200)},
                seq=seq, **part))
    # temporal entries: a sentence that dates an event contributes the
    # event's own date, independent of whether a value rule matched
    if mentions:
        for mm in mentions[:2]:
            phrase = _event_phrase(sent, mm)
            if not phrase:
                continue
            seq += 1
            out.append(make_entry(
                "temporal", phrase, "on", _iso(mm["date"]), doc_id=doc_id,
                session_id=seg["session_id"], turn_index=seg["turn_index"],
                date=seg["date"], speaker=seg["speaker"],
                valid_from=_iso(mm["date"]),
                evidence_span={"doc_id": doc_id,
                               "start": seg["offset"] + mm["start"],
                               "end": seg["offset"] + mm["end"],
                               "text": _clean(sent, 200)},
                confidence=0.65, seq=seq))
    return out


def extract_entries(text, doc_id=""):
    """Every ledger entry a document states, in document order."""
    out = []
    for seg in segments(text, doc_id):
        if _HYPOTHETICAL.search(seg["text"]) and not seg["speaker"]:
            continue
        for sent in sentences(seg["text"]):
            if _HYPOTHETICAL.search(sent):
                continue
            if len(sent.split()) < 3:
                continue
            out.extend(_extract_sentence(sent, seg, doc_id, len(out)))
    return out


# ---------------------------------------------------------------- claims

def extract_claims(text, doc_id=""):
    """The general extractor's claims for one document, with doc provenance.

    The claim offsets are relative to a turn, the ledger's to the whole
    document: they are shifted here once, so an evidence render can point
    back at the bytes it quotes. A document the extractor cannot read
    contributes no claims - the entries above are already the fallback, and
    a sidecar must never fail an ingest.
    """
    out = []
    try:
        for seg in segments(text, doc_id):
            if len(out) >= MAX_CLAIMS_PER_DOC:
                break
            got = claim_rules.extract_claims(
                seg["text"], session_id=seg["session_id"],
                session_date=seg["date"] or "", turn=seg["turn_index"],
                speaker=seg["speaker"])
            for c in got:
                if c.span_start is not None:
                    c.span_start += seg["offset"]
                if c.span_end is not None:
                    c.span_end += seg["offset"]
                c.attrs["doc_id"] = doc_id
                out.append(c)
    except Exception:
        return out
    return out[:MAX_CLAIMS_PER_DOC]


# ------------------------------------------------------------------- index

def validity_enabled():
    """REBAR_VALIDITY gates the Rust bi-temporal claim log during rollout."""
    return os.environ.get("REBAR_VALIDITY", "").strip().lower() in (
        "1", "true", "yes", "on")


def day_ordinal(iso):
    """ISO day -> days since 1970-01-01 (the Rust ledger's Ts), or None."""
    if not iso:
        return None
    try:
        d = datetime.date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None
    return (d - datetime.date(1970, 1, 1)).days


def operand_text(op):
    """An operand from a plan arg (dict) or a bare string."""
    if isinstance(op, dict):
        for k in ("entity", "query", "text", "value", "subject"):
            if op.get(k):
                return str(op[k])
        return str(op)
    return str(op or "")


class LedgerIndex:
    """The sidecar attached to a consumer context as ``ctx["ledger"]``.

    Entries are held per document: ``add_document`` replaces exactly that
    document's entries, which is what a sequential ingest needs - the
    archive is persistent, so the second ingest must not duplicate the
    first document nor forget it. Supersession links are rebuilt after
    every change over the whole set, because an update can arrive in a
    later document than the statement it replaces.
    """

    def __init__(self, entries=None, claims=None):
        self._by_doc = {}
        self._claims_by_doc = {}
        self.entries = []
        self.claims = []
        for e in entries or []:
            self._by_doc.setdefault(e.get("evidence_span", {}).get(
                "doc_id", ""), []).append(e)
        for c in claims or []:
            self._claims_by_doc.setdefault(
                (c.attrs or {}).get("doc_id", ""), []).append(c)
        self.reindex()

    # -- construction --------------------------------------------------
    @classmethod
    def from_dict(cls, data):
        """Rebuild from ``to_dict`` (a context may cross as plain data)."""
        if isinstance(data, LedgerIndex):
            return data
        if isinstance(data, dict):
            claims = []
            for row in data.get("claims") or []:
                try:
                    claims.append(Claim(**row))
                except TypeError:
                    continue  # a row from a newer schema is skipped, not fatal
            return cls(data.get("entries") or [], claims)
        return cls()

    def to_dict(self):
        return {"version": 2, "entries": self.entries,
                "claims": [c.__dict__ for c in self.claims]}

    def add_document(self, doc_id, text):
        """Extract one document's entries, replacing its previous ones."""
        return self.add_documents([(doc_id, text)])

    def add_documents(self, items):
        """Extract several documents at once, reindexing once.

        A folder ingest reads many files in one call; rebuilding the
        supersession links per file would make the sidecar quadratic in
        the number of documents for no gain, since only the final set is
        ever queried.
        """
        out = []
        for doc_id, text in items:
            doc_id = doc_id or ""
            if len(str(text)) > MAX_DOC_BYTES:
                # A sidecar is for readable text; a document past the cap
                # keeps whatever it had rather than being half-read.
                continue
            self._by_doc[doc_id] = extract_entries(text, doc_id)
            self._claims_by_doc[doc_id] = extract_claims(text, doc_id)
            out.extend(self._by_doc[doc_id])
        self.reindex()
        self._resolve_aliases()
        return out

    def merge(self, other):
        """Take over another ledger's documents (a sequential ingest)."""
        other = LedgerIndex.from_dict(other)
        for doc_id, entries in other._by_doc.items():
            self._by_doc[doc_id] = entries
        for doc_id, claims in other._claims_by_doc.items():
            self._claims_by_doc[doc_id] = claims
        self.reindex()
        self._resolve_aliases()
        return self

    def reindex(self):
        self.entries = [e for doc in sorted(self._by_doc)
                        for e in self._by_doc[doc]]
        # Materialize the per-entry stems and the stem -> entry inverted
        # index ONCE per change. `_matches` used to re-stem every entry's
        # subject/predicate/value on every lookup: 20.9 ms per query on 300
        # docs, against 0.047 ms when the stems are precomputed (measured).
        self._stem_cache = {}
        self._inverted = {}
        for i, e in enumerate(self.entries):
            subj = _stems(e["subject"])
            pred = _stems(e["predicate"])
            hay = _stems(" ".join((e["subject"], e["predicate"],
                                   str(e["value"]), e["unit"])))
            self._stem_cache[id(e)] = (subj, pred, hay)
            for st in hay:
                self._inverted.setdefault(st, set()).add(i)
        self.claims = [c for doc in sorted(self._claims_by_doc)
                       for c in self._claims_by_doc[doc]]
        self._supersede()
        self._by_id = {e["event_id"]: e for e in self.entries}

    def _cached(self, e):
        """(subject, predicate, hay) stems, computed on demand for an entry
        that did not come through reindex."""
        got = getattr(self, "_stem_cache", {}).get(id(e))
        if got is None:
            got = (_stems(e["subject"]), _stems(e["predicate"]),
                   _stems(" ".join((e["subject"], e["predicate"],
                                    str(e["value"]), e["unit"]))))
            if not hasattr(self, "_stem_cache"):
                self._stem_cache = {}
            self._stem_cache[id(e)] = got
        return got

    # -- aliases -------------------------------------------------------
    def _resolve_aliases(self):
        """One conversation-level alias pass over the whole claim log.

        Extraction runs per turn, so "my sister", "Anna" and "she" are three
        surfaces without this pass. It is redone over the merged log after
        every ingest (an alias can be introduced by a later document), and it
        is idempotent: a resolved claim keeps its first surface in
        ``attrs["entity_raw"]`` and is reset to it before each pass.
        """
        for c in self.claims:
            raw = (c.attrs or {}).get("entity_raw")
            if raw:
                c.entity = raw
        resolve_stream(self.claims)
        for c in self.claims:
            if c.attrs.get("alias_from"):
                c.attrs.setdefault("entity_raw", c.attrs["alias_from"])

    def __len__(self):
        return len(self.entries)

    def __bool__(self):
        return bool(self.entries)

    # -- supersession --------------------------------------------------
    def _supersede(self):
        """Link each state statement to the older one it replaces.

        Only state-shaped kinds chain (an attribute, a preference, a
        possession count): two purchases of the same thing are two events,
        not an update. Entries from an assistant turn are not chain members
        - a restatement is evidence, not the person's new value - and an
        undated entry cannot be placed, so it never supersedes.

        Subjects are matched by their content stems rather than by exact
        string: a person restates "my personal best time for the 5K" as
        "my 5K personal best time", and an exact-key chain would keep the
        two as separate histories and answer the previous value with the
        current one. Two subjects are the same statement when one's stem set
        covers most of the other's (Jaccard 0.6), so "favorite color" and
        "favorite food" (sharing only "favorite") stay apart while a
        reworded restatement joins.
        """
        for e in self.entries:
            e["supersedes"] = ""
        groups = {}
        for e in self.entries:
            if e["kind"] not in ("attribute", "state", "preference", "count"):
                continue
            if e["speaker"] not in ("", "user"):
                continue
            groups.setdefault(e["predicate"], []).append(e)
        for predicate, group in groups.items():
            group.sort(key=lambda e: (e["valid_from"] or e["date"] or "9999",
                                      e["turn_index"], e["event_id"]))
            for i, cur in enumerate(group):
                if not cur["valid_from"] and not cur["date"]:
                    continue
                cst = self._cached(cur)[0]
                if not cst:
                    continue
                best, best_sim = None, 0.0
                for prev in group[:i]:
                    if prev["event_id"] == cur["event_id"]:
                        continue
                    pst = self._cached(prev)[0]
                    if not pst:
                        continue
                    sim = len(cst & pst) / float(len(cst | pst))
                    if sim >= 0.6 and sim > best_sim:
                        best, best_sim = prev, sim
                if best is not None:
                    cur["supersedes"] = best["event_id"]

    def chain(self, entry):
        """[oldest ... entry] along the supersedes links."""
        by_id = getattr(self, "_by_id", None)
        if by_id is None:
            by_id = {e["event_id"]: e for e in self.entries}
        out = [entry]
        seen = {entry["event_id"]}
        cur = entry
        while cur.get("supersedes") and cur["supersedes"] not in seen:
            cur = by_id.get(cur["supersedes"])
            if cur is None:
                break
            seen.add(cur["event_id"])
            out.append(cur)
        return list(reversed(out))

    # -- evidence rendering --------------------------------------------
    def evidence(self, query, limit=12):
        """Claims matching the question, as evidence passages for the reader.

        A memory question is answered from a few retrieved windows, and the
        turn that states the answer is often not among them. The claim log
        already holds every turn read once, so this returns the claims that
        share content with the question - the sentence they were said in,
        with the speaker, date and document that produced them - and the
        consumer offers them to the reader as extra turns.

        Matching is the general overlap rule: at least two of the question's
        content stems (one when the question has only one) must occur in the
        claim. A hypothetical is not evidence of anything that happened, so
        it is skipped; a negated or assistant claim is kept, because a
        question can ask what was refused or what the assistant said.
        """
        if not self.claims:
            return []
        want = _claim_terms(query)
        if not want:
            return []
        need = min(2, len(want))
        rows, seen = [], set()
        for i, c in enumerate(self.claims):
            if c.modality == "hypothetical":
                continue
            text = c.sentence or c.text or ""
            if not text.strip() or claim_rules.is_question(text):
                continue
            key = (text.strip().lower(), c.time_start or c.session_date)
            if key in seen:
                continue
            hay = _claim_terms(" ".join(
                str(x) for x in (c.entity, c.predicate, c.value, c.unit, text)
                if x))
            shared = want & hay
            if len(shared) < need:
                continue
            seen.add(key)
            rows.append((len(shared), c.confidence, -i, c))
        rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
        return [{"text": c.sentence or c.text,
                 "doc_id": (c.attrs or {}).get("doc_id", ""),
                 "session_id": c.session_id,
                 "speaker": c.speaker,
                 "date": c.time_start or c.session_date or "",
                 "kind": c.kind,
                 "rule_id": c.rule_id,
                 "confidence": c.confidence,
                 "score": score}
                for score, _conf, _order, c in rows[:limit]]

    # -- bi-temporal validity ------------------------------------------
    def validity_sync(self, rust=None, owner=None):
        """Push the claim log into the archive's bi-temporal validity organ.

        The organ is the durable, owner-scoped claim log served by the Rust
        daemon; it stores valid_from/valid_to plus supersession links so a
        correction made in a later session is still answerable as of an
        earlier date. Returns the number of claims accepted, or None when
        the feature is off or the binary has no validity op - the in-memory
        ledger keeps working either way.
        """
        if not validity_enabled():
            return None
        rust = rust or getattr(self, "validity", None)
        if rust is None:
            return None
        rows = []
        for c in self.claims:
            subj = c.entity or c.predicate or (c.sentence or c.text or "")[:60]
            rel = c.predicate or c.kind
            val = c.value or c.text or ""
            day = c.time_start or c.session_date or ""
            ts = day_ordinal(day)
            if not subj or not val or ts is None:
                continue
            rows.append((c, {"subject": subj, "relation": rel, "value": val,
                             "valid_from": ts, "observed_at": ts,
                             "source": "%s#%s" % ((c.attrs or {}).get("doc_id", ""),
                                                  c.turn),
                             "lang": (c.attrs or {}).get("lang", "")}))
        if not rows:
            return 0
        res = rust.claim_ingest([r for _, r in rows], owner=owner)
        if res is None:
            return None
        ids = {}
        for (c, _), out in zip(rows, res):
            cid = out.get("id") if isinstance(out, dict) else None
            if cid is None:
                continue
            ids[c.id] = cid
            if c.attrs is None:
                c.attrs = {}
            c.attrs["validity_id"] = cid
            if out.get("status") == "conflict":
                c.attrs["validity_conflict"] = True
        self.validity_ids = ids
        return len(ids)

    def validity_scope(self, t=None, rust=None, owner=None):
        """The as-of view at day ``t``: {(subject, relation): slot}.

        A slot is ``{"values", "conflict", "source"}``. From the organ, a
        conflict means two values claim the same instant and the read side
        must not pick one; without the organ the view is computed from the
        claims' own valid-from dates (source "claims"), so callers can tell
        how strong the answer is.
        """
        rust = rust or getattr(self, "validity", None)
        ts = day_ordinal(t) if t else None
        if rust is not None and ts is not None and validity_enabled():
            got = rust.as_of(ts, owner=owner)
            if got is not None:
                scope = {}
                for c in got:
                    slot = scope.setdefault(
                        (c.get("subject"), c.get("relation")),
                        {"values": [], "conflict": False, "source": "organ"})
                    v = c.get("value")
                    if v not in slot["values"]:
                        slot["values"].append(v)
                    slot["conflict"] = len(slot["values"]) > 1
                return scope
        scope = {}
        cut = str(t or "9999")[:10]
        for c in self.claims:
            day = (c.time_start or c.session_date or "")[:10]
            if day and day > cut:
                continue
            key = (c.entity or c.predicate or "", c.predicate or c.kind)
            slot = scope.setdefault(key, {"values": [], "conflict": False,
                                          "source": "claims"})
            v = c.value or c.text or ""
            if v and v not in slot["values"]:
                slot["values"].append(v)
            slot["conflict"] = len(slot["values"]) > 1
        return scope

    def covered_operands(self, operands, t=None, rust=None, owner=None):
        """Which plan operands the memory covers as of ``t``.

        An operand is covered when some as-of key or value shares a content
        stem with it. ``conflict`` lists operands whose value is undetermined
        (two live values): an answer that picks one would be a guess, so the
        caller abstains or asks. Returns indices, not strings, so duplicate
        operands stay distinguishable.
        """
        scope = self.validity_scope(t, rust=rust, owner=owner)
        out = {"covered": [], "uncovered": [], "conflict": [],
               "values": {}, "source": "organ" if any(
                   s["source"] == "organ" for s in scope.values()) else "claims"}
        for i, op in enumerate(operands or ()):
            want = _claim_terms(operand_text(op))
            vals, conflict = [], False
            if want:
                for key, slot in scope.items():
                    hay = _claim_terms(" ".join(
                        [str(x) for x in key if x]
                        + [str(v) for v in slot["values"]]))
                    if not (want & hay):
                        continue
                    vals.extend(v for v in slot["values"] if v not in vals)
                    conflict = conflict or slot["conflict"]
            out["values"][i] = vals
            if not vals:
                out["uncovered"].append(i)
            else:
                out["covered"].append(i)
                if conflict:
                    out["conflict"].append(i)
        return out

    def validity_conflicts(self, rust=None, owner=None):
        """Open conflicting keys from the organ ([] without it)."""
        rust = rust or getattr(self, "validity", None)
        if rust is None or not validity_enabled():
            return []
        return rust.conflicts(owner=owner) or []

    # -- query operations ----------------------------------------------
    def _matches(self, e, terms, subject=None, predicate=None, kind=None,
                 speaker=None):
        if kind and e["kind"] != kind:
            return False
        if speaker and e["speaker"] != speaker:
            return False
        subj, pred, hay = self._cached(e)
        if subject and not (_stems(subject) & subj):
            return False
        if predicate and not (_stems(predicate) & pred):
            return False
        if terms and not (hay & set(terms)):
            return False
        return True

    def lookup(self, subject=None, predicate=None, kind=None, speaker=None,
               terms=None, lo=None, hi=None, as_of=None):
        """Entries about a subject/kind, optionally inside a date window.

        ``terms`` is a stem set (the question's own words); ``as_of`` keeps
        only entries that were valid by that date, which is how a current
        state question excludes a value stated later.
        """
        # terms may arrive as surface words (a test, a caller) or as stems
        # (the question side); folding them here makes both the same query
        terms = _stems(" ".join(terms)) if terms else None
        subject_stems = _stems(subject) if subject else None
        predicate_stems = _stems(predicate) if predicate else None
        if terms and hasattr(self, "_inverted"):
            # Candidate set from the inverted index: only entries whose hay
            # stems intersect the question's words can match.
            cand = set()
            for t in terms:
                cand |= self._inverted.get(t, set())
            pool = [self.entries[i] for i in sorted(cand)]
        else:
            pool = self.entries
        out = [e for e in pool
               if self._matches_stems(e, terms, subject_stems, predicate_stems,
                                      kind, speaker)]
        if lo or hi or as_of:
            out = self.filter_date(out, lo, hi)
        if as_of:
            cut = _iso(as_of)
            out = [e for e in out if not e["valid_from"]
                   or e["valid_from"] <= cut]
        return out

    def _matches_stems(self, e, terms, subject_stems, predicate_stems,
                       kind=None, speaker=None):
        """`_matches` with the query's stem sets already resolved once."""
        if kind and e["kind"] != kind:
            return False
        if speaker and e["speaker"] != speaker:
            return False
        subj, pred, hay = self._cached(e)
        if subject_stems is not None and not (subject_stems & subj):
            return False
        if predicate_stems is not None and not (predicate_stems & pred):
            return False
        if terms and not (hay & terms):
            return False
        return True

    @staticmethod
    def filter_date(entries, lo=None, hi=None):
        """Entries whose valid date is inside [lo, hi]; undated never match
        a window (an undated statement is not evidence about a period)."""
        lo, hi = _iso(lo), _iso(hi)
        out = []
        for e in entries:
            d = e["valid_from"] or e["date"]
            if not d:
                continue
            if lo and d < lo:
                continue
            if hi and d > hi:
                continue
            out.append(e)
        return out

    def _distinct(self, entries):
        """Collapse restatements: same subject, value and day is one event."""
        seen, out = set(), []
        for e in sorted(entries, key=lambda e: (e["valid_from"] or e["date"],
                                               e["turn_index"])):
            key = (tuple(sorted(self._cached(e)[0])),
                   e["predicate"], str(e["value"]).lower(),
                   e["valid_from"] or e["date"])
            if key in seen:
                continue
            seen.add(key)
            out.append(e)
        return out

    def count(self, entries):
        """Distinct events, or the total of stated counts.

        A count entry states a quantity ("I read 3 books"), so several of
        them are added; an event entry is one occurrence, so restatements
        of the same thing collapse to one.
        """
        entries = list(entries)
        counts = [e for e in entries if e["kind"] == "count"]
        if counts and len(counts) == len(entries):
            return int(round(sum(_num(e["value"]) or 0 for e in counts)))
        return len(self._distinct(entries))

    def sum(self, entries, unit=None):
        """Numeric total of the entries' values, in one unit.

        Durations convert to their base unit (days) so weeks and days add
        up; money adds as money. Returns (value, unit) or None.
        """
        entries = list(entries)
        if not entries:
            return None
        unit = (unit or "").lower()
        total = 0.0
        seen = set()
        base_unit = unit
        for e in entries:
            n = _num(e["value"])
            if n is None:
                continue
            key = (tuple(sorted(self._cached(e)[0])), e["predicate"],
                   n, e["valid_from"] or e["date"])
            if key in seen:
                continue
            seen.add(key)
            eu = (e["unit"] or "").lower()
            base = _unit_base(eu)
            if base is not None:
                total += n * base
                base_unit = base_unit or "days"
            else:
                total += n
                base_unit = base_unit or eu
        if not seen:
            return None
        return total, base_unit

    @staticmethod
    def order(entries):
        """Chronological (undated entries last, in document order)."""
        return sorted(entries, key=lambda e: (
            e["valid_from"] or e["date"] or "9999", e["turn_index"],
            e["event_id"]))

    def earliest(self, entries, offset=0):
        seq = self.order(entries)
        if not seq:
            return None
        idx = min(offset, len(seq) - 1)
        return seq[idx]

    def latest(self, entries, offset=0):
        """The current value (offset 0) or its predecessors (offset 1...).

        State statements are read through their supersession chain first:
        the current value is the newest statement, and "the one before it"
        is what a previous-value question asks for. Without a chain the
        chronological order is used.
        """
        entries = list(entries)
        if not entries:
            return None
        chains = {}
        for e in entries:
            chains.setdefault((e["subject"], e["predicate"]), []).append(e)
        roots = []
        for group in chains.values():
            tip = max(group, key=lambda e: (e["valid_from"] or e["date"]
                                            or "9999", e["turn_index"]))
            head = self.chain(tip)
            roots.append(head)
        roots.sort(key=lambda c: (c[-1]["valid_from"] or c[-1]["date"]
                                  or "9999", c[-1]["turn_index"]))
        if not roots:
            return None
        chain = roots[-1]
        idx = len(chain) - 1 - offset
        return chain[idx] if 0 <= idx < len(chain) else None

    def interval(self, entries, unit="days"):
        """Days between the earliest and the latest dated entry, or None.

        ``entries`` may be a matching set for one topic (the span of an
        activity) or two matched events (the gap between them); the unit is
        what the question asked to hear it in.
        """
        dated = [e for e in self.order(entries) if e["valid_from"] or e["date"]]
        if len(dated) < 2:
            return None
        a = _tuple(dated[0]["valid_from"] or dated[0]["date"])
        b = _tuple(dated[-1]["valid_from"] or dated[-1]["date"])
        if not a or not b:
            return None
        import datetime as _dt
        try:
            days = (_dt.date(*b) - _dt.date(*a)).days
        except ValueError:
            return None
        if days <= 0:
            return None
        u = (unit or "days").lower().rstrip("s")
        if u == "week":
            return days / 7.0, "weeks"
        if u == "month":
            return days / 30.0, "months"
        if u == "year":
            return days / 365.0, "years"
        if u in ("hour", "min", "minute"):
            return days * 24.0, ("hours" if u == "hour" else "minutes")
        return float(days), "days"
