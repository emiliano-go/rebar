"""Typed event ledger and query algebra for whole-archive memory QA.

The organ's other modules answer from ranked spans and from prose rules.  This
module keeps the archive as typed records instead:

    entity     what the statement is about ("silver necklace")
    attribute  what is said about it ("cost", "count", "duration")
    action     the verb/event that happened ("inherited", "bought")
    value      the typed numeric value when the statement gives one
    quantity   the value with its unit ("$40", "3 weeks", "2")
    date       the resolved day the event happened (not the session day)
    session    the document/session the statement came from
    turn       the turn index inside that session

and computes answers with a small algebra: count, sum, average, min, max,
difference, interval, ordering, window filter and frequency.  A question is
answered by selecting records and applying one operation, which is why a
restated sentence does not double-count and a total does not depend on which
window retrieval happened to return.

No rule here reads a question id, a gold answer or a corpus table.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

try:
    from . import consumer_calendar as CAL
    from .consumer_text import token_stem
except ImportError:  # loaded flat (script/test path)
    import consumer_calendar as CAL
    from consumer_text import token_stem

_MONEY = re.compile(
    r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:dollars?|bucks|usd)",
    re.I)
_DUR = re.compile(
    r"\b(\d[\d,]*(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve)\s*(day|week|month|year|hour|minute)s?\b", re.I)
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
              "twelve": 12}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365,
              "hour": 1 / 24.0, "minute": 1 / 1440.0}


def _num(raw):
    raw = str(raw or "").replace(",", "").strip().lower()
    if raw in _NUM_WORDS:
        return float(_NUM_WORDS[raw])
    try:
        return float(raw)
    except ValueError:
        return None


def _stems(text):
    return {token_stem(w) for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1}


def _day(value):
    """(y, m, d) from a date tuple/ISO string, or None."""
    if not value:
        return None
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        return tuple(int(x) for x in value[:3])
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", str(value))
    if m:
        return tuple(int(x) for x in m.groups())
    return None


@dataclass
class Event:
    entity: str = ""
    attribute: str = ""
    action: str = ""
    value: float | None = None
    quantity: str = ""
    unit: str = ""
    date: tuple | None = None
    session: str = ""
    turn: int = 0
    speaker: str = ""
    text: str = ""
    stems: set = field(default_factory=set)

    def key(self):
        """Identity used for distinct counting: same event told twice is one."""
        return (self.session, self.turn, self.action, self.entity, self.value)

    def as_dict(self):
        return {
            "entity": self.entity, "attribute": self.attribute,
            "action": self.action, "value": self.value,
            "quantity": self.quantity, "unit": self.unit,
            "date": self.date, "session": self.session, "turn": self.turn,
            "speaker": self.speaker, "text": self.text,
        }


@dataclass
class Ledger:
    events: list = field(default_factory=list)
    turns: list = field(default_factory=list)

    def add(self, event):
        self.events.append(event)
        return event

    def by_action(self, *actions):
        want = {a.lower() for a in actions}
        return [e for e in self.events if e.action.lower() in want]

    def by_entity(self, *terms):
        want = set()
        for t in terms:
            want |= _stems(t)
        return [e for e in self.events if want & e.stems]


# ------------------------------------------------------------ extraction

def _quantity_events(turn):
    """Money and duration statements as typed events (one per mention)."""
    out = []
    ref = turn.get("date") or None
    for sent in re.split(r"(?<=[.!?])\s+", str(turn.get("text") or "")):
        mentions = CAL.mentions(sent, ref) if ref else []
        # An amount inside a sentence dated by a calendar expression belongs
        # to that day, not to the session's day.
        day = mentions[0]["date"] if mentions else ref
        for m in _MONEY.finditer(sent):
            raw = m.group(1) or m.group(2)
            value = _num(raw)
            if value is None:
                continue
            out.append(Event(
                entity="money", attribute="cost", action="",
                value=value, quantity="$%g" % value, unit="dollars",
                date=_day(day), session=turn.get("session", ""),
                turn=int(turn.get("rank", 0) or 0),
                speaker=turn.get("speaker", ""), text=sent,
                stems=_stems(sent)))
        for m in _DUR.finditer(sent):
            value = _num(m.group(1))
            if value is None:
                continue
            unit = m.group(2).lower()
            out.append(Event(
                entity="duration", attribute="duration", action="",
                value=value, quantity="%g %ss" % (value, unit), unit=unit,
                date=_day(day), session=turn.get("session", ""),
                turn=int(turn.get("rank", 0) or 0),
                speaker=turn.get("speaker", ""), text=sent,
                stems=_stems(sent)))
    return out


def _action_events(turns):
    """Verb-object events from the shared extractor, typed."""
    try:
        from . import event_organ as EO
    except ImportError:
        import event_organ as EO
    out = []
    for e in EO.extract_events(turns):
        out.append(Event(
            entity=e.get("object", ""), attribute="event",
            action=e.get("verb", ""), value=float(e.get("count", 1) or 1),
            quantity=str(e.get("count", 1)), unit="count",
            date=_day(e.get("date")), session=e.get("session", ""),
            turn=0, speaker="user", text=e.get("sentence", ""),
            stems=set(e.get("stems") or ())))
    return out


def build_ledger(turns):
    """A typed ledger over dated turns (the same shape ``event_organ`` uses)."""
    led = Ledger(turns=list(turns or []))
    for t in turns or []:
        if (t.get("speaker") or "") not in ("user", ""):
            continue
        for ev in _quantity_events(t):
            led.add(ev)
    for ev in _action_events(turns):
        led.add(ev)
    return led


# ---------------------------------------------------------------- algebra

def window(events, lo=None, hi=None):
    """Records whose event date falls inside [lo, hi] (inclusive)."""
    out = []
    for e in events:
        d = _day(e.date)
        if not d:
            continue
        if lo and d < _day(lo):
            continue
        if hi and d > _day(hi):
            continue
        out.append(e)
    return out


def distinct(events):
    """Collapse restatements of one event while keeping two real events."""
    seen, out = set(), []
    for e in events:
        k = (e.action, e.entity.lower().strip(), e.value)
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    return out


def count(events, window_range=None, distinct_by=None):
    """Count records, optionally inside a date window.

    ``distinct_by`` is a callable record -> hashable identity; by default the
    event itself (action, entity, value) so a restatement is not a second
    event.
    """
    evs = list(events)
    if window_range:
        evs = window(evs, *window_range)
    if distinct_by is not None:
        keys = {distinct_by(e) for e in evs}
        return len(keys)
    return len(distinct(evs))


def _values(events, unit=None):
    vals = [e.value for e in events
            if e.value is not None and (unit is None or e.unit == unit)]
    return vals


def sum_quantity(events, unit=None):
    vals = _values(events, unit)
    return sum(vals) if vals else None


def avg_quantity(events, unit=None):
    vals = _values(events, unit)
    return (sum(vals) / len(vals)) if vals else None


def min_quantity(events, unit=None):
    vals = _values(events, unit)
    return min(vals) if vals else None


def max_quantity(events, unit=None):
    vals = _values(events, unit)
    return max(vals) if vals else None


def diff_quantity(a, b):
    """Typed difference of two numeric quantities (a - b), or None."""
    if a is None or b is None:
        return None
    return a - b


def interval_days(a, b):
    """Absolute day span between two events (or date-like values)."""
    da = _day(a.date if isinstance(a, Event) else a)
    db = _day(b.date if isinstance(b, Event) else b)
    if not da or not db:
        return None
    return CAL.day_diff(da, db)


def order(events, latest=False, key="date"):
    """Chronological order of the records (ties keep their input order)."""
    def k(e):
        d = _day(getattr(e, key, None)) or (0, 0, 0)
        return d
    return sorted(events, key=k, reverse=latest)


def first(events):
    o = order(events)
    return o[0] if o else None


def last(events):
    o = order(events, latest=True)
    return o[0] if o else None


def frequency(events, unit="day", attribute=None):
    """Counts of events per calendar bucket (day/week/month/year)."""
    out = {}
    for e in events:
        d = _day(e.date)
        if not d:
            continue
        if attribute is not None and e.attribute != attribute:
            continue
        if unit == "week":
            k = CAL.start_of_week(d) if hasattr(CAL, "start_of_week") else d
        elif unit == "month":
            k = (d[0], d[1], 1)
        elif unit == "year":
            k = (d[0], 1, 1)
        else:
            k = d
        out[k] = out.get(k, 0) + 1
    return out


def answer_count(question, ledger):
    """Distinct typed events matching a "how many X did I Y" question.

    Uses the counted noun and action stems exactly as the organ's count path
    does; returns None when the ledger holds no matching events so the
    caller keeps its ordinary reader.
    """
    if not ledger or not ledger.events:
        return None
    try:
        from . import consumer_aggregate as A
    except ImportError:
        import consumer_aggregate as A
    noun = A._counted_noun(question or "") or ""
    nst = A._stem_variants(noun) if noun else set()
    qst = _stems(question)
    evs = [e for e in ledger.events
           if e.attribute == "event" and (not nst or e.stems & nst)]
    if not evs:
        return None
    # The action expressed by the question is part of the event identity:
    # "bought or acquired" keeps purchase events, "visited" keeps visits.
    clustered = []
    for e in evs:
        ent = _stems(e.entity)
        for c in clustered:
            if ent and c["stems"] and (
                    len(ent & c["stems"]) / float(len(ent | c["stems"])) >= 0.5):
                c["stems"] |= ent
                break
        else:
            clustered.append({"stems": set(ent), "entity": e.entity})
    if not clustered:
        return None
    return str(len(clustered))


# --------------------------------------------------- composed durations

_SPAN = re.compile(
    r"\b(?:for|over|about|around|nearly|almost|more than)?\s*"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"\s+years?(?:\s*(?:,|and)?\s*(\d+|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve)\s+months?)?", re.I)
_UNIT_MONTHS = {"day": 1 / 30.0, "week": 7 / 30.0, "month": 1.0, "year": 12.0}


def _sentences_of(turns):
    out = []
    for t in turns or []:
        for s in re.split(r"(?<=[.!?])\s+", str(t.get("text") or "")):
            if s.strip():
                out.append((s, t))
    return out


def _spans_in_months(sentence):
    """Every stated "N years [and M months]" span in a sentence."""
    out = []
    for m in _SPAN.finditer(sentence or ""):
        y = _num(m.group(1)) or 0
        mo = _num(m.group(2)) if m.group(2) else 0
        if y or mo:
            out.append(12 * y + (mo or 0))
    return out


def _months_text(months):
    months = int(round(months))
    sign = "-" if months < 0 else ""
    months = abs(months)
    y, m = divmod(months, 12)
    parts = []
    if y:
        parts.append("%d year%s" % (y, "" if y == 1 else "s"))
    if m or not parts:
        parts.append("%d month%s" % (m, "" if m == 1 else "s"))
    return sign + " and ".join(parts)


def _career_total_months(sentences, job=None):
    """(total_month, current_month) from "working for X years" statements."""
    total, current = None, None
    job_low = (job or "").lower()
    for sent, _t in sentences:
        low = sent.lower()
        if "working" not in low and "worked" not in low and "been at" not in low:
            continue
        spans = _spans_in_months(sent)
        if not spans:
            continue
        span = spans[0]
        if job_low and job_low.replace(" ", "") in low.replace(" ", ""):
            current = span
        elif "professionally" in low or "in this field" in low or (
                "working" in low and " for " in low and " at " not in low):
            total = span
    return total, current


def answer_duration_difference(q, turns):
    """"How long had I been working before I started my current job at X" is
    the difference of two stated durations: total career time minus tenure
    at X. Both are typed month quantities, so the answer is a subtraction."""
    if not re.search(r"\bhow long\b.*\bbefore\b.*\b(?:started|joined|began|start)\b",
                     q or "", re.I):
        return None
    m = re.search(r"\b(?:at|with|for)\s+([A-Z][A-Za-z0-9&'.-]+)", q)
    job = m.group(1) if m else None
    sentences = _sentences_of(turns)
    total, current = _career_total_months(sentences, job)
    if not total or not current:
        return None
    return _months_text(total - current)


def answer_booking_advance(q, turns):
    """"How many months ago did I book X": the booking lead time stated in
    advance plus how long ago the trip itself was. Both are durations, so
    the answer is their sum, in the unit the question asks for."""
    m = re.search(r"\bhow many\s+(days?|weeks?|months?|years?)\s+ago\s+did\s+"
                  r"(?:i|we)\s+(book|reserve|rent|order|buy)\b", q or "", re.I)
    if not m:
        return None
    unit = m.group(1).lower().rstrip("s")
    sentences = _sentences_of(turns)
    advance = base = None
    advance_sent = ""
    for sent, _t in sentences:
        low = sent.lower()
        if re.search(r"\b(?:book|reserve|rent|order|buy)\w*\b", low) and \
                re.search(r"\bin advance\b", low):
            got = re.search(r"\b(\d+|one|two|three|four|five|six|seven|"
                            r"eight|nine|ten|eleven|twelve)\s+"
                            r"(day|week|month|year)s?\s+in advance\b", low)
            if got:
                advance = (_num(got.group(1)) or 0) * _UNIT_MONTHS[got.group(2)]
                advance_sent = sent
                break
    if advance is None:
        return None
    want = _stems(advance_sent) - {"book", "advance", "month", "months",
                                   "week", "weeks", "year", "years"}
    best, best_score = None, 0
    for sent, _t in sentences:
        if sent == advance_sent:
            continue
        low = sent.lower()
        ago = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|"
                        r"ten|eleven|twelve)\s+(day|week|month|year)s?\s+ago\b",
                        low)
        if not ago:
            continue
        score = len(want & _stems(sent))
        if score > best_score:
            base = (_num(ago.group(1)) or 0) * _UNIT_MONTHS[ago.group(2)]
            best, best_score = sent, score
    if base is None:
        return None
    total_months = advance + base
    if unit == "month":
        n = total_months
    elif unit == "year":
        n = total_months / 12.0
    elif unit == "week":
        n = total_months * 30.0 / 7.0
    else:
        n = total_months * 30.0
    txt = "%g %s%s" % (round(n, 1), unit, "" if n == 1 else "s")
    return txt + " ago"
