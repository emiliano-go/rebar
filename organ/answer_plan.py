"""Typed answer planning and verification over the archive's own statements.

The consumer hands back one value. This layer asks three things about it
before it is shown: is it the shape the question asked for, is it grounded
in the material that was read, and does the archive's own dated evidence
contradict it. It is a policy, not an answer source - like
``organ/fused_answer.py``:

* it never looks an answer up. The only inputs are the question, the value
  the consumer produced, the cited span text and the ledger the server
  already holds;
* it never trains on a benchmark. The checks are English question shapes,
  typed values and date arithmetic over the archive's own statements;
* it can keep the value, replace it with one it recomputed from dated
  evidence, or refuse it. A replacement is only made when two distinct
  events named by the question were matched confidently and the arithmetic
  is exact.

What it does, in order:

1. **clean** - an archive answer often carries its wrapper (a markdown turn
   header, a ``From: file > session`` citation tail). The wrapper is not
   part of the answer and is removed.
2. **type** - the question's asked shape (count, duration, money, date,
   place, person, name, ratio, list, preference, state) is read from its own
   words. A value of another shape is recorded, not silently rewritten.
3. **echo** - a value that is the question again (or another question) is
   not an answer; the turn is refused.
4. **recompute** - for "how many days/weeks/months between A and B" and
   "how many X ago did I Y", the two events are matched against dated ledger
   entries by IDF-weighted stem coverage. With one confident match per
   event the difference is recomputed and compared with the value. The
   recomputation replaces the value only when both events matched, the
   dates are plausible, and the result is in the asked unit.
5. **ground** - every number in the final value must occur in the span,
   the matching claims or the ledger rows. An ungrounded number is traced;
   it is not by itself grounds for refusal (the archive may state it in a
   form this check cannot see).

The trace is bounded JSON with the checks that ran and their verdict, so a
measurement can bucket why a turn changed instead of guessing.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import datetime as _dt
import os
import re
from dataclasses import dataclass, field

# ------------------------------------------------------------------ shapes
_COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b", re.I)
_DUR_Q = re.compile(r"\bhow long\b|\bhow many "
                    r"(?:days?|weeks?|months?|years?|hours?|minutes?)\b", re.I)
_MONEY_Q = re.compile(r"\bhow much\b.*\b(?:cost|spend|pay|paid|price|money|"
                      r"earn|save|budget|worth)\b", re.I)
_WHEN_Q = re.compile(r"^\s*(?:when|what time|what date|which date|what day|"
                     r"which day)\b", re.I)
_WHERE_Q = re.compile(r"^\s*where\b", re.I)
_WHO_Q = re.compile(r"^\s*who\b", re.I)
_NAME_Q = re.compile(r"\bbrand\b|\bcalled\b|\bname of\b|\btitle of\b", re.I)
_RATIO_Q = re.compile(r"\bratio\b", re.I)
_LIST_Q = re.compile(r"\bwhat are\b|\blist\b|\ball the\b", re.I)
_PREF_Q = re.compile(r"\bprefer|\bfavorite\b|\bfavourite\b|\bwould i like\b",
                     re.I)
_STATE_Q = re.compile(r"\b(?:now|currently|current|latest|most recent|"
                      r"these days|as of)\b", re.I)

_UNIT_WORDS = ("seconds", "minutes", "hours", "days", "weeks", "months",
               "years")

#: A recomputed interval longer than this is not a memory: the archive is a
#: conversation, not a multi-decade record, and a match that produces one is
#: a mis-match rather than evidence.
MAX_INTERVAL_DAYS = 3650


@dataclass(frozen=True)
class Ask:
    """What the question asks for, read from its own words."""

    kind: str = "generic"
    unit: str = ""
    head: str = ""


@dataclass(frozen=True)
class Plan:
    """The policy's verdict on one answer."""

    value: str
    status: str = "keep"          # keep | replace | abstain
    reason: str = ""
    checks: tuple = ()
    trace: dict = field(default_factory=dict)

    def changed(self):
        return self.status != "keep"


# ------------------------------------------------------------------ text
def _stem(word):
    """A small English stemmer for evidence matching.

    The planner only needs the question's content words to meet the same
    words in an entry; exact agreement with the archive's own stemmer is
    not required, and keeping this local keeps the module import-free.
    """
    w = str(word).lower().strip("'")
    if len(w) <= 2:
        return w
    if w.endswith("'s"):
        w = w[:-2]
    for suffix, cut in (("ies", "y"), ("ing", ""), ("ied", "y"),
                        ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[:-len(suffix)] + cut
            break
    return w


_STOP = frozenset("""
a an and are as at be been before after between by can could did do does for
from had has have how i if in into is it its just many me more most much my
of on or our so than that the their them then there these they this to was we
were what when where which who why will with would x you your
""".split())


def _stems(text):
    return {_stem(w) for w in re.findall(r"[a-z0-9']+", str(text).lower())
            if len(w) > 1 and w not in _STOP}


def _clean(value):
    """Strip the archive wrapper from an answer, never its own words.

    A turn header (``## 04 User (2023/04/10 ...)``) and a citation tail
    (``From: s000.md > Session ...``) are how the archive stores a turn,
    not what the person said. Everything else is left alone.
    """
    text = str(value or "").strip()
    if not text:
        return text
    lines = [ln for ln in text.splitlines()
             if not re.match(r"^\s*#{1,6}\s*\d*\s*(?:User|Assistant|Human|"
                             r"System)\s*\(", ln, re.I)]
    text = "\n".join(lines).strip()
    text = re.sub(r"\s+From:\s+\S+\.md\s*>.*$", "", text, flags=re.I | re.S)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ------------------------------------------------------------------ asking
_HEAD_Q = re.compile(
    r"\b(?:how many|how much|how long|what|which|who|where|when)\s+"
    r"(?:is|are|was|were|did|do|does|had|have|has)?\s*"
    r"([a-z][a-z' -]{1,40}?)(?:\s+(?:do|did|have|has|is|are|was|were|to)\b|"
    r"[?.]|$)", re.I)


def asked(query):
    """The shape the question asks for, its unit and its head noun."""
    q = str(query or "")
    unit = ""
    for u in _UNIT_WORDS:
        if re.search(r"\b%s\b" % u, q, re.I):
            unit = u
            break
    if _DUR_Q.search(q):
        kind = "duration"
    elif _MONEY_Q.search(q):
        kind = "money"
    elif _RATIO_Q.search(q):
        kind = "ratio"
    elif _WHEN_Q.search(q):
        kind = "date" if re.search(r"\b(?:date|day|year)\b", q, re.I) else "time"
    elif _WHERE_Q.search(q):
        kind = "place"
    elif _WHO_Q.search(q):
        kind = "person"
    elif _COUNT_Q.search(q):
        kind = "count"
    elif _NAME_Q.search(q):
        kind = "name"
    elif _PREF_Q.search(q):
        kind = "preference"
    elif _LIST_Q.search(q):
        kind = "list"
    elif _STATE_Q.search(q):
        kind = "state"
    else:
        kind = "generic"
    m = _HEAD_Q.search(q)
    head = (m.group(1).strip() if m else "")
    return Ask(kind=kind, unit=unit, head=head)


# ------------------------------------------------------------------ dates
def _entry_date(entry):
    raw = str(entry.get("valid_from") or entry.get("date") or "")
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", raw)
    if not m:
        return None
    try:
        return _dt.date(*map(int, m.groups()))
    except ValueError:
        return None


def _entries(ledger):
    if ledger is None:
        return []
    try:
        return list(ledger.entries)
    except Exception:
        _fell_back()
        return []


def _entry_stems(entry):
    return _stems(" ".join(str(entry.get(k) or "") for k in
                           ("subject", "predicate", "value")))


def _rank(entries, phrase):
    """[(coverage, date, entry)] for one event phrase, best first.

    Coverage is IDF-weighted: a phrase's rare words ("ukulele", "spider
    plant") decide a match, while a shared "the" or "my" cannot make an
    unrelated entry look relevant.
    """
    want = _stems(phrase)
    if not want:
        return []
    df = {}
    for e in entries:
        for st in _entry_stems(e):
            df[st] = df.get(st, 0) + 1
    total = max(1, len(entries))
    weight = {st: 1.0 + total / (1.0 + df.get(st, 0)) for st in want}
    denom = sum(weight.values())
    out = []
    for e in entries:
        when = _entry_date(e)
        if when is None:
            continue
        got = want & _entry_stems(e)
        if not got:
            continue
        cov = sum(weight[st] for st in got) / denom
        out.append((cov, when, e))
    out.sort(key=lambda row: (-row[0], row[1]))
    return out


#: The lowest IDF-weighted coverage that counts as "this entry is the event
#: the question named". Below it the match is a shared common word.
MIN_COVER = 0.5

_SPLIT = re.compile(r"\bbetween\b (.*?) \band\b (.*?)(?:[?.]|$)", re.I)
_BEFORE = re.compile(r"\bbefore\b (.*?)(?:[?.]|$)", re.I)
_AFTER = re.compile(r"\bafter\b (.*?)(?:[?.]|$)", re.I)
_SINCE_WHEN = re.compile(r"\bsince\b (.*?)\bwhen\b (.*?)(?:[?.]|$)", re.I)
_WHEN = re.compile(r"\bwhen\b (.*?)(?:[?.]|$)", re.I)
_AGO = re.compile(r"\bhow (?:many|long) (\w+)? ?ago did i\b (.*?)(?:[?.]|$)",
                  re.I)


def _phrase(text):
    """Strip the question frame from an event clause."""
    p = re.sub(r"^(?:how many|how long|how much|days?|weeks?|months?|years?|"
               r"hours?|minutes?|had|have|did|was|were|i|been|it|took|"
               r"passed|pass)\b[\s,]*", "", str(text).strip(), flags=re.I)
    return re.sub(r"[^A-Za-z0-9' ]+", " ", p).strip()


_PIVOT = re.compile(r"\b(?:did|had|was|were) i\b", re.I)


def _around(text, word):
    """The clause after ``word`` in ``text``, or ''."""
    m = re.search(r"\b%s\b (.*)$" % word, text, re.I)
    return _phrase(m.group(1)) if m else ""


def event_phrases(query):
    """The two events a temporal question compares, or None.

    Only shapes with two named events are returned: a question about one
    event ("how many days ago did I...") is handled against the question
    date instead.
    """
    q = str(query or "")
    m = _SPLIT.search(q)
    if m:
        return (_phrase(m.group(1)), _phrase(m.group(2)))
    m = _SINCE_WHEN.search(q)
    if m:
        return (_phrase(m.group(1)), _phrase(m.group(2)))
    # "before/after X did I Y": the pivot separates the two events, so the
    # event named inside each half is read from that half alone.
    piv = _PIVOT.search(q)
    if piv:
        head, tail = q[:piv.start()], q[piv.end():]
        for word in ("before", "after"):
            if re.search(r"\b%s\b" % word, head, re.I):
                a, b = _around(head, word), _phrase(tail)
                return (b, a) if word == "before" else (a, b)
            if re.search(r"\b%s\b" % word, tail, re.I):
                a, b = _phrase(head), _around(tail, word)
                return (a, b) if word == "before" else (b, a)
    m = _WHEN.search(q)
    if m:
        pre = q[:m.start()]
        did = re.search(r"\b(?:been|had|was|did)\b (.*)$", pre, re.I)
        return (_phrase(did.group(1) if did else pre), _phrase(m.group(1)))
    return None


def _unit_of(ask):
    return ask.unit or "days"


def _convert(days, unit):
    if unit.startswith("week"):
        return days / 7.0
    if unit.startswith("month"):
        return days / 30.0
    if unit.startswith("year"):
        return days / 365.0
    if unit.startswith("hour"):
        return days * 24.0
    if unit.startswith("minute"):
        return days * 24 * 60.0
    return float(days)


def _fmt(value, unit):
    value = round(value, 1)
    text = "%d" % value if float(value).is_integer() else ("%g" % value)
    word = unit.rstrip("s") if text in ("1", "-1") else unit
    return "%s %s" % (text, word)


def _first_number(text):
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(text or ""))
    return float(m.group(0).replace(",", ".")) if m else None


def _materially_different(old, new):
    """Whether a recomputation disagrees with the answer, not just rounds it.

    A date difference of 123 days is 4.1 months; an answer of "4 months" is
    the same statement rounded, and replacing it would trade a correct
    answer for a correct answer in the wrong style. A 10% gap is a
    disagreement; below it the value is kept and the check is traced.
    """
    a, b = _first_number(old), _first_number(new)
    if a is None or b is None:
        return str(old).strip().lower() != str(new).strip().lower()
    if a == b:
        return False
    return abs(b - a) / max(abs(a), 1.0) >= 0.10


def _base_date(base_date=None):
    if base_date:
        return _parse_day(base_date)
    raw = os.environ.get("REBAR_BASE_DATE", "")
    day = _parse_day(raw)
    if day is not None:
        return day
    try:
        from core_py.shared_words import BASE_DATE
        return _parse_day(BASE_DATE)
    except Exception:
        _fell_back()
        return None


def _parse_day(raw):
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", str(raw or ""))
    if not m:
        return None
    try:
        return _dt.date(*map(int, m.groups()))
    except ValueError:
        return None


def _interval_candidate(query, ledger):
    """(text, days, detail) recomputed from two confidently matched events."""
    pair = event_phrases(query)
    if not pair or not all(pair):
        return None
    entries = _entries(ledger)
    if not entries:
        return None
    first, second = _rank(entries, pair[0]), _rank(entries, pair[1])
    if not first or not second:
        return None
    if first[0][0] < MIN_COVER or second[0][0] < MIN_COVER:
        return None
    days = abs((second[0][1] - first[0][1]).days)
    if days <= 0 or days > MAX_INTERVAL_DAYS:
        return None
    ask = asked(query)
    unit = _unit_of(ask)
    return (_fmt(_convert(days, unit), unit), days,
            {"a": first[0][1].isoformat(), "b": second[0][1].isoformat(),
             "cover": [round(first[0][0], 2), round(second[0][0], 2)]})


def _ago_candidate(query, ledger, base_date=None):
    """(text, days, detail) for "how long ago did I <event>" from its date."""
    m = _AGO.search(str(query or ""))
    if not m:
        return None
    today = _base_date(base_date)
    if today is None:
        return None
    entries = _entries(ledger)
    ranked = _rank(entries, _phrase(m.group(2)))
    if not ranked or ranked[0][0] < MIN_COVER:
        return None
    days = (today - ranked[0][1]).days
    if days < 0 or days > MAX_INTERVAL_DAYS:
        return None
    ask = asked(query)
    unit = _unit_of(ask)
    return (_fmt(_convert(days, unit), unit), days,
            {"date": ranked[0][1].isoformat(), "ask": today.isoformat(),
             "cover": round(ranked[0][0], 2)})


# ------------------------------------------------------------------ checks
_NUM_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w.])")


def _numbers(text):
    out = []
    for m in _NUM_RE.finditer(str(text or "")):
        try:
            out.append(m.group(1).replace(",", "."))
        except Exception:
            _fell_back()
            pass
    return out


def _grounded(value, texts):
    """The numbers of ``value`` that do not occur in any evidence text."""
    hay = " ".join(str(t or "") for t in texts)
    hays = set(_numbers(hay))
    return tuple(n for n in _numbers(value) if n not in hays)


def _echo(query, value):
    q, v = _stems(query), _stems(value)
    if not v:
        return False
    if str(value).strip().endswith("?") and len(v & q) >= max(1, len(v) - 1):
        return True
    return bool(q) and q == v


# ------------------------------------------------------------------ policy
def compose(query, value, span_text="", ledger=None, base_date=None):
    """Check one produced answer and return what the turn may say.

    ``ledger`` is the archive's ``LedgerIndex`` (or any object with an
    ``entries`` list); ``base_date`` is the question date when the caller
    already knows it, else ``REBAR_BASE_DATE`` is read.
    """
    value = str(value or "")
    if not value.strip():
        return Plan(value, checks=("empty",))
    cleaned = _clean(value)
    ask = asked(query)
    checks = ["kind:%s" % ask.kind]
    trace = {"asked": ask.kind, "unit": ask.unit, "head": ask.head,
             "before": value[:160], "cleaned": cleaned != value}

    if _echo(query, cleaned):
        trace.update(after="", candidate="", confidence=1.0)
        return Plan("", "abstain", "the answer repeats the question",
                    tuple(checks + ["echo"]), trace)

    # Only a question that asks for a length may be answered with one: a
    # count question ("how many charity events before X") also contains two
    # events and a date comparison, and replacing its count with a day span
    # would answer a question that was not asked.
    candidate = None
    if ask.kind == "duration":
        candidate = _interval_candidate(query, ledger)
        if candidate is None:
            candidate = _ago_candidate(query, ledger, base_date)
    chosen = cleaned
    if candidate is not None and not _materially_different(cleaned, candidate[0]):
        checks.append("recompute:near")
    elif candidate is not None:
        chosen = candidate[0]
        checks.append("recomputed")
        trace.update(candidate=candidate[0], days=candidate[1],
                     detail=candidate[2], confidence=0.6)
    else:
        checks.append("recompute:none")

    evidence = [span_text]
    terms = _stems(query)
    for e in _entries(ledger):
        if terms & _entry_stems(e):
            evidence.append(" ".join(str(e.get(k) or "") for k in
                                     ("subject", "predicate", "value")))
    missing = _grounded(chosen, evidence)
    if missing:
        checks.append("ungrounded-number:%s" % ",".join(missing[:3]))
    else:
        checks.append("grounded")
    trace["checks"] = list(checks)
    trace["after"] = chosen[:160]
    status = "replace" if chosen != value else "keep"
    return Plan(chosen, status, "", tuple(checks), trace)
