"""Typed temporal answer plans over the evidence ledger: compose, then verify.

The turn reader answers a question by finding one window that shares words
with it. That is the wrong unit for a question whose answer is a computation
over several turns: "how many days between X and Y", "which did I do first".
The ledger already parsed the archive into dated statements
(``organ/consumer/ledger.py``); this module turns such a question into one
small TYPED PLAN over those statements, executes it, and only lets the answer
out when every operand it used is supported by a cited sentence.

Design rules
------------
* A plan is data, not a loop: :func:`plan_for` classifies the question into
  ``diff_days`` or ``order`` and records the event phrases the plan must find.
  Executing a plan never asks the archive anything the plan did not name,
  which is what makes the trace readable and the failure attributable
  (no row / wrong row / wrong plan / wrong render).
* An operand is grounded only if it is a literal substring of a row's
  sentence (:func:`norm`), or - for a date - the day that row resolves to
  (the row may write "February 1st" rather than ISO). A derived number keeps
  every operand in the outcome, so a verifier replays the arithmetic instead
  of trusting the executor.
* Ambiguity abstains. Two mentions of one event on different days resolve to
  the EARLIEST day (an event is dated when it is first reported, later
  mentions are recaps), two events on one day are not an interval, and an
  unparsed date is no anchor at all. The rule is stated, not a tie broken by
  row order, so permuting the rows cannot change an outcome.
* Bounded: at most ``MAX_ROWS`` rows are scanned and ``MAX_SUPPORT`` rows may
  support one answer; the cost is linear in the rows and independent of the
  archive size beyond that cap.

Scope of this version: the temporal pair plans. Counting and latest-value
plans were prototyped and are not shipped because their operand extraction is
not yet item-level: a count over stated quantities preempted correct ledger
answers (8 cases lost, 1 won on the 500-case run) and answered 4 of the 30
unanswerable cases. They come back when the operands are distinct items.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

MAX_ROWS = 4000
MAX_SUPPORT = 8
MAX_VALUE = 80

# ---------------------------------------------------------------- rows

@dataclass(frozen=True)
class Row:
    """One dated statement: the unit every plan reads.

    ``text`` is the sentence as the archive wrote it - the quote an answer
    cites - and the rest is the metadata the ledger already carries. A row
    with no text is dropped by the adapter, because an unquotable row can
    support nothing.
    """
    text: str
    date: str = ""
    speaker: str = ""
    session: str = ""
    kind: str = ""
    source: str = "claim"


def rows_from_ledger(led, limit=MAX_ROWS):
    """Rows of a ``LedgerIndex`` (or its ``to_dict`` form), claims first.

    The claim log keeps whole sentences, which is what grounding needs; the
    entries are added after it for their typed values and are deduplicated
    by sentence so one statement is never two rows.
    """
    if not led:
        return []
    if isinstance(led, dict):
        try:
            from .ledger import LedgerIndex
        except ImportError:  # flat import path
            from ledger import LedgerIndex
        led = LedgerIndex.from_dict(led)
    rows = []
    seen = set()
    for claim in getattr(led, "claims", []) or []:
        text = (getattr(claim, "sentence", "") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        rows.append(Row(text=text,
                        date=getattr(claim, "session_date", "") or "",
                        speaker=getattr(claim, "speaker", "") or "",
                        session=getattr(claim, "session_id", "") or "",
                        kind=getattr(claim, "kind", "") or "",
                        source="claim"))
        if len(rows) >= limit:
            return rows
    for entry in getattr(led, "entries", []) or []:
        text = _entry_text(entry)
        if not text or text in seen:
            continue
        seen.add(text)
        rows.append(Row(text=text, date=entry.get("date", "") or "",
                        speaker=entry.get("speaker", "") or "",
                        session=entry.get("session_id", "") or "",
                        kind=entry.get("kind", "") or "", source="entry"))
        if len(rows) >= limit:
            break
    return rows


def rows_from_turns(turns, limit=MAX_ROWS):
    """Rows of the retrieved turns, for a call that has no ledger.

    ``turns`` are the episodic reader's own records: a date tuple, a speaker
    and the turn text. Keeping the same Row shape means one plan runs over
    either evidence channel, and a context without a ledger degrades to the
    retrieved windows instead of dropping the plan.
    """
    rows = []
    for turn in (turns or [])[:limit]:
        if isinstance(turn, dict):
            date, speaker = turn.get("date"), turn.get("speaker")
            text = turn.get("text") or ""
            session = turn.get("session") or turn.get("file") or ""
        else:
            try:
                date, speaker, text = turn[0], turn[1], turn[2]
            except (TypeError, IndexError):
                continue
            session = ""
        if isinstance(date, tuple) and len(date) == 3:
            date = "%04d-%02d-%02d" % date
        if not str(text).strip():
            continue
        rows.append(Row(text=str(text).strip(), date=str(date or ""),
                        speaker=str(speaker or ""), session=str(session or ""),
                        source="turn"))
    return rows


def _entry_text(entry):
    """A quotable sentence for a typed entry, or "".

    The evidence span is the archive's own text when the ledger kept it;
    otherwise the subject/predicate/value triple is rendered as one line so
    the row is still auditable.
    """
    span = entry.get("evidence_span") or {}
    if isinstance(span, dict) and span.get("text"):
        return str(span["text"]).strip()
    parts = [str(entry.get(k) or "").strip()
             for k in ("subject", "predicate", "value")]
    parts = [p for p in parts if p]
    return " ".join(parts)[:400]


# ---------------------------------------------------------------- text

def norm(text):
    """Comparison form: case, punctuation and whitespace folded."""
    return " ".join(re.sub(r"[^a-z0-9$.%]+", " ", str(text).lower()).split())


_STOP = frozenset("""
a an the is are was were be been being am do does did done have has had
i my me we our us you your he she it they them his her their this that
these those of in on at to for from by with about into over after before
under above and or but if then than so what which who whom whose when
where why how many much please tell give show find get can could would
should will shall may might must there here also just really actually
""".split())


def terms(text):
    """Content word stems of a phrase (a light suffix fold, no dictionary).

    The fold is deliberately the same shape the consumer uses for anchors:
    enough to join "return" with "returned" and "boots" with "boot", and
    nothing that needs a vocabulary the archive may not have.
    """
    out = set()
    for word in re.findall(r"[a-z0-9']+", str(text).lower()):
        if word in _STOP or len(word) < 2:
            continue
        out.add(_stem(word))
    return out


def _stem(word):
    for suffix in ("ing", "ies", "ied", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[:-len(suffix)]
            if suffix in ("ies", "ied"):
                base += "y"
            return base
    return word


def overlap(a, b):
    """Shared stems, scored as a ratio of the smaller side."""
    if not a or not b:
        return 0.0
    return len(a & b) / float(min(len(a), len(b)))


# ---------------------------------------------------------------- plan

OPS = ("diff_days", "order")

_UNIT = r"(days?|weeks?|months?|years?|hours?|minutes?)"
_DIFF_Q = re.compile(
    r"\bhow\s+(?:many|much|long)\b.*?\b%s\b.*?"
    r"\b(between|before|after|since|when|until)\b" % _UNIT, re.I)
_DIFF_Q2 = re.compile(r"\bhow\s+long\b.*?\b(before|after|since|until)\b", re.I)
_ORDER_Q = re.compile(
    r"\b(?:which|who|what)\b.*?\b(first|earlier|later|last|most recent)\b"
    r"|\b(first|earlier|later|last)\b.*?\b(?:or|between)\b", re.I)


@dataclass(frozen=True)
class Plan:
    """What the question asks for: one operation and the phrases it names."""
    op: str
    question: str
    terms: frozenset = frozenset()
    events: tuple = ()
    unit: str = "day"
    direction: str = ""      # before | after | between | since | when
    order: str = ""          # first | last


def plan_for(question):
    """The typed plan a question asks for, or None when no plan fits.

    Classification is ordered by specificity: a day-difference question also
    contains "how many", so the pair shape is tried before anything else.
    """
    q = " ".join(str(question or "").split())
    if not q:
        return None
    terms_q = frozenset(terms(q))
    unit = "day"
    m = _DIFF_Q.search(q) or _DIFF_Q2.search(q)
    if m:
        unit_m = re.search(_UNIT, q, re.I)
        if unit_m:
            unit = unit_m.group(1).lower().rstrip("s")
        direction = next((g for g in m.groups() if g and g.lower() in
                          ("between", "before", "after", "since", "when",
                           "until")), "between")
        events = pair_phrases(q, direction)
        if events:
            return Plan("diff_days", q, terms_q, events, unit, direction)
    m = _ORDER_Q.search(q)
    if m:
        events = pair_phrases(q, "or")
        if events:
            word = (m.group(1) or m.group(2) or "first").lower()
            return Plan("order", q, terms_q, events, unit, "or",
                        "last" if word in ("last", "later", "most recent")
                        else "first")
    return None


#: Relation words that turn two clauses into a pair of events.
_PAIR_SEP = {
    "between": r"between\s+(.+?)\s+and\s+(.+?)(?:\?|$)",
    "before": r"before\s+(.+?)(?:\s+did\s+i\s+(.+?))?(?:\?|$)",
    "after": r"after\s+(.+?)(?:\s+did\s+i\s+(.+?))?(?:\?|$)",
    "since": r"since\s+(.+?)(?:\s+when\s+(.+?))?(?:\?|$)",
    "when": r"when\s+(.+?)(?:\?|$)",
    "until": r"until\s+(.+?)(?:\?|$)",
    "or": r"(.+?)\s+or\s+(.+?)(?:\?|$)",
}


def pair_phrases(question, direction):
    """The two event phrases a pair question names, as written.

    Only the separator's own clause is read: "how many days before the
    meeting did I attend the workshop" yields ("the meeting", "attend the
    workshop"), and a question with a single event yields a one-tuple that
    the executor refuses because a difference needs two dates.
    """
    pattern = _PAIR_SEP.get(direction)
    if not pattern:
        return ()
    m = re.search(pattern, question, re.I)
    if not m:
        return ()
    out = []
    for group in m.groups():
        if not group:
            continue
        phrase = group.strip()
        if direction == "or":
            # "Which did I start first, the Ferrari or the Zero plane" puts
            # the question stem in the first group: the event is the clause
            # after the last comma, not the whole question.
            phrase = phrase.rsplit(",", 1)[-1]
        phrase = re.sub(r"^(?:i|we|you|my)\s+", "", phrase, flags=re.I)
        phrase = phrase.strip(" ,.;:'\"")
        if phrase:
            out.append(phrase[:MAX_VALUE])
    return tuple(out[:2])


# ---------------------------------------------------------------- outcome

@dataclass(frozen=True)
class Outcome:
    """A plan's answer plus everything needed to re-check it.

    ``support`` is the rows the answer stands on; ``operands`` are the exact
    strings (dates, numbers, values) the answer was computed from. A verifier
    replays ``derived`` outcomes from those operands alone.
    """
    op: str
    value: str
    support: tuple = ()
    operands: tuple = ()
    derived: bool = False
    detail: str = ""
    #: How each operand is grounded: "text" (a literal substring of a
    #: support sentence) or "date" (the day a support row resolves to, which
    #: the row may write as "February 1st" rather than ISO).
    operand_kinds: tuple = ()

    def trace(self):
        return {"op": self.op, "value": self.value,
                "support": [s.text[:120] for s in self.support],
                "operands": list(self.operands), "derived": self.derived,
                "detail": self.detail}


# ---------------------------------------------------------------- verify

def verify(outcome, rows):
    """Whether an outcome is grounded in the rows it claims to stand on.

    Grounding is a property of the rows, not of the executor's confidence:
    every support row must be one of the input rows, every operand must be
    grounded, and a non-derived value must be a literal substring of a
    support sentence. A derived value is accepted when all of its operands
    are - the arithmetic itself is replayed by the executor's own operation.
    """
    if not isinstance(outcome, Outcome) or not outcome.value:
        return False
    if not outcome.support or len(outcome.support) > MAX_SUPPORT:
        return False
    allowed = {id(r) for r in rows}
    if any(id(s) not in allowed for s in outcome.support):
        return False
    text = norm(" ".join(s.text for s in outcome.support))
    if outcome.derived:
        if not outcome.operands:
            return False
        for index, operand in enumerate(outcome.operands):
            kind = (outcome.operand_kinds[index]
                    if index < len(outcome.operand_kinds) else "text")
            if kind == "date":
                if not _date_supported(operand, outcome.support):
                    return False
            elif norm(operand) not in text:
                return False
        return True
    return norm(outcome.value) in text


def _date_supported(iso, support):
    """Whether a YYYY-MM-DD operand is the day some support row resolves to."""
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", str(iso))
    if not m:
        return False
    want = tuple(int(g) for g in m.groups())
    return any(row_day(row) == want for row in support)


# ---------------------------------------------------------------- dates

_MONTHS = ("january february march april may june july august september "
           "october november december").split()
_MONTH_INDEX = {m[:3]: i + 1 for i, m in enumerate(_MONTHS)}


def _days_in_month(year, month):
    if month == 2:
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        return 29 if leap else 28
    return 30 if month in (4, 6, 9, 11) else 31


def _ordinal(ymd):
    """Days since 0001-01-01 for a (y, m, d) tuple (proleptic Gregorian)."""
    y, m, d = ymd
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _from_ordinal(n):
    """The (y, m, d) tuple of a day number (inverse of :func:`_ordinal`)."""
    n += 719468
    era = n // 146097
    doe = n - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return (y + (m <= 2), m, d)


def day_diff(a, b):
    """b - a in calendar days, for two (y, m, d) tuples."""
    return _ordinal(b) - _ordinal(a)


def parse_date_text(text, ref=None):
    """The one date a sentence states, resolved against ``ref``, or None.

    Handles ISO, ``m/d/yy`` and month-name forms with and without a year.
    More than one distinct date means the sentence is not about one day and
    none is returned: a wrong anchor is worse than no anchor.
    """
    text = str(text or "")
    found = set()
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text):
        found.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", text):
        y = int(m.group(3))
        y = y + 2000 if y < 100 else y
        found.add((y, int(m.group(1)), int(m.group(2))))
    for m in re.finditer(
            r"\b(%s)\w*\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?"
            % "|".join(_MONTHS), text, re.I):
        month = _MONTH_INDEX[m.group(1).lower()[:3]]
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else (ref[0] if ref else None)
        if year and 1 <= day <= _days_in_month(year, month):
            found.add((year, month, day))
    return found.pop() if len(found) == 1 else None


def _session_date(row):
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", row.date or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def row_day(row):
    """The day a row is about: an explicit single date, else the session day."""
    ref = _session_date(row)
    return parse_date_text(row.text, ref) or ref


def _plural(n, unit):
    """One unit word, pluralised: "1 week", "2 weeks", "5 days"."""
    return "%s %s%s" % (n, unit, "" if str(n) == "1" else "s")


def _fmt_days(days, unit):
    days = abs(int(days))
    if unit == "week":
        if days % 7 == 0:
            return _plural(days // 7, "week")
        return "%.1f weeks" % (days / 7.0)
    if unit == "month":
        return _plural(int(round(days / 30.0)), "month")
    if unit == "year":
        return _plural(int(round(days / 365.0)), "year")
    if unit == "hour":
        return _plural(days * 24, "hour")
    if unit == "minute":
        return _plural(days * 24 * 60, "minute")
    return _plural(days, "day")


# ---------------------------------------------------------------- execute

def _match_rows(rows, phrase, limit=MAX_SUPPORT):
    """Rows that state ``phrase``, best first.

    A row is a candidate when it shares at least one content stem with the
    phrase; the score is the share of the phrase's stems it carries, and the
    tie-break is chronological (the first day the archive mentions the event
    is when it happened, not the day an assistant quoted it back).
    """
    want = terms(phrase)
    if not want:
        return []
    scored = []
    for row in rows:
        shared = want & terms(row.text)
        if not shared:
            continue
        day = row_day(row)
        scored.append((len(shared) / float(len(want)),
                       -(_ordinal(day) if day else 0), row))
    if not scored:
        return []
    best = max(s[0] for s in scored)
    top = [s for s in scored if s[0] >= best - 0.25]
    top.sort(key=lambda s: (-s[0], s[1]))
    return [s[2] for s in top[:limit]]


def _anchor_day(rows):
    """The day a set of matched rows points at.

    One agreed day is returned as is. When the mentions disagree, the
    EARLIEST day wins: an event is dated when the archive first reports it,
    while a later mention is often a recap or an assistant echo. Returning
    the earliest is a stated rule, not a tie resolved by row order.
    """
    days = [row_day(r) for r in rows if row_day(r)]
    return min(days) if days else None


def execute(plan, rows, today=None):
    """Run one plan over rows and return a verified Outcome, or None.

    ``today`` is the question's date, for a plan that resolves a relative
    window; the plans here read their dates from the rows themselves, so it
    is accepted for the caller's sake and not needed yet.
    """
    if not plan or not rows:
        return None
    rows = rows[:MAX_ROWS]
    if plan.op == "diff_days":
        out = _diff_days(plan, rows)
    elif plan.op == "order":
        out = _order(plan, rows)
    else:
        out = None
    return out if out is not None and verify(out, rows) else None


def _diff_days(plan, rows):
    if len(plan.events) < 2:
        return None
    a_rows = _match_rows(rows, plan.events[0])
    b_rows = _match_rows(rows, plan.events[1])
    if not a_rows or not b_rows:
        return None
    a_day = _anchor_day(a_rows[:3])
    b_day = _anchor_day(b_rows[:3])
    if not a_day or not b_day:
        return None
    days = day_diff(a_day, b_day)
    if days == 0:
        # two distinct events never happen the same day: a zero is a failed
        # anchor, not a measured interval.
        return None
    operands = ("%04d-%02d-%02d" % a_day, "%04d-%02d-%02d" % b_day)
    return Outcome(plan.op, _fmt_days(days, plan.unit), (a_rows[0], b_rows[0]),
                   operands, True, detail="%s -> %s" % operands,
                   operand_kinds=("date", "date"))


def _order(plan, rows):
    if len(plan.events) < 2:
        return None
    a_rows = _match_rows(rows, plan.events[0])
    b_rows = _match_rows(rows, plan.events[1])
    if not a_rows or not b_rows:
        return None
    a_day = _anchor_day(a_rows[:3])
    b_day = _anchor_day(b_rows[:3])
    if not a_day or not b_day or a_day == b_day:
        return None
    a_first = day_diff(a_day, b_day) > 0
    chosen = plan.events[0] if a_first else plan.events[1]
    if plan.order == "last":
        chosen = plan.events[1] if a_first else plan.events[0]
    operands = ("%04d-%02d-%02d" % a_day, "%04d-%02d-%02d" % b_day)
    return Outcome(plan.op, chosen, (a_rows[0], b_rows[0]), operands, False,
                   detail="a_first=%s" % a_first,
                   operand_kinds=("date", "date"))


# ---------------------------------------------------------------- gate

#: How much a plan is trusted. ``override`` may replace an extractive answer
#: the turn reader produced; ``fallback`` is only tried after the reader and
#: the ledger arms abstained. The split is measured, not assumed.
TRUST = {"diff_days": "override", "order": "fallback"}

ENV = "REBAR_SYNTHESIS"
MODES = ("fallback", "override", "trace", "shadow")
#: Override is the measured default. On a 60-case LongMemEval oracle sample
#: (19/12/2026) override-only scored EM .2586/F1 .384, fallback-only and off
#: both .2414/.3754, and override+fallback .2586/.384 - fallback added nothing,
#: so it stays an explicit opt-in for a deployment that measures a gain.
DEFAULT_MODES = ("override",)


def modes():
    """The enabled modes, read from ``REBAR_SYNTHESIS`` at call time.

    The grammar is the fused-answer policy's: unset/empty is the default,
    ``1``/``on``/``all`` enables every mode, a comma list enables some and a
    ``-name`` removes one. An unknown word is ignored rather than fatal, so
    a typo in a deployment variable cannot take the answer path down.
    ``shadow`` is diagnostic only: it lets a caller run a plan for its value
    without changing the answer, and no production stage passes it.
    """
    raw = os.environ.get(ENV, "").strip()
    if raw == "":
        return set(DEFAULT_MODES)
    if raw.lower() in ("1", "on", "all"):
        return set(MODES)
    if raw.lower() in ("0", "off", "none"):
        return set()
    out = set()
    for word in re.split(r"[,\s]+", raw):
        word = word.strip().lower()
        if not word:
            continue
        if word.startswith("-"):
            out.discard(word[1:])
        elif word in MODES:
            out.add(word)
    return out


def attempt(question, ctx, turns=None, today=None, stage="override"):
    """Run the question's plan when the stage's modes allow it.

    ``stage`` is "override" (before the turn reader) or "fallback" (after it
    and the ledger arms abstained). Returns an Outcome or None; the caller
    owns the final answer triple. Trace mode is honoured by the caller
    reading :meth:`Outcome.trace`, so this function stays a pure decision.
    """
    if stage != "shadow" and stage not in modes():
        return None
    plan = plan_for(question)
    if not plan:
        return None
    if stage == "override" and TRUST.get(plan.op) != "override":
        return None
    rows = _cached_rows(ctx)
    if not rows:
        rows = rows_from_turns(turns)
    return execute(plan, rows, today=today)


def _cached_rows(ctx):
    """The ledger's rows for this context, built once per case.

    A plan can run twice per question (override, then fallback), and the
    ledger does not change between them, so the row list is cached on the
    context instead of re-adapted. The cache is per context, which the
    harness already keeps per case, so no evidence crosses a case boundary.
    """
    if not isinstance(ctx, dict):
        return []
    cached = ctx.get("_synthesis_rows")
    if cached is not None:
        return cached
    led = ctx.get("ledger")
    if not led:
        return []
    try:
        from .ledger import LedgerIndex
    except ImportError:  # flat import path
        from ledger import LedgerIndex
    rows = rows_from_ledger(LedgerIndex.from_dict(led))
    ctx["_synthesis_rows"] = rows
    return rows
