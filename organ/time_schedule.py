"""Time & Schedule Organ.

Parse dates, times, time ranges, relative dates and schedule expressions;
normalize intervals; bind events to times across OCR rows/cells; answer
time/date/schedule questions. Pure and deterministic: everything here takes
text, OCR rows or an optional ``now`` anchor and returns a structured answer
or a grounded abstention - no Tesseract, no vision encoder, no wall clock
unless the caller asks for one.

The reading rules reuse the schedule heuristics in ``organ/visual_reader``
(``_merge_time_range``, ``_time_for_event``, ``_event_at_time``) but expose
them behind stable, argument-explicit APIs instead of tuple-packed private
helpers.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrLine

# ---------------------------------------------------------------------------
# Parsed structures
# ---------------------------------------------------------------------------


@dataclass
class TimeExpr:
    """One parsed time/date/range expression.

    ``kind`` is ``time`` | ``date`` | ``datetime`` | ``range`` | ``relative``
    | ``weekday``. ``raw`` is the original substring. ``value`` holds the
    parsed anchor(s) as datetime/date/time where a single point is resolved,
    and ``parts`` the component pieces before resolution. ``unresolved`` is
    True when the text names a time but no exact instant can be fixed without
    a caller-supplied ``now`` (e.g. a bare weekday or "tomorrow").
    """

    kind: str
    raw: str
    value: Optional[object] = None
    start: Optional[object] = None
    end: Optional[object] = None
    parts: Dict[str, Any] = field(default_factory=dict)
    unresolved: bool = False
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "kind": self.kind,
            "raw": self.raw,
            "unresolved": self.unresolved,
            "confidence": round(self.confidence, 4),
        }
        if self.value is not None:
            out["value"] = _iso(self.value)
        if self.start is not None:
            out["start"] = _iso(self.start)
        if self.end is not None:
            out["end"] = _iso(self.end)
        if self.parts:
            out["parts"] = self.parts
        return out


# ---------------------------------------------------------------------------
# Tokenizers and low-level matchers
# ---------------------------------------------------------------------------

# Matches the reader's time form: "11:14", "11:14 a.m.", "2.00 to 5.00".
# A bare "3 pm" is handled separately in _parse_clock.
_TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}(?:\s*[ap]\.?m\.?)?\b", re.I)

_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s*\d{2,4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s*\d{2,4})",
    re.I)

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})

_WEEKDAYS = {d.lower(): i for i, d in enumerate(
    ("monday", "tuesday", "wednesday", "thursday",
     "friday", "saturday", "sunday"))}
_WEEKDAY_ABBR = {d[:3].lower(): i for i, d in enumerate(
    ("monday", "tuesday", "wednesday", "thursday",
     "friday", "saturday", "sunday"))}

_RELATIVE_UNITS = {
    "today": ("days", 0),
    "tonight": ("days", 0),
    "tomorrow": ("days", 1),
    "yesterday": ("days", -1),
    "next": ("unit", 1),
    "last": ("unit", -1),
    "now": ("now", 0),
}

_RANGE_SEPS = (" to ", " until ", " through ", " - ", "–", "—", "..")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _iso(v: object) -> str:
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, time):
        return v.isoformat()
    return str(v)


def _now_datetime(now: Optional[object]) -> datetime:
    if now is None:
        return datetime.now()
    if isinstance(now, datetime):
        return now
    if isinstance(now, date):
        return datetime.combine(now, time(0, 0))
    raise TypeError(f"unsupported now anchor: {type(now)!r}")


# ---------------------------------------------------------------------------
# Core parsing
# ---------------------------------------------------------------------------


def _parse_clock(txt: str) -> Optional[time]:
    """Parse a clock expression like '11:14', '11.14', '11:14:30',
    '11:14 a.m.', '3 pm'."""
    s = _norm(txt)
    m = re.match(r"^(\d{1,2})[:.](\d{2})(?::(\d{2}))?(?:\s*([ap])\.?m\.?)?$", s, re.I)
    if m:
        h, mi, sec, mer = int(m.group(1)), int(m.group(2)), \
            int(m.group(3) or 0), (m.group(4) or "").lower()
        if mer == "p" and h < 12:
            h += 12
        if mer == "a" and h == 12:
            h = 0
        if h > 23 or mi > 59 or sec > 59:
            return None
        return time(h, mi, sec)
    m = re.match(r"^(\d{1,2})\s*([ap])\.?m\.?$", s, re.I)
    if m:
        h, mer = int(m.group(1)), m.group(2).lower()
        if h < 1 or h > 12:
            return None
        h = h % 12
        if mer == "p":
            h += 12
        return time(h, 0, 0)
    return None


def _parse_date(txt: str) -> Optional[date]:
    """Parse an absolute date: 2024-06-05, 05/06/2024, 5 Jun 2024, Jun 5, 2024.

    Ambiguous all-numeric day/month is resolved day-first (05/06/2024 ->
    May 6); the day-first convention is a documented assumption, not a guess.
    """
    s = _norm(txt)
    m = re.match(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$", s)
    if m:
        y, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return date(y, a, b)
        except ValueError:
            return None
    m = re.match(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})$", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 70 else 1900
        try:
            return date(y, a, b)
        except ValueError:
            try:
                return date(y, b, a)
            except ValueError:
                return None
    m = re.match(r"^(\d{1,2})\s+([a-z]+)\.?,?\s*(\d{2,4})$", s, re.I)
    if m:
        d, mon, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        if mon not in _MONTHS:
            return None
        if y < 100:
            y += 2000 if y < 70 else 1900
        try:
            return date(y, _MONTHS[mon], d)
        except ValueError:
            return None
    m = re.match(r"^([a-z]+)\.?\s+(\d{1,2}),?\s*(\d{2,4})$", s, re.I)
    if m:
        mon, d, y = m.group(1).lower(), int(m.group(2)), int(m.group(3))
        if mon not in _MONTHS:
            return None
        if y < 100:
            y += 2000 if y < 70 else 1900
        try:
            return date(y, _MONTHS[mon], d)
        except ValueError:
            return None
    return None


def parse_time_expression(text: str, now: Optional[object] = None) -> Optional[TimeExpr]:
    """Parse one time/date/range/relative expression from ``text``.

    Returns a :class:`TimeExpr` or ``None`` when the text carries no
    recognizable time/date signal. ``now`` anchors relative expressions; when
    it is omitted the real wall clock is used, which makes relative parsing
    non-deterministic - pass ``now`` for reproducible output.
    """
    s = _norm(text)
    if not s:
        return None

    low = s.lower()

    # Bare weekday, possibly with "next"/"last".
    m = re.match(r"^(next|last)\s+([a-z]+)$", low)
    if m:
        wd = m.group(2)[:3]
        if wd in _WEEKDAY_ABBR:
            return TimeExpr("weekday", s, parts={
                "direction": m.group(1), "weekday": wd,
            }, unresolved=True, confidence=0.9)
    if low in _WEEKDAYS or low in _WEEKDAY_ABBR:
        return TimeExpr("weekday", s, parts={"weekday": low[:3]},
                        unresolved=True, confidence=0.9)

    # Relative day.
    if low in _RELATIVE_UNITS:
        unit, delta = _RELATIVE_UNITS[low]
        anchor = _now_datetime(now)
        if unit == "now":
            return TimeExpr("relative", s, value=anchor,
                            parts={"unit": low, "delta_days": 0})
        # Day-relative tokens resolve to a date (not a datetime).
        return TimeExpr("relative", s, value=(anchor + timedelta(days=delta)).date(),
                        parts={"unit": low, "delta_days": delta})

    # Range: split on the longest separator present.
    for sep in sorted(_RANGE_SEPS, key=len, reverse=True):
        if sep in s:
            first, second = s.split(sep, 1)
            a = parse_time_expression(first.strip(), now=now)
            b = parse_time_expression(second.strip(), now=now)
            if a is not None and b is not None:
                return TimeExpr("range", s, start=_expr_point(a),
                                end=_expr_point(b),
                                parts={"first": a.to_dict(), "second": b.to_dict()},
                                unresolved=a.unresolved or b.unresolved,
                                confidence=min(a.confidence, b.confidence))
            # One side parsed: still a range if one side is a bare time.
            return None

    # "at 3pm", "on June 5".
    m = re.match(r"^(?:at|on|from|by|before|after)\s+(.+)$", s, re.I)
    if m:
        sub = parse_time_expression(m.group(1).strip(), now=now)
        if sub is not None:
            return sub

    # Full date+time.
    m = re.match(r"^(.+?)\s+(at\s+)?(.+)$", s)
    if m and _DATE_RE.search(m.group(1)) and _TIME_RE.search(m.group(3)):
        d = _parse_date(m.group(1))
        t = _parse_clock(m.group(3))
        if d is not None and t is not None:
            return TimeExpr("datetime", s,
                            value=datetime.combine(d, t),
                            parts={"date": _iso(d), "time": _iso(t)})

    # Bare clock.
    t = _parse_clock(s)
    if t is not None:
        return TimeExpr("time", s, value=t, parts={"hour": t.hour, "minute": t.minute})

    # Bare date.
    d = _parse_date(s)
    if d is not None:
        return TimeExpr("date", s, value=d,
                        parts={"year": d.year, "month": d.month, "day": d.day})

    return None


def _expr_point(e: TimeExpr) -> Optional[object]:
    """A single anchor for an expression, resolving ranges to their start."""
    if e.value is not None:
        return e.value
    if e.start is not None:
        return e.start
    return None


# ---------------------------------------------------------------------------
# Interval normalization and algebra
# ---------------------------------------------------------------------------


@dataclass
class Interval:
    start: object
    end: object
    kind: str = "interval"

    @property
    def duration(self) -> Optional[timedelta]:
        a, b = _as_datetime(self.start), _as_datetime(self.end)
        if a is None or b is None:
            return None
        return b - a

    def overlaps(self, other: "Interval") -> bool:
        a, b = _as_datetime(self.start), _as_datetime(self.end)
        c, d = _as_datetime(other.start), _as_datetime(other.end)
        if any(x is None for x in (a, b, c, d)):
            return False
        return a < d and c < b

    def contains(self, point: object) -> bool:
        a, b = _as_datetime(self.start), _as_datetime(self.end)
        p = _as_datetime(point)
        if a is None or b is None or p is None:
            return False
        return a <= p < b

    def to_dict(self) -> Dict[str, Any]:
        dur = self.duration
        return {
            "kind": self.kind,
            "start": _iso(self.start),
            "end": _iso(self.end),
            "duration_minutes": round(dur.total_seconds() / 60.0, 2)
            if dur is not None else None,
        }


def _as_datetime(v: object) -> Optional[datetime]:
    if isinstance(v, datetime):
        return v
    if isinstance(v, date):
        return datetime.combine(v, time(0, 0))
    if isinstance(v, time):
        return datetime.combine(date(2000, 1, 1), v)
    return None


def normalize_time_interval(start: object, end: object) -> Interval:
    """Normalize a (start, end) pair into a canonical :class:`Interval`.

    Accepts datetime, date or time on either side. The endpoint values are
    preserved as given (a ``time`` stays a ``time``); ordering compares them
    on a common datetime projection so ``start <= end`` holds. Duration is
    computed on that projection.
    """
    a, b = _as_datetime(start), _as_datetime(end)
    if a is None or b is None:
        raise TypeError("interval endpoints must be datetime/date/time")
    if a > b:
        start, end = end, start
    return Interval(start, end)


def intervals_overlap(a: Interval, b: Interval) -> bool:
    """Convenience alias for ``a.overlaps(b)``."""
    return a.overlaps(b)


def interval_contains(a: Interval, point: object) -> bool:
    """Convenience alias for ``a.contains(point)``."""
    return a.contains(point)


def merge_overlapping(intervals: Sequence[Interval]) -> List[Interval]:
    """Merge a sequence of intervals into disjoint, ordered merged intervals."""
    ordered = sorted(
        [i for i in intervals],
        key=lambda x: (_as_datetime(x.start), _as_datetime(x.end)))
    merged: List[Interval] = []
    for iv in ordered:
        if not merged or not iv.overlaps(merged[-1]) \
                and not _touches(merged[-1], iv):
            merged.append(iv)
            continue
        last = merged[-1]
        if _as_datetime(iv.end) > _as_datetime(last.end):
            merged[-1] = Interval(last.start, iv.end, kind=last.kind)
    return merged


def _touches(a: Interval, b: Interval) -> bool:
    return _as_datetime(a.end) == _as_datetime(b.start)


# ---------------------------------------------------------------------------
# Schedule binding across OCR rows/cells
# ---------------------------------------------------------------------------


def _content_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[A-Za-z0-9]+", (text or "").lower())
            if len(t) > 1]


def _merge_time_range(first: str, second: str) -> str:
    mer = re.search(r"[ap]\.?m\.?$", second, re.I)
    if mer and not re.search(r"[ap]\.?m\.?$", first, re.I):
        first = first + mer.group(0)
    return f"{first} to {second}"


def bind_schedule(rows_or_ocr: object, question: str) -> Optional[Dict[str, Any]]:
    """Bind events to times across OCR rows/cells.

    ``rows_or_ocr`` is an :class:`OcrResult` (its ``.lines`` are used) or a
    sequence of :class:`OcrLine`. ``question`` names either an event ("What
    time is the keynote?") or a time ("What session is at 2 to 5?").

    Returns a dict with ``answer``, ``kind`` and ``cites``, or ``None`` when
    no event/time can be grounded (a genuine abstention).
    """
    rows = _coerce_rows(rows_or_ocr)
    if not rows:
        return None
    q_toks = _content_tokens(question)

    # Asked about a stated time -> find the event beside it.
    asked_times = _TIME_RE.findall(question)
    if asked_times:
        ev = _event_at_time(rows, question)
        if ev is not None:
            return ev

    # Asked about an event -> find the time beside it.
    if q_toks:
        ev = _time_for_event(rows, q_toks, question)
        if ev is not None:
            return ev

    return None


def _coerce_rows(rows_or_ocr: object) -> List[OcrLine]:
    if rows_or_ocr is None:
        return []
    lines = getattr(rows_or_ocr, "lines", rows_or_ocr)
    if lines is None:
        return []
    return list(lines)


def _time_for_event(rows: Sequence[OcrLine], q_toks: Sequence[str],
                    question: str) -> Optional[Dict[str, Any]]:
    qset = set(q_toks)
    event_rows = [i for i, ln in enumerate(rows)
                  if qset & set(_content_tokens(ln.text))]
    if not event_rows:
        return None
    event_rows.sort(key=lambda i: (-len(qset & set(_content_tokens(rows[i].text))), i))
    anchor_event = event_rows[0]
    times: List[Tuple[int, str]] = []
    for i, ln in enumerate(rows):
        for mt in _TIME_RE.finditer(ln.text):
            times.append((i, mt.group(0)))
    if not times:
        return None
    dist = lambda i: abs(i - anchor_event)  # noqa: E731
    anchor = min(times, key=lambda t: (dist(t[0]), t[0]))
    window = [(i, t) for i, t in times if abs(i - anchor_event) <= 2]
    if not window:
        return None
    window.sort(key=lambda t: (t[0], t[1]))
    span = anchor[1]
    if len(window) >= 2:
        others = [t for _i, t in window if t != anchor[1]]
        if others:
            second = others[0]
            first = anchor[1]
            if second < first:
                first, second = second, first
            span = _merge_time_range(first, second)
    if re.search(r"\b(?:close|closing|end|ends|until)\b", question, re.I) \
            and len(window) >= 2:
        span = window[-1][1]
    if re.search(r"\b(?:open|opening|start|starts|from)\b", question, re.I):
        span = window[0][1]
    rows_used = sorted({i for i, _t in window})
    cites = [{"source": f"image:ocr:L{rows[i].line_index}", "text": rows[i].text}
             for i in rows_used[:4]]
    return {"answer": span, "kind": "ocr_schedule_time", "cites": cites}


def _event_at_time(rows: Sequence[OcrLine], asked: str) -> Optional[Dict[str, Any]]:
    asked_times = _TIME_RE.findall(asked)
    if not asked_times:
        return None
    asked_digits = [tuple(re.findall(r"\d+", t)) for t in asked_times]

    def matches(i: int) -> int:
        row_digits = [tuple(re.findall(r"\d+", t))
                      for t in _TIME_RE.findall(rows[i].text)]
        return sum(1 for d in asked_digits if d in row_digits)

    hit_rows = [i for i in range(len(rows)) if matches(i) == len(asked_digits)]
    if not hit_rows:
        hit_rows = [i for i in range(len(rows)) if matches(i)]
    if not hit_rows:
        return None
    hit_rows.sort(key=lambda i: (-matches(i), i))
    for i in hit_rows:
        rest = _TIME_RE.sub(" ", rows[i].text)
        rest = re.sub(r"\b(?:to|from|at|until|-|–)\b", " ", rest)
        rest = _norm(re.sub(r"\s+", " ", rest))
        rest = re.sub(r"^[.,;:)\]]+\s*", "", rest)
        if len(_content_tokens(rest)) >= 2:
            return {"answer": rest, "kind": "ocr_schedule_event",
                    "cites": [{"source": f"image:ocr:L{rows[i].line_index}",
                               "text": rows[i].text}]}
    for i in hit_rows:
        for j in (i + 1, i - 1):
            if 0 <= j < len(rows) and not _TIME_RE.fullmatch(rows[j].text.strip()) \
                    and len(_content_tokens(rows[j].text)) >= 2:
                return {"answer": _norm(rows[j].text), "kind": "ocr_schedule_event",
                        "cites": [{"source": f"image:ocr:L{rows[j].line_index}",
                                   "text": rows[j].text}]}
    return None


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------


def answer_time_question(question: str, rows_or_ocr: Optional[object] = None,
                         now: Optional[object] = None) -> Optional[Dict[str, Any]]:
    """Answer a time/date/schedule question, optionally grounded in OCR.

    Resolution order: a direct date/time expression in the question (e.g.
    "What day is tomorrow?"), then OCR binding when ``rows_or_ocr`` is given.
    Returns a dict with ``answer`` and ``kind``, or ``None`` to abstain.
    """
    # Relative/absolute expression embedded in the question.
    low = question.lower()
    if re.search(r"\b(?:today|tomorrow|yesterday|next|last)\b", low) \
            or _DATE_RE.search(question) or _TIME_RE.search(question):
        # "What day is tomorrow?" -> resolve the relative token.
        for token in ("tomorrow", "yesterday", "today"):
            if token in low:
                expr = parse_time_expression(token, now=now)
                if expr is not None and expr.value is not None:
                    return {"answer": _iso(expr.value),
                            "kind": "relative_date", "expr": expr.to_dict()}
        # A bare date/time in the question is the answer itself.
        expr = parse_time_expression(question, now=now)
        if expr is not None and expr.value is not None:
            return {"answer": _iso(expr.value),
                    "kind": expr.kind, "expr": expr.to_dict()}
    if rows_or_ocr is not None:
        bound = bind_schedule(rows_or_ocr, question)
        if bound is not None:
            return bound
    return None
