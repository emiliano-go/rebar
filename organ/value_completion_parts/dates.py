"""Date and time candidates: mentions, relative dates, schema formats."""
import re
from typing import Any

from organ.call_binder import month_spans
from organ.value_completion_parts.common import (Candidate, _decl_text, _family,
                                                 _looks_temporal, _type_of)
from organ.value_completion_parts.numbers import _first_number


# ---------------------------------------------------------------------------
# dates and times
# ---------------------------------------------------------------------------

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7,
    "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
#: Two-digit years below the pivot are 20xx, above it 19xx.
_YEAR_PIVOT = 50


def _two_digit_year(year: int) -> int:
    if year >= 100:
        return year
    return 2000 + year if year < _YEAR_PIVOT else 1900 + year


def _date_mentions(text: str) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[int, int]] = set()

    def add(year, month, day, start, end, surface):
        if not (1 <= month <= 12 and 1 <= day <= 31):
            return
        if year is not None:
            year = _two_digit_year(int(year))
        key = (start, end)
        if key in seen:
            return
        seen.add(key)
        out.append({"year": year, "month": month, "day": day,
                    "start": start, "end": end, "surface": surface})

    # ISO / slash numeric forms first (they carry the order explicitly)
    for m in re.finditer(
            r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b", text):
        add(m.group("y"), int(m.group("m")), int(m.group("d")),
            m.start(), m.end(), m.group(0))
    for m in re.finditer(
            r"\b(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<y>\d{2,4})\b", text):
        a, b = int(m.group("a")), int(m.group("b"))
        # day/month order when the first number cannot be a month
        month, day = (b, a) if a > 12 else (a, b)
        add(m.group("y"), month, day, m.start(), m.end(), m.group(0))
    # ordinal day of a year: "the 333rd day of 2022"
    for m in re.finditer(
            r"\b(?P<d>\d{1,3})(?:st|nd|rd|th)?\s+day\s+of\s+(?P<y>\d{4})\b",
            text, re.I):
        import datetime as _dt
        day_of_year = int(m.group("d"))
        year = int(m.group("y"))
        if 1 <= day_of_year <= 366:
            day = _dt.date(year, 1, 1) + _dt.timedelta(days=day_of_year - 1)
            add(year, day.month, day.day, m.start(), m.end(), m.group(0))
    # month-name forms: "September 29, 2028", "29th of September, 2028"
    month_first = re.compile(
        r"\b(?P<mon>%s)\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?(?!\d)"
        r"(?:\s*,?\s*(?P<y>\d{4}))?" % _MONTH_RE, re.I)
    day_first = re.compile(
        r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>%s)\.?"
        r"(?:\s*,?\s*(?P<y>\d{4}))?" % _MONTH_RE, re.I)
    for pattern in (month_first, day_first):
        for m in pattern.finditer(text):
            add(m.group("y"), _MONTHS[m.group("mon").lower()],
                int(m.group("d")), m.start(), m.end(), m.group(0))
    # month alone: a month field takes it, a date needs a day
    for m in month_spans(text):
        _kind, surface, start, end, _score = m
        if (start, end) not in seen:
            seen.add((start, end))
            out.append({"year": None, "month": _MONTHS[surface.lower()],
                        "day": None, "start": start, "end": end,
                        "surface": surface})
    out.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    return out


def _time_mentions(text: str) -> list[dict]:
    out: list[dict] = []
    for m in re.finditer(
            r"\b(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*"
            r"(?P<ap>a\.?\s?m\.?|p\.?\s?m\.?)(?![a-z])",
            text, re.I):
        hour = int(m.group("h")) % 12
        minute = int(m.group("m") or 0)
        if m.group("ap").lower().startswith("p"):
            hour += 12
        out.append({"hour": hour, "minute": minute, "start": m.start(),
                    "end": m.end(), "surface": m.group(0)})
    for m in re.finditer(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})\b", text):
        hour, minute = int(m.group("h")), int(m.group("m"))
        if hour <= 23 and minute <= 59 and not any(
                x["start"] <= m.start() < x["end"] for x in out):
            out.append({"hour": hour, "minute": minute, "start": m.start(),
                        "end": m.end(), "surface": m.group(0)})
    return out


def _date_output_format(field: str, decl: Any) -> str:
    text = _decl_text(field, decl)
    typ = _type_of(decl)
    if "epoch" in text or "unix" in text:
        return "epoch"
    if re.search(r"\b\d{1,2}:\d{2}\b", text) and not re.search(
            r"year|month|day|date", text):
        return "time"
    if re.search(r"yyyy[-/]mm[-/]dd", text):
        return "ymd" if "/" not in re.search(
            r"yyyy[-/]mm[-/]dd", text).group(0) else "ymd_slash"
    if re.search(r"mm[/-]dd[/-]yyyy", text):
        return "mdy_slash"
    if re.search(r"dd[/-]mm[/-]yyyy", text):
        return "dmy_slash"
    if "datetime" in text or "timestamp" in text or typ == "integer":
        return "datetime"
    return "ymd"


def _render_date(mention: dict, fmt: str) -> Any:
    year = mention["year"]
    month = mention["month"]
    day = mention["day"]
    if fmt == "epoch":
        if year is None or day is None:
            return None
        import datetime as _dt
        return int(_dt.datetime(year, month, day, tzinfo=_dt.timezone.utc).timestamp())
    if fmt == "time":
        return None
    if day is None:
        if fmt == "ymd":
            return "%04d-%02d" % (year, month) if year else "%02d" % month
        return None
    if fmt == "ymd":
        return "%04d-%02d-%02d" % (year, month, day) if year else \
            "%02d-%02d" % (month, day)
    if fmt == "ymd_slash":
        return "%04d/%02d/%02d" % (year, month, day) if year else \
            "%02d/%02d" % (month, day)
    if fmt == "mdy_slash":
        return "%02d/%02d/%04d" % (month, day, year) if year else \
            "%02d/%02d" % (month, day)
    if fmt == "dmy_slash":
        return "%02d/%02d/%04d" % (day, month, year) if year else \
            "%02d/%02d" % (day, month)
    if fmt == "datetime":
        return "%04d-%02d-%02dT00:00:00" % (year, month, day) if year else None
    return None


def _date_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    family = _family(decl)
    temporal = _looks_temporal(field, decl)
    dates = _date_mentions(text)
    dates = dates + _relative_dates(text, dates)
    times = _time_mentions(text)
    if not dates and not times:
        return []
    if not temporal and family not in ("string", "any", "other", "integer"):
        return []
    fmt = _date_output_format(field, decl)
    out: list[Candidate] = []
    for mention in dates:
        rendered = _render_date(mention, fmt)
        if rendered is None and mention["year"] is not None:
            rendered = _render_date({**mention, "year": mention["year"]},
                                    "ymd" if family != "integer" else "epoch")
        if rendered is None:
            continue
        # a date field written as an integer wants the epoch form
        if family == "integer" and not isinstance(rendered, int):
            continue
        out.append(Candidate(
            value=rendered,
            mode="date",
            span=(mention["start"], mention["end"]),
            surface=mention["surface"],
            score=1.0 + (0.2 if mention["year"] is not None else 0.0),
            meta={"has_year": mention["year"] is not None,
                  "day": mention["day"] is not None}))
        # a datetime is also a valid whole-day date
        if fmt == "datetime" and family != "integer":
            out.append(Candidate(
                value="%04d-%02d-%02d" % (mention["year"], mention["month"],
                                          mention["day"])
                if mention["year"] and mention["day"] else None,
                mode="date", span=(mention["start"], mention["end"]),
                surface=mention["surface"], score=0.9,
                meta={"has_year": bool(mention["year"]), "day": True}))
    for mention in times:
        if family == "integer":
            # an hour argument ("at 11 PM") is the hour, 23
            out.append(Candidate(value=mention["hour"], mode="time",
                                 span=(mention["start"], mention["end"]),
                                 surface=mention["surface"], score=1.0,
                                 meta={"hour": mention["hour"]}))
        else:
            out.append(Candidate(
                value="%02d:%02d" % (mention["hour"], mention["minute"]),
                mode="time", span=(mention["start"], mention["end"]),
                surface=mention["surface"], score=1.0, meta={}))
    return [c for c in out if c.value is not None]


def _relative_dates(text: str, dates: list[dict]) -> list[dict]:
    """'ten days after July 10, 2029' -> 2029-07-20 (a derived date)."""
    import datetime as _dt
    out: list[dict] = []
    for m in re.finditer(
            r"(?P<n>[^,;.]{1,30}?)\s+(?P<unit>days?|weeks?|months?|years?)\s+"
            r"(?P<dir>after|before|later than|earlier than)\s+", text, re.I):
        amount = _first_number(m.group("n"))
        if amount is None:
            continue
        base = next((d for d in dates if d["start"] >= m.end()
                     and d["year"] and d["day"]), None)
        if base is None:
            continue
        try:
            day = _dt.date(base["year"], base["month"], base["day"])
        except ValueError:
            continue
        unit = m.group("unit").lower().rstrip("s")
        sign = -1 if m.group("dir").lower() in ("before", "earlier than") else 1
        n = int(round(amount)) * sign
        if unit == "day":
            day += _dt.timedelta(days=n)
        elif unit == "week":
            day += _dt.timedelta(weeks=n)
        elif unit == "month":
            month = day.month - 1 + n
            year = day.year + month // 12
            month = month % 12 + 1
            import calendar
            day = _dt.date(year, month, min(day.day,
                                           calendar.monthrange(year, month)[1]))
        else:
            day = day.replace(year=day.year + n)
        out.append({"year": day.year, "month": day.month, "day": day.day,
                    "start": m.start(), "end": base["end"],
                    "surface": text[m.start():base["end"]]})
    return out
