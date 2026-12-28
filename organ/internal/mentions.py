"""Find typed mentions (numbers, money, dates, times, paths, ids, ...) in plain text.

Every candidate comes from a regex plus a builder that validates it. Candidates are
accepted longest-first, so a longer, more specific match wins over the tokens inside
it, and matches never overlap. Spans always satisfy text == source[start:end].
"""

from __future__ import annotations

import bisect
import datetime
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

KINDS = ("number", "percent", "money", "date", "time", "email", "url", "path", "quoted", "id")

# Tie-break between matches with identical spans: lower rank wins.
_RANK = {kind: rank for rank, kind in enumerate((
    "url", "email", "quoted", "money", "date", "time", "percent", "number", "path", "id",
))}

_EU_NUM = r"\d{1,3}(?:\.\d{3})+,\d+"  # 1.234,56: dot groups thousands, comma is the decimal
_NUM = _EU_NUM + r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
_CURRENCY_CODES = "USD|EUR|GBP|JPY"
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
# Longest names first so that "september" is not cut short to "sep".
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))


@dataclass(frozen=True)
class Mention:
    """One typed span of the scanned text. `text` is always source[start:end]."""

    kind: str
    text: str
    start: int
    end: int
    value: Any = None


_EU_FULL = re.compile(_EU_NUM)


def _num(literal: str) -> int | float:
    sign, body = ("-", literal[1:]) if literal.startswith("-") else ("", literal)
    if _EU_FULL.fullmatch(body):
        return float(sign + body.replace(".", "").replace(",", "."))
    plain = literal.replace(",", "")
    return float(plain) if "." in plain else int(plain)


def _trim_end(text: str, start: int, end: int, chars: str) -> int:
    while end > start and text[end - 1] in chars:
        end -= 1
    return end


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


# ---- builders: match -> (start, end, kind, value) or None when the match is rejected ----

def _b_url(m: re.Match[str]) -> tuple[int, int, str, str] | None:
    end = _trim_end(m.string, m.start(1), m.end(1), ".,;:!?)")
    if end == m.start(1):
        return None
    return m.start(), end, "url", m.string[m.start():end]


def _b_text(kind: str) -> Callable[[re.Match[str]], tuple[int, int, str, Any]]:
    def build(m: re.Match[str]) -> tuple[int, int, str, Any]:
        return m.start(), m.end(), kind, m.group(0)
    return build


def _b_quoted(m: re.Match[str]) -> tuple[int, int, str, Any]:
    return m.start(), m.end(), "quoted", m.group(1)


def _b_money_symbol(m: re.Match[str]) -> tuple[int, int, str, Any]:
    value = {"value": _num(m.group(2)), "unit": _CURRENCY_SYMBOLS[m.group(1)]}
    return m.start(), m.end(), "money", value


def _b_money_code(number_group: int, code_group: int) -> Callable[
        [re.Match[str]], tuple[int, int, str, Any]]:
    def build(m: re.Match[str]) -> tuple[int, int, str, Any]:
        value = {"value": _num(m.group(number_group)), "unit": m.group(code_group)}
        return m.start(), m.end(), "money", value
    return build


def _b_percent(m: re.Match[str]) -> tuple[int, int, str, Any]:
    return m.start(), m.end(), "percent", _num(m.group(1))


def _b_number(m: re.Match[str]) -> tuple[int, int, str, Any]:
    return m.start(), m.end(), "number", _num(m.group(0))


def _b_iso_date(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    iso = _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if iso is None:
        return None
    return m.start(), m.end(), "date", iso


def _b_day_first_date(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    iso = _iso(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    if iso is None:
        return None
    return m.start(), m.end(), "date", iso


def _b_month_first_date(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    iso = _iso(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
    if iso is None:
        return None
    return m.start(), m.end(), "date", iso


def _b_time24(m: re.Match[str]) -> tuple[int, int, str, Any]:
    return m.start(), m.end(), "time", f"{int(m.group(1)):02d}:{m.group(2)}"


def _b_time12(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    hour = int(m.group(1))
    if not 1 <= hour <= 12:
        return None
    minutes = m.group(2) or "00"
    meridiem = m.group(3).lower().replace(".", "")
    hour24 = hour % 12 + (12 if meridiem == "pm" else 0)
    return m.start(), m.end(), "time", f"{hour24:02d}:{minutes}"


def _b_abs_path(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    end = _trim_end(m.string, m.start(), m.end(), ".,;:!?")
    if end == m.start():
        return None
    return m.start(), end, "path", m.string[m.start():end]


def _b_rel_path(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    # A relative path only counts when its last segment is a file name with an extension.
    end = _trim_end(m.string, m.start(), m.end(), ".,;:!?")
    text = m.string[m.start():end]
    if not re.search(r"\.[A-Za-z][A-Za-z0-9]+$", text):
        return None
    return m.start(), end, "path", text


def _b_id(m: re.Match[str]) -> tuple[int, int, str, Any] | None:
    text = m.group(0)
    if not (re.search(r"[A-Za-z]", text) and re.search(r"[0-9]", text)):
        return None
    if re.fullmatch(r"\d+(?:st|nd|rd|th)", text, re.IGNORECASE):
        return None  # an ordinal is not an identifier
    if re.match(r"\d{4}-\d{2}-\d{2}", text):
        # A token that starts with an ISO date (2026-03-04T10) belongs to the date rule.
        return None
    return m.start(), m.end(), "id", text


_URL = re.compile(r"(?<![\w/])(?:https?://|ftp://|www\.)([^\s<>\"'`]+)")
_EMAIL = re.compile(
    r"(?<![\w.+%-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w@-])")
_QUOTED_DOUBLE = re.compile(r'"([^"\n]+)"')
_QUOTED_BACKTICK = re.compile(r"`([^`\n]+)`")
# An apostrophe inside a word (don't, cat's) is not a quote mark.
_QUOTED_SINGLE = re.compile(r"(?<!\w)'([^'\n]+)'(?!\w)")
_MONEY_SYMBOL = re.compile(rf"(?<!\w)([$€£¥])[ \t]?({_NUM})(?!\d)")
_MONEY_CODE_AFTER = re.compile(rf"(?<![\w.])({_NUM})[ \t]?({_CURRENCY_CODES})(?!\w)")
_MONEY_CODE_BEFORE = re.compile(rf"(?<!\w)({_CURRENCY_CODES})[ \t]?({_NUM})(?![\d])")
_ISO_DATE = re.compile(r"(?<![\w.-])(\d{4})-(\d{2})-(\d{2})(?!\d|-\d)")
_DAY_FIRST_DATE = re.compile(
    rf"(?<![\w.:/-])(\d{{1,2}})[ \t]+({_MONTH_RE})(?![a-z])[ \t]+(\d{{4}})(?!\d)", re.IGNORECASE)
_MONTH_FIRST_DATE = re.compile(
    rf"(?<![\w.:/-])({_MONTH_RE})(?![a-z])[ \t]+(\d{{1,2}}),?[ \t]+(\d{{4}})(?!\d)",
    re.IGNORECASE)
_TIME24 = re.compile(r"(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?(?![\d:])")
_TIME12 = re.compile(
    r"(?<![\w.:])(\d{1,2})(?::([0-5]\d))?[ \t]*(a\.m\.|p\.m\.|am|pm)(?![A-Za-z])", re.IGNORECASE)
_PERCENT = re.compile(rf"(?<![\w.])(-?(?:{_NUM}))%")
_NUMBER = re.compile(rf"(?<![\w.])-?(?:{_NUM})(?!\d)")
_ABS_PATH = re.compile(r"(?<![\w.~/%-])(?:~|\.{1,2})?(?:/[\w.@+~%-]+)+/?")
_REL_PATH = re.compile(r"(?<![\w.~/%-])[\w.@+%-]+(?:/[\w.@+%-]+)+")
_FILE = re.compile(
    r"(?<![\w./@%+-])[A-Za-z0-9_][\w-]*(?:\.[A-Za-z0-9_-]+)*\.[A-Za-z][A-Za-z0-9]+(?![\w/-])")
# names as code writes them: camelCase, PascalCase with a second capital, snake_case
_CODE_NAME = re.compile(r"(?<![\w.-])(?:[a-z]+(?:[A-Z][a-z0-9]*)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+)(?![\w-])")
_ID = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*(?![A-Za-z0-9_])")

_RULES: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], Any]], ...] = (
    (_URL, _b_url),
    (_CODE_NAME, _b_text("id")),
    (_EMAIL, _b_text("email")),
    (_QUOTED_DOUBLE, _b_quoted),
    (_QUOTED_BACKTICK, _b_quoted),
    (_QUOTED_SINGLE, _b_quoted),
    (_MONEY_SYMBOL, _b_money_symbol),
    (_MONEY_CODE_AFTER, _b_money_code(1, 2)),
    (_MONEY_CODE_BEFORE, _b_money_code(2, 1)),
    (_ISO_DATE, _b_iso_date),
    (_DAY_FIRST_DATE, _b_day_first_date),
    (_MONTH_FIRST_DATE, _b_month_first_date),
    (_TIME24, _b_time24),
    (_TIME12, _b_time12),
    (_PERCENT, _b_percent),
    (_NUMBER, _b_number),
    (_ABS_PATH, _b_abs_path),
    (_REL_PATH, _b_rel_path),
    (_FILE, _b_text("path")),
    (_ID, _b_id),
)


def scan(text: str) -> list[Mention]:
    """Return non-overlapping mentions of `text`, sorted by start offset."""
    candidates: list[tuple[int, int, int, int, str, Any]] = []
    for pattern, build in _RULES:
        for match in pattern.finditer(text):
            built = build(match)
            if built is None:
                continue
            start, end, kind, value = built
            candidates.append((-(end - start), _RANK[kind], start, end, kind, value))
    candidates.sort(key=lambda c: c[:4])

    # Accepted spans are disjoint, so sorted by start they are also sorted by end.
    starts: list[int] = []
    ends: list[int] = []
    accepted: list[Mention] = []
    for _, _, start, end, kind, value in candidates:
        index = bisect.bisect_left(starts, end)
        if index > 0 and ends[index - 1] > start:
            continue
        starts.insert(index, start)
        ends.insert(index, end)
        accepted.insert(index, Mention(kind, text[start:end], start, end, value))
    return accepted
