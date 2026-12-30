"""A table in a picture, read as rows: which lines line up under a header, and sums, counts and gaps
over them. Everything stated is a line of the picture; what does not read as a table is None.
"""
from __future__ import annotations

from core_py import attest
from core_py.voice_lines import say
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_MONEY = re.compile(r"(?:(?P<code>[A-Z]{3}|[$€£])\s*)?(?P<n>\d[\d,]*\.\d{1,2})\b")
_DATE = re.compile(r"\b(?:\d{4}-\d\d-\d\d|\d{1,2}[/.]\d{1,2}[/.]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?"
                   r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?:\s+\d{4})?)\b", re.I)
_LACKS = re.compile(r"\b(?:no|without(?: an?| any)?|missing(?: an?| the| its)?|lacks?(?: an?)?|empty|blank)\s+(date|amount|price)\b", re.I)
_ROWS = re.compile(r"\bhow many (?:rows|lines|entries|items|records)\b", re.I)
_SUM = re.compile(r"\b(?:total|sum|how much|altogether|spent|cost)\b", re.I)
MIN_ROWS = 3


@dataclass(frozen=True)
class Row:
    name: str
    amount: float | None
    code: str
    date: str
    text: str


def rows(lines: Sequence[Any]) -> list[Row]:
    """The longest run of lines that start at the same place and mostly carry an amount."""
    best: list[Any] = []
    for start in lines:
        left, high = start.bbox[0], max(1, start.bbox[3])
        column = sorted((ln for ln in lines if abs(ln.bbox[0] - left) <= high * 0.4), key=lambda ln: ln.bbox[1])
        run: list[Any] = []
        for ln in column:
            if _MONEY.search(ln.text) and re.match(r"\s*[A-Za-z]", ln.text):
                if run and ln.bbox[1] - run[-1].bbox[1] > 5 * high:
                    run = []
                run.append(ln)
                if len(run) > len(best):
                    best = list(run)
    if len(best) < MIN_ROWS:
        return []
    out = []
    for ln in best:
        money, day = _MONEY.search(ln.text), _DATE.search(ln.text)
        out.append(Row(ln.text[:money.start()].strip(" :-|"), float(money["n"].replace(",", "")), money["code"] or "",
                       day.group(0) if day else "", ln.text))
    return out


def _seen(value: Any) -> str:
    return attest.read("document", str(value))


def answer(question: str, lines: Sequence[Any]) -> tuple[str, list[str]] | None:
    """(the answer, the lines it rests on) for a question a table settles, else None."""
    lacks, count, total = _LACKS.search(question), _ROWS.search(question), _SUM.search(question)
    if not (lacks or count or total):
        return None
    table = rows(lines)
    if not table:
        return None
    said = set(re.findall(r"[a-z]+", question.lower()))
    said |= {w.rstrip("s") for w in said}
    named = [r for r in table if r.name and set(re.findall(r"[a-z]+", r.name.lower())) <= said]
    if lacks:
        gap = [r for r in table if not (r.date if lacks.group(1).lower() == "date" else r.amount)]
        if not gap:
            return say(None, "picture.rows_all"), [r.text for r in table]
        return say(None, "picture.row_lacks" if len(gap) == 1 else "picture.rows_lack", count=_seen(len(gap)),
                   what=_seen(lacks.group(1).lower()), rows="; ".join(r.text for r in gap)), [r.text for r in gap]
    chosen = named or table
    about = {"count": _seen(len(chosen)), "what": _seen(named[0].name) if named else ""}
    if count:
        return say(None, "picture.rows_of" if named else "picture.rows", **about), [r.text for r in chosen]
    if not named and not re.search(r"\b(?:whole|table|all|everything|total|altogether)\b", question, re.I):
        return None
    codes = {r.code for r in chosen if r.code}
    attest.total([r.amount for r in chosen])
    value = "%.2f" % sum(r.amount for r in chosen)
    return say(None, "picture.sum_of" if named else "picture.sum", total=value,
               **{**about, "code": _seen(codes.pop()) + " " if len(codes) == 1 else ""}), [r.text for r in chosen]
