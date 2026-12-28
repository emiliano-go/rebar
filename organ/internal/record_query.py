"""A phrase about the records becomes a number: "my average invoice", "expenses in November",
"what Acme owes", "overdue invoices over 500".

Every word of the phrase has to be placed (table, measure, state, customer, period, amount);
one that cannot be placed means the phrase is not understood, never a guess.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

MONTHS = ("january february march april may june july august september october november "
          "december").split()
_TABLES = {"invoice": "invoices", "invoices": "invoices", "bill": "invoices", "bills": "invoices",
           "expense": "expenses", "expenses": "expenses", "spending": "expenses",
           "costs": "expenses", "spend": "expenses", "spent": "expenses", "quote": "quotes",
           "quotes": "quotes"}
_MEASURES = {"total": "sum", "sum": "sum", "amount": "sum", "value": "sum", "average": "average",
             "mean": "average", "avg": "average", "number": "count", "count": "count",
             "largest": "max", "biggest": "max", "highest": "max", "smallest": "min",
             "lowest": "min"}
_STATES = {"overdue": "overdue", "late": "overdue", "unpaid": "open", "outstanding": "open",
           "open": "open", "owing": "open", "owes": "open", "owe": "open", "paid": "paid"}
_FILLER = frozenset("a an the my our me us i we of for on in to from all every is are was were "
                    "what how much did do does that have has had still so far".split())


@dataclass(frozen=True)
class Result:
    value: Decimal
    count: int
    unit: str  # currency of the rows, or ""
    described: str  # what was counted, for the working


class Unreadable(Exception):
    """The phrase names records but cannot be answered (mixed currencies, no rows)."""


def number(phrase: str, rows: Callable[[str], list[dict]], today: datetime.date) -> Result | None:
    """The figure a phrase describes, or None when it is not about the records."""
    words = [w.removesuffix("'s") for w in
             re.findall(r"[a-z0-9]+(?:'s)?", phrase.lower().replace("’", "'"))]
    table, measure, state, month, year = "", "", "", 0, 0
    over = under = None
    left: list[str] = []
    skip = -1
    for at, word in enumerate(words):
        following = words[at + 1] if at + 1 < len(words) else ""
        if at == skip:
            continue
        if word == "many":
            measure = "count"
        elif word in _TABLES:
            table = table or _TABLES[word]
        elif word in _MEASURES:
            measure = _MEASURES[word] if measure in ("", "sum") else measure
        elif word in _STATES:
            state = _STATES[word]
        elif word in MONTHS:
            month = MONTHS.index(word) + 1
        elif re.fullmatch(r"20\d\d", word):
            year = int(word)
        elif word in ("over", "above", "under", "below") and following.isdigit():
            over, under = (Decimal(following), under) if word in ("over", "above") else (
                over, Decimal(following))
            skip = at + 1
        elif word in ("this", "last") and following in ("month", "year"):
            back = word == "last"
            if following == "year":
                year = today.year - back
            else:
                month = (today.month - 1 - back) % 12 + 1
                year = today.year - (back and today.month == 1)
            skip = at + 1
        elif word not in _FILLER:
            left.append(word)
    if not table and state == "open":
        table = "invoices"  # "what Acme owes"
    if not table:
        return None
    got = rows(table)
    if month and not year:  # "November" is the last one that has started
        year = today.year - (month > today.month)
    name = " ".join(left)
    if name:
        matching = [r for r in got if name in (str(r.get("title", "")).lower(),
                                               str(r.get("item", "")).lower(),
                                               str(r.get("category", "")).lower())]
        if not matching:
            return None  # a word we cannot place
        got = matching
    if state == "overdue":
        got = [r for r in got if not r.get("done") and r.get("due")
               and r["due"] < today.isoformat()]
    elif state:
        got = [r for r in got if bool(r.get("done")) == (state == "paid")]
    if month or year:
        def inside(row):
            day = str(row.get("date") or row.get("due") or row.get("valid_from") or "")[:10]
            return (len(day) == 10 and (not month or int(day[5:7]) == month)
                    and (not year or int(day[:4]) == year))
        got = [r for r in got if inside(r)]
    values = [Decimal(str(r.get("amount") or 0)) for r in got]
    if over is not None:
        got, values = _kept(got, values, lambda v: v > over)
    if under is not None:
        got, values = _kept(got, values, lambda v: v < under)
    units = {str(r.get("currency") or "").upper() for r in got}
    if len(units) > 1:
        raise Unreadable("mixed")
    measure = measure or "sum"
    if measure != "count" and not values:
        raise Unreadable("none")
    value = {"sum": lambda: sum(values, Decimal(0)), "count": lambda: Decimal(len(values)),
             "average": lambda: (sum(values, Decimal(0)) / len(values)).quantize(Decimal("0.01")),
             "max": lambda: max(values), "min": lambda: min(values)}[measure]()
    described = " ".join(x for x in (measure, state, name, table) if x)
    return Result(value, len(values), units.pop() if units else "", described)


def _kept(rows: Sequence, values: Sequence[Decimal], keep) -> tuple[list, list]:
    pairs = [(r, v) for r, v in zip(rows, values) if keep(v)]
    return [r for r, _ in pairs], [v for _, v in pairs]
