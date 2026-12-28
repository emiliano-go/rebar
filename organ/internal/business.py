"""Questions and multi-row actions over the business records.

Rows in, answer out. A read is computed from every row. A change is only planned here: it
lists what it would do and waits for a yes, then runs one record command per row and reports
each one.
"""
from __future__ import annotations

import datetime
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal

from core_py.voice_lines import say

Rows = Callable[[str], list[dict]]


@dataclass
class Plan:
    """A change waiting for a yes: each step is (label, record command, record type it
    must land in, id of the record it must change or "")."""

    intro: str
    steps: list[tuple[str, str, str, str]] = field(default_factory=list)


class _Mixed(Exception):
    pass


def _money(value: Decimal) -> str:
    return f"{value:,.0f}" if value == value.to_integral_value() else f"{value:,.2f}"


def _total(rows: list[dict]) -> Decimal:
    if len({str(r.get("currency") or "").upper() for r in rows}) > 1:
        raise _Mixed
    return sum((Decimal(str(r.get("amount") or 0)) for r in rows), Decimal(0))


def _open(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not r.get("done")]


def _overdue(rows: list[dict], today: datetime.date) -> list[dict]:
    return [r for r in _open(rows) if r.get("due") and r["due"] < today.isoformat()]


def _grouped(rows: list[dict], key: str) -> list[tuple[str, Decimal, int]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        name = str(r.get(key) or r.get("item") or r.get("title") or "?")
        groups[name.lower()].append(r)
    out = [(rs[0].get(key) or rs[0].get("item") or rs[0].get("title") or "?", _total(rs), len(rs))
           for rs in groups.values()]
    return sorted(out, key=lambda g: -g[1])


def _listed(rows: list[dict]) -> str:
    return "\n".join(f"- {r.get('title')}: {_money(Decimal(str(r.get('amount') or 0)))}"
                     + (f", due {r['due']}" if r.get("due") else "") for r in rows)


# -- reads -----------------------------------------------------------------------
def _average(rows: Rows, today, what):
    tool = what.lower().rstrip("s") + "s"
    got = rows(tool)
    if not got:
        return say(None, "biz.none", what=tool)
    return say(None, "biz.average", value=_money((_total(got) / len(got)).quantize(Decimal("0.01"))),
               count=len(got), what=tool, total=_money(_total(got)))


def _owes_most(rows: Rows, today):
    groups = _grouped(_open(rows("invoices")), "title")
    if not groups:
        return say(None, "biz.none", what="open invoices")
    lines = "\n".join(f"- {n}: {_money(v)} ({c})" for n, v, c in groups[:5])
    return say(None, "biz.owes_most", who=groups[0][0], value=_money(groups[0][1])) + "\n" + lines


def _profit(rows: Rows, today):
    invoices, expenses = rows("invoices"), rows("expenses")
    paid = [r for r in invoices if r.get("done")]
    billed, spent = _total(invoices), _total(expenses)
    return say(None, "biz.profit", billed=_money(billed), spent=_money(spent),
               profit=_money(billed - spent), paid=_money(_total(paid)),
               cash=_money(_total(paid) - spent))


def _by_category(rows: Rows, today):
    got = rows("expenses")
    if not got:
        return say(None, "biz.none", what="expenses")
    whole = _total(got)
    lines = "\n".join(f"- {n}: {_money(v)} ({(v / whole * 100):.0f}%)"
                      for n, v, _c in _grouped(got, "category"))
    return say(None, "biz.by_category", total=_money(whole)) + "\n" + lines


# -- changes ---------------------------------------------------------------------
def _pay_overdue(rows: Rows, today):
    late = _overdue(rows("invoices"), today)
    if not late:
        return say(None, "biz.none", what="overdue invoices")
    return Plan(say(None, "biz.ask_pay", count=len(late), total=_money(_total(late)))
                + "\n" + _listed(late),
                [(f"{r['title']} {_money(Decimal(str(r['amount'])))}",
                  # by amount: one customer usually has several invoices
                  f"mark the {r['title']} invoice for {r['amount']} paid", "invoices", r["id"])
                 for r in late])


def _remind_overdue(rows: Rows, today):
    late = _overdue(rows("invoices"), today)
    if not late:
        return say(None, "biz.none", what="overdue invoices")
    return Plan(say(None, "biz.ask_remind", count=len(late)) + "\n" + _listed(late),
                [(r["title"], f"remind me to chase {r['title']} about the overdue payment "
                              "tomorrow", "jobs", "") for r in late])


def _invoice_quote(rows: Rows, today, who):
    who = re.sub(r"'s$", "", who.strip())
    quotes = [q for q in rows("quotes") if str(q.get("title", "")).lower() == who.lower()]
    if len(quotes) != 1:
        return say(None, "biz.no_quote" if not quotes else "biz.many_quotes", who=who,
                   count=len(quotes))
    quote = quotes[0]
    if any(str(i.get("title", "")).lower() == who.lower() and i.get("amount") == quote.get("amount")
           for i in rows("invoices")):
        return say(None, "biz.already", who=quote["title"], value=_money(Decimal(str(quote["amount"]))))
    due = (today + datetime.timedelta(days=30)).isoformat()
    return Plan(say(None, "biz.ask_invoice", who=quote["title"],
                    value=_money(Decimal(str(quote["amount"]))), due=due),
                [(quote["title"],
                  f"create an invoice for {quote['title']} {quote['amount']} due {due}",
                  "invoices", "")])


def _with_tax(rows: Rows, today, head, kind, mid, net, rate, tail):
    """"... invoice for Zeta 1000 plus 21% VAT": the record engine reads "plus" as a second
    record, so the total is worked out here and shown before anything is saved."""
    total = (Decimal(net.replace(",", "")) * (100 + Decimal(rate)) / 100).quantize(Decimal("0.01"))
    value = str(int(total)) if total == total.to_integral_value() else str(total)
    return Plan(say(None, "biz.ask_tax", value=_money(total), net=net, rate=rate),
                [(_money(total), f"{head}{kind}{mid}{value}{tail}", kind.lower() + "s", "")])


_ASKS = [(re.compile(p, re.IGNORECASE), run) for p, run in (
    (r"(?P<head>(?:please )?(?:create|add|log|record) (?:an? )?)(?P<kind>invoice|expense|quote)"
     r"(?P<mid>\b.*?)(?P<net>\d[\d,]*(?:\.\d+)?) (?:plus|\+) (?P<rate>\d+(?:\.\d+)?)% ?(?:vat|iva|tax)"
     r"(?P<tail>.*)$", _with_tax),
    (r"(?:what(?:'s| is) (?:the |my )?)?average (?P<what>invoice|expense|quote|order)s?"
     r"(?: amount| value)?\??$", _average),
    (r"(?:which|what) (?:customer|client|company) owes (?:me |us )?the most\??$|who owes "
     r"(?:me |us )?the most\??$", _owes_most),
    (r"(?:what(?:'s| is) )?(?:my |our |the )?profit\b.{0,40}?\??$", _profit),
    (r"(?:how much (?:did|have) i spen[dt] (?:by|per) category|(?:expenses|spending) by "
     r"category|break ?down (?:my )?expenses)\??$", _by_category),
    (r"mark (?:all (?:the |my )?|every )overdue invoices? (?:as )?paid\.?$", _pay_overdue),
    (r"(?:send|create|add|draft) (?:a )?reminders? (?:to|for) (?:every|all|each) (?:the )?overdue"
     r"(?: customers?| clients?| invoices?)?\.?$", _remind_overdue),
    (r"(?:turn|convert|make) (?:the )?(?P<who>.+?) quote (?:in)?to an invoice\.?$", _invoice_quote),
)]


def answer(text: str, rows: Rows, today: datetime.date) -> str | Plan | None:
    """A reply, a plan that needs a yes, or None when this is not ours."""
    text = " ".join(text.replace("’", "'").split())
    for pattern, run in _ASKS:
        if match := pattern.match(text):
            try:
                return run(rows, today, **{k: v for k, v in match.groupdict().items() if v is not None})
            except _Mixed:
                return say(None, "biz.mixed")
    return None


def carry_out(plan: Plan, run: Callable[[str], dict]) -> str:
    """Run each step through the record engine, confirming its own gate; report each."""
    lines, done = [], 0
    for label, command, tool, record in plan.steps:
        result = run(command)
        if result.get("status") == "pending_confirm":
            # our own command's gate is answered only if it is about to do what was shown
            about = (result.get("record") or {}).get("id")
            right = result.get("tool") == tool and (not record or about == record)
            result = run("yes" if right else "no")
        ok = result.get("status") == "done" and result.get("tool") == tool
        done += ok
        lines.append(say(None, "biz.row_done" if ok else "biz.row_failed", label=label))
    return say(None, "biz.summary", done=done, total=len(plan.steps)) + "\n" + "\n".join(lines)
