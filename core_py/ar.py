"""Accounts-receivable views over the invoice and payment records.

The record tools answer one sentence at a time: a list, a total, a filter on
an exact value. A back office asks the same rows a different way - what is
overdue, what is still outstanding, how old is the debt, which payment covers
which invoice - and those questions have a shape of their own: a state
(paid or open) and a comparison with today, not a value to match.

This module answers them from exactly the rows the invoices and payments
tools serve (`_read`), so the answer carries the records and the total the
store holds instead of a guess. It is a read: reconciliation reports the
matches it found and never marks an invoice paid by itself; the existing
mark-paid flow stays the one write, behind its confirm gate.
"""
import datetime
import re

#: A receivable state word. "due soon" is a deadline view and is only read
#: when the sentence names invoices, so "when is my meeting due" stays a
#: meeting question.
_AR_STATE_RE = re.compile(
    r"\b(overdue|past due|unpaid|outstanding|ageing|aging|reconcile"
    r"|reconciliation)\b", re.I)
_INVOICE_RE = re.compile(r"\binvoices?\b", re.I)
_PAYMENT_RE = re.compile(r"\bpayments?\b", re.I)
_DUE_SOON_RE = re.compile(r"\bdue\s+(?:soon|this week|next week)\b", re.I)

#: The window a not-yet-overdue invoice counts as "due soon".
DUE_SOON_DAYS = 30

#: Buckets for an aging report: label, lowest day, highest day (inclusive).
#: A receivable not yet due sits in "current"; the rest count from the due
#: date, the way a ledger ages debt.
AGING_BUCKETS = (("current", None, 0),
                 ("1-30", 1, 30),
                 ("31-60", 31, 60),
                 ("61-90", 61, 90),
                 ("90+", 91, None))


def _money(rec):
    try:
        return float(rec.get("amount") or 0)
    except (TypeError, ValueError):
        return 0.0


def _due(rec):
    """The due date on a record, or None when it has none (or it is unreadable).

    Records keep dates as ISO text; a value that is not a date is treated as
    absent rather than raising, because one hand-edited row must not take the
    whole report down.
    """
    raw = str(rec.get("due") or "").strip()
    try:
        return datetime.date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _paid(rec):
    """Whether an invoice is settled. The `done` boolean is the store's word."""
    got = rec.get("done")
    if isinstance(got, str):
        return got.strip().lower() in ("yes", "true", "1", "done", "paid")
    return bool(got)


def _label(rec):
    return str(rec.get("title") or rec.get("name") or rec.get("id") or "invoice")


def _day(rec):
    """The date an invoice's amount became owed: its due date, else its stamp."""
    return _due(rec) or _stamp(rec)


def _stamp(rec):
    raw = str(rec.get("valid_from") or rec.get("added") or "").strip()
    try:
        return datetime.date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _money_text(value):
    return ("%.2f" % value).rstrip("0").rstrip(".") if value % 1 else "%g" % value


def _invoice_rows(ctl):
    return [r for r in ctl._read("invoices") if isinstance(r, dict)]


def _payment_rows(ctl):
    return [r for r in ctl._read("payments") if isinstance(r, dict)]


def _open(rows):
    return [r for r in rows if not _paid(r)]


def _total(rows):
    return round(sum(_money(r) for r in rows), 6)


def _note_lines(head, rows, today, overdue=None):
    """A short, readable summary of a set of invoices.

    The table the store renders already carries every row; this note says the
    thing a list cannot: how many, how much, and how late the late ones are.
    """
    lines = [head]
    shown = rows[:5]
    for rec in shown:
        due = _due(rec)
        late = ""
        if due is not None and today is not None:
            days = (today - due).days
            if days > 0:
                late = " - %d day%s overdue" % (days, "" if days == 1 else "s")
            elif days == 0:
                late = " - due today"
        stamp = due.isoformat() if due else "no due date"
        lines.append("- %s: %s, due %s%s"
                     % (_label(rec), _money_text(_money(rec)), stamp, late))
    if len(rows) > len(shown):
        lines.append("- ... and %d more" % (len(rows) - len(shown)))
    return "\n".join(lines)


def _overdue(ctl, text, low):
    today = _today()
    rows = _invoice_rows(ctl)
    late = sorted([r for r in _open(rows)
                   if _due(r) is not None and _due(r) < today],
                  key=_due)
    return {"status": "done", "tool": "invoices", "action": "query",
            "records": late, "count": len(late), "sum": _total(late),
            "note": _note_lines(
                "%d invoice%s overdue, %s outstanding."
                % (len(late), "" if len(late) == 1 else "s",
                   _money_text(_total(late))) if late else "No invoice is overdue.",
                late, today)}


def _outstanding(ctl, text, low):
    today = _today()
    rows = _open(_invoice_rows(ctl))
    late = [r for r in rows if _due(r) is not None and _due(r) < today]
    return {"status": "done", "tool": "invoices", "action": "query",
            "records": rows, "count": len(rows), "sum": _total(rows),
            "note": _note_lines(
                "%s outstanding over %d open invoice%s (%s of it overdue)."
                % (_money_text(_total(rows)), len(rows),
                   "" if len(rows) == 1 else "s", _money_text(_total(late))),
                rows, today)}


def _aging(ctl, text, low):
    today = _today()
    rows = _open(_invoice_rows(ctl))
    buckets = []
    for label, lo, hi in AGING_BUCKETS:
        if label == "current":
            picked = [r for r in rows
                      if _due(r) is None or _due(r) >= today]
        else:
            picked = [r for r in rows
                      if _due(r) is not None
                      and (_due(r) < today)
                      and (today - _due(r)).days >= lo
                      and (hi is None or (today - _due(r)).days <= hi)]
        buckets.append({"bucket": label, "count": len(picked),
                        "sum": _total(picked)})
    total = _total(rows)
    lines = ["Aging of %s outstanding over %d open invoice%s:"
             % (_money_text(total), len(rows), "" if len(rows) == 1 else "s")]
    for b in buckets:
        if b["count"]:
            lines.append("- %s: %d (%s)"
                         % (b["bucket"], b["count"], _money_text(b["sum"])))
    return {"status": "done", "tool": "invoices", "action": "query",
            "records": rows, "count": len(rows), "sum": total,
            "buckets": buckets, "note": "\n".join(lines)}


def _reconcile(ctl, text, low):
    """Match payments to invoices by amount, then by the names each carries.

    An exact amount is the one link the current payment record always has (the
    payer field is newer than the records already on disk). A name that appears
    on both sides breaks a tie between equal amounts. Nothing is written: a
    match is a finding, and marking the invoice paid stays the confirmed
    mark-paid flow.
    """
    invoices = _invoice_rows(ctl)
    payments = _payment_rows(ctl)
    open_rows = [r for r in invoices if not _paid(r)]
    used = set()
    matches, unmatched = [], []
    for pay in payments:
        amount = _money(pay)
        words = ("%s %s" % (pay.get("title") or "", pay.get("payer") or "")).lower()
        # An open invoice is the useful match; a settled one still explains
        # the payment ("it was for the Acme invoice, already marked paid"),
        # so it is reported rather than silently dropped.
        pool = [r for r in invoices
                if id(r) not in used and abs(_money(r) - amount) < 0.005]
        cands = sorted(pool, key=lambda r: _paid(r))
        named = [r for r in cands
                 if str(r.get("title") or "").strip().lower()
                 and str(r.get("title")).strip().lower() in words]
        pick = (named or cands or [None])[0]
        if pick is None:
            unmatched.append(pay)
            continue
        used.add(id(pick))
        matches.append({"payment": pay.get("id"), "amount": amount,
                        "invoice": pick.get("id"), "title": pick.get("title"),
                        "due": pick.get("due"), "paid": _paid(pick)})
    still_open = [r for r in open_rows if id(r) not in used]
    lines = ["%d payment%s matched to %d invoice%s."
             % (len(matches), "" if len(matches) == 1 else "s",
                len(matches), "" if len(matches) == 1 else "s")]
    for m in matches[:5]:
        lines.append("- payment %s (%s) -> invoice %s %s%s"
                     % (m["payment"], _money_text(m["amount"]),
                        m["invoice"], m["title"],
                        " (already marked paid)" if m["paid"] else ""))
    if unmatched:
        lines.append("%d payment%s matched no open invoice: %s"
                     % (len(unmatched), "" if len(unmatched) == 1 else "s",
                        ", ".join(str(p.get("id")) for p in unmatched[:5])))
    if still_open:
        lines.append("%d open invoice%s still unmatched: %s"
                     % (len(still_open), "" if len(still_open) == 1 else "s",
                        ", ".join("%s %s" % (_label(r), _money_text(_money(r)))
                                  for r in still_open[:5])))
    if not payments:
        lines.append("No payments on record yet.")
    return {"status": "done", "tool": "payments", "action": "query",
            "records": payments, "count": len(payments),
            "matches": matches,
            "unmatched_payments": [p.get("id") for p in unmatched],
            "open_invoices": [r.get("id") for r in still_open],
            "note": "\n".join(lines)}


def _due_soon(ctl, text, low):
    today = _today()
    rows = [r for r in _open(_invoice_rows(ctl))
            if _due(r) is not None and today <= _due(r)
            <= today + datetime.timedelta(days=DUE_SOON_DAYS)]
    rows.sort(key=_due)
    return {"status": "done", "tool": "invoices", "action": "query",
            "records": rows, "count": len(rows), "sum": _total(rows),
            "note": _note_lines(
                "%d invoice%s due in the next %d days, %s."
                % (len(rows), "" if len(rows) == 1 else "s", DUE_SOON_DAYS,
                   _money_text(_total(rows))), rows, today)}


def _today():
    from core_py.shared_words import base_date
    return base_date()


def ar_command(ctl, text, low):
    """Answer an accounts-receivable question, or None to route normally.

    Only the state words are claimed. A sentence that names another tool's
    subject ("overdue library books") still has the invoices word absent and
    an empty invoice archive, so the gate hands it back.
    """
    if not (_AR_STATE_RE.search(low) or _DUE_SOON_RE.search(low)):
        return None
    if not (ctl.tools or {}).get("invoices"):
        return None
    named = bool(_INVOICE_RE.search(low) or _PAYMENT_RE.search(low))
    if not named and not _invoice_rows(ctl):
        return None
    if "reconcile" in low or "reconciliation" in low:
        return _reconcile(ctl, text, low)
    if re.search(r"\b(aging|ageing)\b", low):
        return _aging(ctl, text, low)
    if _DUE_SOON_RE.search(low):
        return _due_soon(ctl, text, low)
    if re.search(r"\b(overdue|past due)\b", low):
        return _overdue(ctl, text, low)
    # "unpaid" and "outstanding" are the open balance, not only the late part.
    return _outstanding(ctl, text, low)
