#!/usr/bin/env python3
"""Accounts receivable: overdue, outstanding, aging, reconciliation.

Invoices and payments are ordinary records; these are the questions a back
office asks of them, and the answers must carry the rows and the total the
store holds. Every date is relative to the base date, so the suite does not
rot. Reminders are standing jobs, not meetings, and an explicit meeting still
creates a meeting.

Run: .venv/bin/python tool_system/ar_test.py
Exit 0 = every gate passes.
"""
import datetime
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_ar_test")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT)
os.environ.setdefault("REBAR_DATA_ROOT", ROOT)
os.environ.setdefault("REBAR_TOOL_DATA", ROOT)
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(ROOT, "organ"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAILS = 0


def gate(name, ok, detail=""):
    global FAILS
    if not ok:
        FAILS += 1
    print("%s %-58s %s" % ("PASS" if ok else "FAIL", name,
                          str(detail).replace("\n", " | ")[:200]))


def fresh(name):
    root = os.path.join(ROOT, name)
    os.makedirs(root, exist_ok=True)
    return tool_ctl.ToolCtl(user="alice", data=root)


def ask(ctl, text):
    r = ctl.handle(text) or {}
    return r, rebar_api.render(r)


today = datetime.date.today()
d = lambda days: (today + datetime.timedelta(days=days)).isoformat()

ctl = fresh("ar")
for q in ("add an invoice for Acme 500.50 due %s" % d(-17),
          "add an invoice for Beta 300 due %s" % d(28),
          "add an invoice for Gamma 100 due %s" % d(-8),
          "add an invoice for Delta 50 due %s" % d(-78)):
    r, t = ask(ctl, q)
    gate("invoice captured: %s" % q, r.get("status") == "done", t)

r, t = ask(ctl, "which invoices are overdue")
gate("overdue lists the past-due invoices and their total",
     r.get("status") == "done" and r.get("count") == 3
     and abs((r.get("sum") or 0) - 650.5) < 0.005, t)
gate("overdue says how late each one is", "17 days overdue" in t, t)

r, t = ask(ctl, "how much is outstanding")
gate("outstanding totals every open invoice",
     r.get("status") == "done" and r.get("count") == 4
     and abs((r.get("sum") or 0) - 950.5) < 0.005, t)

r, t = ask(ctl, "invoice aging")
buckets = {b["bucket"]: b for b in (r.get("buckets") or [])}
gate("aging buckets by days past due",
     r.get("status") == "done" and buckets.get("current", {}).get("count") == 1
     and buckets.get("1-30", {}).get("count") == 2
     and buckets.get("61-90", {}).get("count") == 1, t)

r, t = ask(ctl, "mark the Acme invoice paid")
gate("mark-paid asks first", r.get("status") == "pending_confirm", t)
r, t = ask(ctl, "confirm")
gate("mark-paid applies", r.get("status") == "done", t)
r, t = ask(ctl, "which invoices are overdue")
gate("a paid invoice leaves the overdue list", r.get("count") == 2, t)

ask(ctl, "add a payment from Acme 500.50 on %s" % d(-2))
ask(ctl, "add a payment 999 on %s" % d(-1))
r, t = ask(ctl, "reconcile payments against invoices")
gate("reconcile matches a payment to its invoice",
     r.get("status") == "done"
     and any(m.get("title") == "acme" for m in (r.get("matches") or [])), t)
gate("reconcile reports the unmatched payment",
     "y2" in (r.get("unmatched_payments") or []), t)

r, t = ask(ctl, "schedule a reminder to follow up with Acme on %s at 9am" % d(2))
gate("a dated follow-up is a standing job, not a meeting",
     r.get("status") == "pending_confirm" and r.get("tool") == "jobs"
     and "once at" in (r.get("note") or ""), t)
gate("the reminder keeps the date it was given",
     (d(2)[8:10] + "/" + d(2)[5:7] + "/" + d(2)[2:4]) in (r.get("note") or ""),
     t)
r, t = ask(ctl, "confirm")
gate("the reminder activates on confirm", r.get("status") == "done", t)
r, t = ask(ctl, "list my jobs")
gate("the reminder is listed as a job",
     r.get("status") == "done" and "follow up with Acme" in t, t)

r, t = ask(ctl, "schedule a meeting with Acme on %s at 10am" % d(3))
gate("an explicit meeting still creates a meeting",
     r.get("status") == "done" and r.get("tool") == "meetings", t)

print("AR-DONE fails=%d" % FAILS)
sys.exit(1 if FAILS else 0)
