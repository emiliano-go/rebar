#!/usr/bin/env python3
"""Complex requests: spans, composed dates, and references to the last record.

Three general mechanisms, each with the case that motivated it:

1. temporal composition - "day after tomorrow" contains "tomorrow", and the
   week table used to answer it one day early. A span is one expression, not
   its first endpoint.
2. reference carry-over - "at the same time" is an instruction about the
   previous record's field, not a new value; it either resolves to that value
   or is left alone for the ordinary pipeline to refuse.
3. span queries - "between Monday and Wednesday" filters rows over a range
   instead of narrowing the whole question to Monday.

No benchmark vocabulary is involved: the records are seeded in the test's own
words and every expected value is derived from REBAR_BASE_DATE.

Run with the sibling checkout importable:
    PYTHONPATH=/path/to/rebar-mcp python3 complex_request_test.py
"""
import datetime as dt
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(HERE)
SIBLING = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
for path in (HERE, ROOT_DIR, SIBLING):
    if path not in sys.path:
        sys.path.insert(0, path)

# The calendar is pinned before anything imports the week table: the table is
# built at import time, so setting this later would test yesterday's week.
os.environ["REBAR_BASE_DATE"] = "2026-12-18"
os.environ["REBAR_TOTEM"] = "0"

from core_py import temporal  # noqa: E402

try:
    from rebartools.tool_ctl import ToolCtl
except Exception as exc:  # pragma: no cover - the sweep reports the skip
    print("complex_request: cannot import the organ (%s)" % exc)
    print("COMPLEX-REQUEST-SKIP")
    sys.exit(0)

FAILS = []
BASE = dt.date(2026, 12, 18)


def check(name, cond, detail=""):
    print("  %-62s %s %s" % (name, "ok" if cond else "FAIL",
                             (str(detail)[:120] if not cond else "")))
    if not cond:
        FAILS.append(name)


def fresh():
    return ToolCtl(user="complex", data=tempfile.mkdtemp(prefix="complex-",
                                                        dir=os.environ.get(
                                                            "TMPDIR")))


def rows(ctl, tool):
    return ctl._load(tool) or []


print("complex_request: temporal expressions")

for text, want in (
        ("day after tomorrow", "2026-12-20"),
        ("the day before yesterday", "2026-12-16"),
        ("in two weeks", "2027-01-01"),
        ("3 days from now", "2026-12-21"),
        ("a week from monday", "2026-12-21"),
        ("two weeks before today", "2026-12-04")):
    got = temporal.parse(text, BASE)
    check("%r -> %s" % (text, want),
          bool(got) and got.get("kind") == "day" and got.get("date") == want,
          got)

span = temporal.parse("between monday and wednesday", BASE)
check("a span is a span, not its first endpoint",
      span == {"kind": "range", "start": "2026-12-14",
               "end": "2026-12-16"}, span)
check("a span that crosses the week end keeps its order",
      temporal.parse("from friday to monday", BASE)
      == {"kind": "range", "start": "2026-12-18",
          "end": "2026-12-21"},
      temporal.parse("from friday to monday", BASE))
check("a time after the span belongs to the action, not the span",
      temporal.parse("between monday and wednesday at 3pm", BASE)
      == {"kind": "range", "start": "2026-12-14",
          "end": "2026-12-16"},
      temporal.parse("between monday and wednesday at 3pm", BASE))
check("two figures are not a span of days",
      temporal.parse("between 3 and 5 items", BASE) is None)
check("a sentence with no day expression is not a day",
      temporal.parse("add milk to my shopping list", BASE) is None)

ctl = fresh()
r = ctl.handle("schedule a meeting with Ana the day after tomorrow at noon")
got = rows(ctl, "meetings")
check("the composed date reaches the record",
      bool(got) and got[-1].get("date") == "2026-12-20"
      and got[-1].get("time") == "12:00", (r, got))
shutil.rmtree(ctl.data, ignore_errors=True)

print("complex_request: references to the last record")

ctl = fresh()
ctl.handle("schedule a meeting with Ana on friday at 3pm")
r = ctl.handle("also schedule one with Bob at the same time")
meets = rows(ctl, "meetings")
bob = [m for m in meets if m.get("who") == "Bob"]
check("'at the same time' fills the time from the last record",
      bool(bob) and bob[-1].get("time") == "15:00", (r, meets))
check("and the day it belongs to, when the sentence names none",
      bool(bob) and bob[-1].get("date") == "2026-12-18", bob)
check("the resolution is said out loud",
      any("same time" in step for step in (r.get("resolved") or [])), r)
r = ctl.handle("schedule a meeting with Cy at the same time on monday")
cy = [m for m in rows(ctl, "meetings") if m.get("who") == "Cy"]
check("a stated day is kept, only the time is carried",
      bool(cy) and cy[-1].get("date") == "2026-12-14"
      and cy[-1].get("time") == "15:00", (r, cy))

ctl.handle("add a note with Ana: bring the deck")
r = ctl.handle("add a note with the same person: call the bank")
pending = ctl.pending or {}
check("a person carries across tools by meaning, not column name",
      (pending.get("changes") or {}).get("contact") == "Ana", (r, pending))
shutil.rmtree(ctl.data, ignore_errors=True)

ctl = fresh()
r = ctl.handle("schedule a meeting with Ana at the same time")
check("a reference with nothing behind it is not invented",
      r.get("status") == "abstain" and not r.get("resolved"), r)
ctl.handle("schedule a meeting with Ana on friday at 3pm")
r = ctl.handle("is it the same time in tokyo?")
check("a question about a clock is not a reference to a record",
      not r.get("resolved"), r)
shutil.rmtree(ctl.data, ignore_errors=True)

print("complex_request: span queries")

ctl = fresh()
for text in ("schedule a meeting with Ana on 2026-12-14 at 9am",
             "schedule a meeting with Bob on 2026-12-16 at 10am",
             "schedule a meeting with Cy on 2026-12-21 at 11am"):
    ctl.handle(text)
r = ctl.handle("which meetings do I have between monday and wednesday?")
who = sorted((m.get("who") or "") for m in (r.get("records") or []))
check("the span keeps every day in it and drops the rest",
      who == ["Ana", "Bob"], (r, who))
r = ctl.handle("which meetings do I have from 2026-12-21 to 2026-12-23?")
check("an explicit span reads the same way",
      [m.get("who") for m in (r.get("records") or [])] == ["Cy"], r)
r = ctl.handle("which meetings with Ana are between monday and wednesday?")
check("the subject filter still applies inside the span",
      [m.get("who") for m in (r.get("records") or [])] == ["Ana"], r)
r = ctl.handle("which meetings do I have between 2026-12-01 and 2026-12-03?")
check("an empty span is an honest refusal, not the whole store",
      r.get("status") == "abstain" and "between" in str(r.get("note")), r)
shutil.rmtree(ctl.data, ignore_errors=True)

print("complex_request: a conditional is one request")

ctl = fresh()
ctl.handle("add milk to my shopping list")
r = ctl.handle("if unicorn is on my shopping list, remove it")
check("a condition that does not hold never runs its consequence",
      not ctl.pending and rows(ctl, "shopping"), (r, ctl.pending))
check("and the false condition is not a silent no-op",
      r.get("status") in ("abstain", "done") and r.get("tool") == "plan", r)
r = ctl.handle("if milk is on my shopping list, remove it")
check("a condition that does hold gates the consequence",
      (ctl.pending or {}).get("action") == "delete"
      and "met" in str(r.get("condition")), (r, ctl.pending))
ctl.handle("decline")
check("declining keeps the item", bool(rows(ctl, "shopping")),
      rows(ctl, "shopping"))
r = ctl.handle("if you can, remove all my shopping items")
check("a conditional wrapper cannot smuggle a bulk delete",
      r.get("reason") == "unsupported" and bool(rows(ctl, "shopping")), r)
shutil.rmtree(ctl.data, ignore_errors=True)

print("COMPLEX-REQUEST-%s: %d gate(s) failed"
      % ("OK" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)
