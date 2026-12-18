#!/usr/bin/env python3
"""One request that names several things is several records, each its own.

The failure this pins is the chimera: "add 2 kg of rice and 3 bottles of milk"
used to write one row called "milk rice" carrying the first quantity, and
"schedule a meeting with Ana on Monday at 10am and with Pablo on Wednesday at
3pm" used to write one meeting for Ana on Monday and drop Pablo and the second
time in silence. A list is not one thing with the last value winning.

What separates the entries is the tool's own reading of each piece, never the
word "and": "peanut butter and jelly" is not two items when only one piece
names anything, and two people in one meeting stay one joint record. A list
with a shared context ("tomorrow at 10am and 11am") repeats that context; a
list with its own values keeps them per entry. A repeated entry is reported as
already there, and a list where one entry cannot be written answers "partial"
rather than claiming all of it landed.

Run with the sibling checkout importable:
    PYTHONPATH=/path/to/rebar-mcp python3 multi_records_test.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SIBLING = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
if SIBLING not in sys.path:
    sys.path.insert(0, SIBLING)
try:
    from rebartools.tool_ctl import ToolCtl
except Exception as exc:  # pragma: no cover - the sweep reports the skip
    print("multi_records: cannot import the organ (%s)" % exc)
    print("MULTI-RECORDS-SKIP")
    sys.exit(0)

FAILS = []


def check(name, cond, detail=""):
    print("  %-62s %s %s" % (name, "ok" if cond else "FAIL",
                             (str(detail)[:140] if not cond else "")))
    if not cond:
        FAILS.append(name)


ROOT = tempfile.mkdtemp(prefix="multi-records-")
CTL = ToolCtl(user="default", data=ROOT)


def stored(name):
    return CTL._load(name) or []


def fresh(name):
    rows = stored(name)
    return len(rows), rows


def added(name, before):
    return stored(name)[before:]


print("multi_records: a list is a list of records")

# 1. two dates with their own times, one request
before = len(stored("meetings"))
r = CTL.handle("schedule a meeting on Monday at 10am and Wednesday at 3pm")
rows = added("meetings", before)
check("two dated meetings are two records", len(rows) == 2, rows)
check("each keeps its own time",
      sorted(m.get("time") or "" for m in rows) == ["10:00", "15:00"], rows)
check("each keeps its own date",
      len({m.get("date") for m in rows}) == 2, rows)
check("and the turn says both were added",
      (r.get("note") or "").endswith("2 added"), r.get("note"))

# 2. two people, two dates, two times: each record pairs its own
before = len(stored("meetings"))
r = CTL.handle("schedule a meeting with Ana on Monday at 10am and with "
               "Pablo on Wednesday at 3pm")
rows = added("meetings", before)
check("two people with two slots are two records", len(rows) == 2, rows)
check("the second person is not dropped",
      sorted(m.get("who") or "" for m in rows) == ["Ana", "Pablo"], rows)
check("no record mixes the halves", not any(
    (m.get("who") == "Ana" and m.get("time") == "15:00")
    or (m.get("who") == "Pablo" and m.get("time") == "10:00") for m in rows),
    rows)

# 3. two people for one slot is one joint meeting that names both
before = len(stored("meetings"))
CTL.handle("schedule a meeting with Nina and Leo on Monday at 10am")
rows = added("meetings", before)
check("two people in one meeting stay one record", len(rows) == 1, rows)
check("and both are named on it",
      rows and rows[0].get("who") == "Nina and Leo", rows)

# 4. one date, two times: the date is shared, the times are not
before = len(stored("meetings"))
CTL.handle("schedule a meeting with Ana tomorrow at 10am and 11am")
rows = added("meetings", before)
check("a repeated date with two times is two records", len(rows) == 2, rows)
check("both times land",
      sorted(m.get("time") or "" for m in rows) == ["10:00", "11:00"], rows)
check("on the same day", len({m.get("date") for m in rows}) == 1, rows)

# 5. list punctuation: comma, semicolon, newline bullet, dash
before = len(stored("shopping"))
CTL.handle("add milk, eggs; bread to my shopping list")
check("comma and semicolon separate three items",
      sorted(row.get("item") or "" for row in added("shopping", before))
      == ["bread", "eggs", "milk"], added("shopping", before))
before = len(stored("shopping"))
CTL.handle("add to my shopping list:\n- apples\n- butter")
check("a newline bullet list separates its items",
      sorted(row.get("item") or "" for row in added("shopping", before))
      == ["apples", "butter"], added("shopping", before))
before = len(stored("shopping"))
CTL.handle("add tea - honey - oats to my shopping list")
check("a dash list separates its items",
      sorted(row.get("item") or "" for row in added("shopping", before))
      == ["honey", "oats", "tea"], added("shopping", before))

# 6. each entry keeps its own quantity and unit
before = len(stored("shopping"))
CTL.handle("add 2 kg of rice and 3 bottles of juice to my shopping list")
rows = added("shopping", before)
check("two measured items are two records", len(rows) == 2, rows)
check("the first keeps its own quantity",
      any(row.get("item") == "rice" and row.get("qty") == 2
          and row.get("unit") == "kg" for row in rows), rows)
check("the second keeps its own quantity",
      any(row.get("item") == "juice" and row.get("qty") == 3 for row in rows),
      rows)

# 7. a repeated entry is one record, and the answer says so
before = len(stored("shopping"))
r = CTL.handle("add sugar, sugar and salt to my shopping list")
rows = added("shopping", before)
check("a repeated entry is written once",
      sorted(row.get("item") or "" for row in rows) == ["salt", "sugar"],
      rows)
check("and the answer counts it as already there",
      "already there" in (r.get("note") or ""), r.get("note"))

# 8. amounts stay with their item across a list
before = len(stored("expenses"))
CTL.handle("add expenses: lunch 12, taxi 8, coffee 3")
rows = added("expenses", before)
check("three expenses are three records", len(rows) == 3, rows)
check("each amount stays with its item",
      sorted((row.get("item") or "", row.get("amount"))
             for row in rows) == [("coffee", 3), ("lunch", 12),
                                  ("taxi", 8)], rows)

before = len(stored("invoices"))
CTL.handle("create invoices for Acme 100 and Umbrella 200")
rows = added("invoices", before)
check("two invoices are two records", len(rows) == 2, rows)
check("each keeps its own amount",
      sorted(row.get("amount") for row in rows) == [100, 200], rows)

# 9. one entry that cannot be written does not hide the ones that were
before = len(stored("meetings"))
r = CTL.handle("schedule a meeting on Monday at 1pm and Wednesday at 2pm "
               "and Friday")
rows = added("meetings", before)
check("the writable entries still land", len(rows) == 2, rows)
check("the turn reports a partial result",
      r.get("status") == "partial", r.get("status"))
check("and names how many failed", "failed" in (r.get("note") or ""),
      r.get("note"))
check("a retry is not invited by a done status",
      r.get("status") != "done", r.get("status"))

# 10. several named records behind one delete gate: the request named them,
#     so the question is "delete these?", not "which one?"
CTL.handle("add cheese and flour to my shopping list")
r = CTL.handle("delete cheese and flour from my shopping list")
check("a delete that names two records asks once for both",
      r.get("status") == "pending_confirm"
      and len((CTL.pending or {}).get("records") or []) == 2, CTL.pending)
check("nothing is deleted before the answer",
      any(row.get("item") == "cheese" for row in stored("shopping"))
      and any(row.get("item") == "flour" for row in stored("shopping")),
      stored("shopping"))
r = CTL.handle("confirm")
check("confirm deletes every record the gate listed",
      r.get("status") == "done" and r.get("removed") == 2, r)
check("and none of them is left",
      not any(row.get("item") in ("cheese", "flour")
              for row in stored("shopping")), stored("shopping"))

# 11. what follows a colon is content, not a command: it never picks the tool,
#     and a payload the tool cannot hold is refused by name instead of written
#     somewhere else
before = len(stored("invoices"))
r = CTL.handle("add these notes to Pablo: - called about invoice - --- - "
               "prefers email")
check("a payload's own word does not pick another tool",
      r.get("tool") != "invoices", r.get("tool"))
check("nothing is written for a payload the tool cannot hold",
      len(stored("invoices")) == before, stored("invoices"))
check("the answer stays on the records tool",
      r.get("tool") == "notes"
      and r.get("status") in ("done", "pending", "abstain"), r)
r = CTL.handle("add an issue: printer jam")
check("a colon label that is the record still lands",
      r.get("status") == "done"
      and (r.get("record") or {}).get("title") == "printer jam", r)

# 12. one owner's list is not another owner's
OTHER_ROOT = tempfile.mkdtemp(prefix="multi-records-other-")
OTHER = ToolCtl(user="other", data=OTHER_ROOT)
OTHER.handle("add cherries to my shopping list")
check("another owner's list does not hold this owner's items",
      not any(row.get("item") == "cherries" for row in stored("shopping")),
      stored("shopping"))
check("and this owner's items are not in the other's list",
      not any(row.get("item") in ("milk", "eggs")
              for row in (OTHER._load("shopping") or [])),
      OTHER._load("shopping"))

shutil.rmtree(ROOT, ignore_errors=True)
shutil.rmtree(OTHER_ROOT, ignore_errors=True)
print("MULTI-RECORDS-%s: %d gate(s) failed"
      % ("OK" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)
