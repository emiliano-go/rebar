"""Edge cases in record creation, extraction and display.

Each gate is a bug that was seen live, not a shape invented here:

  1. a slash date after a money amount: "amount 500 due 20/12/2026" stored
     amount 26, because the date-stripping pass removed "20/12/20" and left
     the year's last two digits for the money pass to read as the amount;
  2. a currency spoken with an amount ("20 euros", "$20"): the record tools
     declare a currency field, and nothing filled it, so euros were stored
     as a bare number;
  3. a unit ("2 litres of milk", "500 g flour"): the shopping and inventory
     tools declare a unit field, and the unit regex knew neither the British
     spelling nor the abbreviation;
  4. a kept stock note ("remember that i have 2 litres of milk") rendered as
     "Saved: Nothing on record." even though the fact was written;
  5. "12/24/2026": day-first is the convention, but month 24 does not exist,
     and the unreadable date used to be dropped, silently widening a query
     to every record.

Runs hermetically: REBAR_TOTEM off, a throwaway data root under TMPDIR.
"""
import os
import re
import sys
import tempfile
from datetime import date

os.environ["REBAR_TOTEM"] = "0"
# the runner pins this day; standalone runs resolve against the real today,
# never a date frozen on the day this line was written
os.environ.setdefault("REBAR_BASE_DATE", date.today().isoformat())
DATA = os.environ.get("REBAR_EDGE_TEST_DATA") \
    or tempfile.mkdtemp(prefix="records_edge_")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

ctl = tool_ctl.ToolCtl(user="edge", data=DATA)
FAILS = 0


def gate(name, ok, detail=""):
    global FAILS
    if not ok:
        FAILS += 1
        print("FAIL %s: %s" % (name, detail))


def record(r):
    return r.get("record") or {}


# 1. a slash date after an amount is not part of the amount
r = ctl.handle("create an invoice for Acme amount 500 due 20/12/2026")
rec = record(r)
gate("a date after an amount does not become the amount",
     rec.get("amount") == 500 and rec.get("due") == "2026-12-20", rec)

# 2. the currency spoken with an amount is kept on the record
r = ctl.handle("i spent 20 euros on dinner")
rec = record(r)
gate("a spoken currency is stored",
     rec.get("currency") == "EUR" and rec.get("amount") == 20, rec)
r = ctl.handle("i spent $20 on dinner")
gate("a currency symbol names the currency",
     record(r).get("currency") == "USD", record(r))

# 3. the unit spoken with a quantity is kept, spelling and abbreviation
r = ctl.handle("add 2 litres of milk to my shopping list")
rec = record(r)
gate("a British unit spelling is a unit",
     rec.get("unit") == "litres" and rec.get("qty") == 2, rec)
r = ctl.handle("add 500 g flour to my shopping list")
gate("a unit abbreviation is a unit", record(r).get("unit") == "g",
     record(r))

# 4. a kept stock note is displayed as the record it wrote
r = ctl.handle("remember that i have 2 litres of milk")
shown = rebar_api.render(r)
gate("a kept stock note renders as saved",
     r.get("records") and "milk is 2 litres" in shown.lower()
     and "|" not in shown, shown)
r = ctl.handle("how much milk do i have")
gate("and reads back from the fact",
     rebar_api.render(r).startswith("Your milk is 2 litres."),
     rebar_api.render(r))

# 5. month-first only when the day-first reading does not exist
ctl.handle("schedule a meeting with Cy on 24/12/2026 at 15:00")
r = ctl.handle("what meetings do i have on 12/24/2026")
gate("an impossible day-first date reads month-first",
     len(r.get("records") or []) == 1, r.get("records"))
r = ctl.handle("what meetings do i have on 24/12/2026")
gate("a possible day-first date stays day-first",
     len(r.get("records") or []) == 1, r.get("records"))
r = ctl.handle("what meetings do i have on 12/12/2026")
gate("an unreadable-but-valid date filters instead of widening",
     (r.get("records") or []) == [], r.get("records"))

# 6. an apostrophe stays inside a novel name instead of splitting it
r = ctl.handle("i spent 2 on O'Brien's sauce")
item = (r.get("changes") or {}).get("item") or record(r).get("item")
gate("an apostrophe does not split a name",
     r.get("status") == "pending_confirm" and item == "o'brien's sauce",
     (r.get("status"), item))

# a figure with more than two decimals is read whole, not cut at two
before_sum = ctl.handle("how much did i spend").get("sum") or 0
r = ctl.handle("i spent 12.999 on lunch")
got = [x for x in ctl._load("expenses") if x.get("item") == "lunch"]
gate("a three-decimal amount is stored whole",
     got and got[-1].get("amount") == 12.999, got[-1:])
after_sum = ctl.handle("how much did i spend").get("sum") or 0
gate("and the total is not rounded to cents",
     abs((after_sum - before_sum) - 12.999) < 1e-9,
     (before_sum, after_sum))
r = ctl.handle("schedule a meeting on 2026-12-20 at midnight")
got = [x for x in ctl._load("meetings")
       if x.get("date") == "2026-12-20" and x.get("time") == "00:00"]
gate("midnight is a clock time", got, ctl._load("meetings")[-1:])

print("%d fail(s)" % FAILS)
print("RECORDS-EDGE-TEST-DONE")
sys.exit(1 if FAILS else 0)
