"""A comparison answers both sides, their gap, and names a missing side.

"The shape" is two per-noun totals with their own record counts plus the
arithmetic difference, never one combined total presented as the answer.
When one named noun has no records the answer still gives the other side's
real total and says which side is missing.

Run: python3 tool_system/compare_test.py
Exit 0 = all gates pass.
"""
import json
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
DATA = tempfile.mkdtemp(prefix="rebar_compare_", dir="/var/tmp")
os.environ["REBAR_DATA_ROOT"] = DATA

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

fails = [0]


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(detail)[:300]))
    if not ok:
        fails[0] += 1


ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
for line in ("i spent 25 dollars on lunch on monday",
             "i spent 12 dollars on lunch on friday",
             "i spent 30 dollars on coffee on tuesday"):
    r = ctl.handle(line)
    gate("row stored: %s" % line, r.get("status") == "done",
         json.dumps(r)[:120])

# --- both sides present -------------------------------------------------
r = ctl.handle("how much did i spend on coffee compared to lunch")
cmp = r.get("compare") or {}
sides = {s.get("key"): s for s in (cmp.get("a"), cmp.get("b")) if s}
gate("a comparison answers with both sides",
     r.get("status") == "done" and r.get("aggregate") == "compare",
     json.dumps(r)[:300])
gate("lunch carries its own total and record count",
     (sides.get("lunch") or {}).get("sum") == 37.0
     and (sides.get("lunch") or {}).get("count") == 2, sides)
gate("coffee carries its own total and record count",
     (sides.get("coffee") or {}).get("sum") == 30.0
     and (sides.get("coffee") or {}).get("count") == 1, sides)
gate("the difference is the arithmetic difference",
     cmp.get("diff") == abs((sides.get("lunch") or {}).get("sum", 0)
                            - (sides.get("coffee") or {}).get("sum", 0)),
     cmp)

txt = rebar_api.render(r)
gate("the answer prints both totals, both counts and the difference",
     "lunch: USD 37.00 across 2 entries" in txt
     and "coffee: USD 30.00 across 1 entry" in txt
     and "Difference: USD 7.00" in txt, txt)
gate("no single combined total is printed",
     "67" not in txt, txt)

# --- one side genuinely has no records ----------------------------------
r2 = ctl.handle("how much did i spend on lunch compared to taxi")
cmp2 = r2.get("compare") or {}
sides2 = {s.get("key"): s for s in (cmp2.get("a"), cmp2.get("b")) if s}
gate("a missing side still answers with the side that exists",
     r2.get("status") == "done" and r2.get("aggregate") == "compare"
     and (sides2.get("lunch") or {}).get("sum") == 37.0
     and (sides2.get("lunch") or {}).get("count") == 2,
     json.dumps(r2)[:300])
gate("the missing side is named as missing",
     cmp2.get("missing") == "taxi"
     and (sides2.get("taxi") or {}).get("count") == 0, cmp2)
txt2 = rebar_api.render(r2)
gate("the answer names the missing side and keeps the real total",
     "taxi: nothing saved" in txt2
     and "lunch: USD 37.00 across 2 entries" in txt2,
     txt2)
gate("the missing-side answer prints no combined total",
     "37 vs" not in txt2 and "67" not in txt2, txt2)

# --- a noun the store cannot place at all -------------------------------
r3 = ctl.handle("how much did i spend on lunch versus parking")
cmp3 = r3.get("compare") or {}
gate("an unplaceable noun is named beside the real side",
     r3.get("status") == "done" and r3.get("aggregate") == "compare"
     and (cmp3.get("missing") or "").startswith("parking"),
     json.dumps(r3)[:300])

# --- a comparison over a period has no two sides to split ----------------
r4 = ctl.handle("how much did i spend compared to last month")
gate("a period comparison refuses as comparison",
     r4.get("status") == "abstain" and r4.get("reason") == "comparison",
     json.dumps(r4)[:300])

shutil.rmtree(DATA, ignore_errors=True)
print("%d gate(s) failed" % fails[0])
sys.exit(1 if fails[0] else 0)
