"""A versus question answers two per-noun totals and their gap.

Regression for "how much did i spend on lunch versus taxi": the aggregate
plan calls a comparison unsupported, so the turn used to abstain even when
rows for both nouns were right there. The answer must carry one side per
noun (each summed over the rows that mention it) and the difference, and
the renderer must print the sides instead of the combined total.

Run: python3 tool_system/handle_exec_compare_test.py
Exit 0 = all gates pass.
"""
import json
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
DATA = tempfile.mkdtemp(prefix="rebar_handle_exec_compare_")
os.environ["REBAR_DATA_ROOT"] = DATA

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

fails = [0]


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(detail)[:200]))
    if not ok:
        fails[0] += 1


ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
for line in ("i spent 25 dollars on lunch on monday",
             "i spent 12 dollars on lunch on friday",
             "i spent 30 dollars on taxi on tuesday"):
    r = ctl.handle(line)
    gate("row stored: %s" % line, r.get("status") == "done", json.dumps(r)[:120])

r = ctl.handle("how much did i spend on lunch versus taxi")
cmp = r.get("compare") or {}
gate("a versus question answers a comparison",
     r.get("status") == "done" and r.get("aggregate") == "compare",
     json.dumps(r)[:200])
gate("each noun is one side, summed over its own rows",
     (cmp.get("a") or {}).get("key") == "lunch"
     and (cmp.get("a") or {}).get("sum") == 37.0
     and (cmp.get("a") or {}).get("count") == 2
     and (cmp.get("b") or {}).get("key") == "taxi"
     and (cmp.get("b") or {}).get("sum") == 30.0
     and (cmp.get("b") or {}).get("count") == 1, cmp)
gate("the gap is the difference between the sides", cmp.get("diff") == 7.0, cmp)

txt = rebar_api.render(r)
gate("the renderer prints both sides and the gap",
     "lunch:" in txt and "37.00" in txt and "taxi:" in txt
     and "30.00" in txt and "Difference:" in txt and "7.00" in txt, txt)
gate("the combined total is not printed as the answer", "67" not in txt, txt)

# one noun with no rows of its own: still name it, and keep the real side
r2 = ctl.handle("how much did i spend on lunch versus parking")
cmp2 = r2.get("compare") or {}
gate("a side with no rows is named, not dropped",
     r2.get("status") == "done" and r2.get("aggregate") == "compare"
     and cmp2.get("missing") == "parking"
     and (cmp2.get("a") or {}).get("sum") == 37.0,
     json.dumps(r2)[:200])
gate("the missing side keeps the other side's real total in the text",
     "parking: no records" in rebar_api.render(r2)
     and "lunch:" in rebar_api.render(r2)
     and "37.00" in rebar_api.render(r2), rebar_api.render(r2))

shutil.rmtree(DATA, ignore_errors=True)
print("%d gate(s) failed" % fails[0])
sys.exit(1 if fails[0] else 0)
