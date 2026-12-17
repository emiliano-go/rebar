"""Code-review routing: a file/code review is not a meeting.

"review" is a meetings keyword and a meetings noun, but in a turn that hands
over code it is the review VERB. This suite pins both sides of that line:

  - a file review names the code lane (doorman tool "review"), never meetings
  - a code snippet is not a meeting either
  - "review my meeting notes" still routes meetings
  - "review the expenses report" still routes expenses

Run: .venv/bin/python tool_system/code_review_route_test.py
Exit 0 = all gates pass.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"          # hermetic: no totem writes here
TMP_DATA = tempfile.mkdtemp(prefix="rebar-code-review-route-",
                           dir=os.environ.get("TMPDIR") or "/var/tmp")
os.environ["REBAR_DATA_ROOT"] = TMP_DATA  # NEVER the real tool_data

import rebartools.tool_ctl as tool_ctl

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    if not cond:
        fails += 1


ctl = tool_ctl.ToolCtl(user="code-review-route", data=TMP_DATA)

# 1. the defect: reviewing a file is a code review, not a meeting
FILE = "/home/eclipse/Documents/bash-test/sample.py"
routed = ctl.route("review %s" % FILE)
gate("file review does not route to meetings", routed != "meetings", routed)
res = ctl.handle("review %s" % FILE)
gate("file review reaches the review tool", res.get("tool") == "review",
     "%s/%s" % (res.get("tool"), res.get("action")))

# 2. a code snippet is not a meeting either
routed = ctl.route("review this code: def f(x=[]): pass")
gate("code snippet does not route to meetings", routed != "meetings", routed)

# 3. neighbour: a meeting review keeps the meetings record tool
routed = ctl.route("review my meeting notes")
gate("meeting notes still route to meetings", routed == "meetings", routed)

# 4. neighbour: an expenses review keeps the expenses record tool
routed = ctl.route("review the expenses report")
gate("expenses report still routes to expenses", routed == "expenses", routed)

# 5. neighbour: explaining a file stays off the record router
routed = ctl.route("explain %s" % FILE)
gate("explain file does not route to meetings", routed != "meetings", routed)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
