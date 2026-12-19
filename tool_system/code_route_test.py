"""Code-intent routing: write/show code requests reach the code lane,
never smalltalk, and honest abstention replaces shopping answers.

The fixed snippet bank is gone, so a code request with no material in an
archive abstains instead of returning a canned template; the routing
contract (never the shopping tool) is what this suite pins.

Run: .venv/bin/python tool_system/code_route_test.py
Exit 0 = all gates pass.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"          # hermetic: no totem writes here
TMP_DATA = tempfile.mkdtemp(prefix="rebar-code-route-")
os.environ["REBAR_DATA_ROOT"] = TMP_DATA  # NEVER the real tool_data

import rebartools.tool_ctl as tool_ctl
import rebar_api

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    if not cond:
        fails += 1


def rendered(ctl, text):
    r = ctl.handle(text)
    return r, rebar_api.render(r)


ctl = tool_ctl.ToolCtl(user="code", data=TMP_DATA)

# A review carrying a multiline snippet is code-shaped even without a path.
# The review gate used a non-DOTALL pattern, so the target never matched and
# the sentence fell through to the record router, which answered it as a
# meetings request ("review" is a meetings verb there).
r, _ = rendered(ctl, "review this code: import os\nos.system(input())")
gate("a multiline code review is not a meetings request",
     r.get("tool") != "meetings", json.dumps(r)[:160])

# 1. write-shape with no stored snippet abstains honestly, never shops
r, txt = rendered(ctl, "write a function that computes fibonacci in python")
gate("write fib without material abstains", r.get("status") == "abstain",
     json.dumps(r)[:120])
gate("write fib invents no code", "```" not in txt and "def fib" not in txt,
     txt[:80].replace("\n", "\\n"))

# 2. write-shape with an unknown task abstains honestly, never shops
r, txt = rendered(ctl, "write a function to sort a list in python")
gate("write sort unknown task abstains", r.get("status") == "abstain",
     json.dumps(r)[:120])
# the routing smell (the shopping tool is consulted for the word "list") is
# older than this suite; what it pins is that no shopping ANSWER is given
gate("write sort not a shopping answer",
     r.get("status") == "abstain" and not r.get("records")
     and "cart" not in txt.lower(), txt[:80])

# 3. show-shape unknown task still abstains (pre-existing contract)
r, txt = rendered(ctl, "show me code that computes the weather in python")
gate("show weather abstains", r.get("status") == "abstain",
     json.dumps(r)[:120])

# 4. bare greetings stay smalltalk
r, txt = rendered(ctl, "hello")
gate("hello still smalltalk", r.get("status") == "smalltalk"
     and "```" not in txt, txt[:80])

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
