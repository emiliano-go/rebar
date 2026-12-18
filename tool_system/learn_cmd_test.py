"""Code handling: explain-and-format work for arbitrary snippets; no bank.

Evidence classes:
  1. no bank    - "show me code that ..." without material in an archive
                  abstains honestly: the engine never invents code from a
                  fixed template (the hardcoded snippet bank is gone).
  2. explain    - "explain this code: ..." echoes the user's own code fenced,
                  with its indentation intact.
  3. rendering  - rebar_api.render emits the reply verbatim: the fenced
                  block reaches the chat surface, never raw JSON.
  4. fallthrough- unknown tasks still abstain; teach/query and smalltalk
                  are unaffected.
Run with the venv python (no pytest in .venv). Exit 0 iff all gates green.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"          # hermetic: no totem writes here
TMP_DATA = tempfile.mkdtemp(prefix="rebar_learn_cmd_test_")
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

# --- 1. no snippet bank: a code request with no archive material abstains ---
for prompt in ("show me code that computes fibonacci in python",
               "show me code that lists files in bash",
               "show me code that computes fibonacci",
               "show me code that lists files in python"):
    r, txt = rendered(ctl, prompt)
    gate("no bank: %r abstains" % prompt[:40],
         r.get("status") == "abstain", json.dumps(r)[:120])
    gate("no bank: %r invents no code" % prompt[:40],
         "```" not in txt and "def fib" not in txt, txt[:120])

# --- 2. explain: user code echoed fenced, indentation intact ---
given = ("def fib(n):\n"
         "    if n <= 1:\n"
         "        return n\n"
         "    return fib(n-1) + fib(n-2)")
r, txt = rendered(ctl, "explain this code: " + given)
gate("explain yields smalltalk reply", r.get("status") == "smalltalk", json.dumps(r)[:120])
gate("explain fences user code ```python", "```python\n" + given + "\n```" in txt, txt[:160])
gate("explain names fib", "fib(n)" in txt and "defines a function" in txt,
     txt[-120:].replace("\n", " "))

# --- 3. rendering: no raw JSON anywhere on these paths ---
gate("no JSON leakage", '"status"' not in txt and '"tool"' not in txt,
     txt[:80].replace("\n", "\\n"))

# --- 4. fallthrough: unknown code task still abstains ---
r, txt = rendered(ctl, "show me code that computes the weather in python")
gate("unknown task abstains", r.get("status") == "abstain", json.dumps(r)[:120])

# --- 4b. learn grammar untouched ---
r = ctl.handle("zorp means banana")
gate("teach still works", r.get("status") == "done" and r.get("action") == "create",
     json.dumps(r)[:120])
r = ctl.handle("what does zorp mean")
gate("query still works", r.get("status") == "done" and r.get("action") == "query"
     and "banana" in json.dumps(r), json.dumps(r)[:120])
r, txt = rendered(ctl, "hello")
gate("smalltalk untouched", r.get("status") == "smalltalk" and "```" not in txt, txt[:80])

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
