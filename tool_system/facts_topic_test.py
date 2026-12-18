"""A fact query is narrowed by its topic, and a past question reads history.

Two rules that were measured wrong on the personal-memory family:

- `source` is provenance the write path fills for every record, not something
  the question said. Counting it as an identifier made every facts query look
  identified, so "do you remember my bike lock" listed the whole store (with
  the bike lock merely first) while "what is my bike lock" answered one row.
  A query that names one topic must return that topic's record and not its
  neighbours.
- a past-tense frame ("what was my wifi before") is not the subject. Read as
  the topic it matched no title and refused a record the store held; the store
  keeps the window a replaced value held, and the answer is that earlier value.

Run with the interpreter the service uses (the engine is reached over MCP):

    python3 tool_system/facts_topic_test.py
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = "/tmp/rebar_suites/facts_topic_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402

fail = 0


def verdict(label, desc, cond, detail=""):
    global fail
    if not cond:
        fail += 1
    print("%-4s %-46s %s %s" % (label, desc,
                                "PASS" if cond else "FAIL",
                                str(detail)[:140]))


def seed():
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    reg = json.load(open(tool_ctl.BUNDLED))
    for t in reg["tools"]:
        sqlite_store.save_records(DATA, t["name"], [])


seed()
ctl = tool_ctl.ToolCtl(data=ROOT)

for topic, value in (("wifi", "net5"), ("bike lock", "7712"),
                     ("garage door", "up then left")):
    ctl.handle("Remember that my %s is %s" % (topic, value))

# --- T1 a reworded question narrows to its topic -------------------------
out = ctl.handle("Do you remember my bike lock?")
rows = out.get("records") or []
titles = [str(r.get("title", "")) for r in rows]
verdict("T1a", "a reworded ask returns only its topic",
        out.get("status") == "done" and titles == ["bike lock"], titles)
verdict("T1b", "and not the neighbouring records",
        "wifi" not in titles and "garage door" not in titles, titles)

# --- T2 a topic nobody taught does not list the store --------------------
out = ctl.handle("Do you remember my locker code?")
rows = out.get("records") or []
verdict("T2", "an unknown topic lists nothing",
        out.get("status") != "done" or not rows,
        [(r.get("title"), r.get("value")) for r in rows])

# --- T3 a past question reads the earlier value --------------------------
ctl.handle("change my wifi to net9")
ctl.handle("confirm")
out = ctl.handle("what was my wifi before?")
past = (out.get("past") or [{}])[0]
verdict("T3a", "past asks are answered, not refused",
        out.get("status") == "done", out.get("status"))
verdict("T3b", "with the value that was replaced",
        past.get("was") == "net5" and past.get("now") == "net9", past)
verdict("T3c", "and the window it held",
        bool(past.get("since")), past.get("since"))

# --- T4 a value nobody replaced has no history ---------------------------
ctl.handle("remember that my allergies is penicillin")
out = ctl.handle("what was my allergies before?")
verdict("T4", "no replacement refuses as no_history",
        out.get("status") == "abstain" and out.get("reason") == "no_history",
        "%s %s" % (out.get("status"), out.get("reason")))

print("\n%d unexpected" % fail)
sys.exit(1 if fail else 0)
