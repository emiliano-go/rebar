"""End-to-end test: a settled labelling rule becomes procedural memory.

REBAR_TOTEM=1 + REBAR_TOTEM_PROJECT=<tmp> so nothing touches the real store.
Covers: a settled rule is written as a procedure, settling the same label again
supersedes the rule instead of adding a second contradicting one, a label that
was never a rule writes nothing, and the wiring off writes nothing at all.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = tempfile.mkdtemp(prefix="rebar_proc_")
DATA = tempfile.mkdtemp(prefix="rebar_procdata_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = ROOT

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from totem_client import TotemClient  # noqa: E402

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    ok = ok and bool(cond)


def procedures(query="olive"):
    c = TotemClient(project=ROOT)
    return c.memory_search(query=query, tags=["rebar", "procedure"],
                           limit=10) or []


try:
    ctl = tool_ctl.ToolCtl(user="probe", data=DATA)

    ctl._label_settle("olive oil", "separate")
    got = procedures()
    check("a settled rule is written as a procedure", len(got) == 1,
          [g.get("title") for g in got])
    check("it says what to do, not only what is true",
          bool(got) and "its own line" in str(got[0].get("statement", "")),
          got[0].get("statement") if got else "")
    check("it is tagged to the person it was learned from",
          bool(got) and any("user:probe" in t for t in (got[0].get("tags") or [])),
          got[0].get("tags") if got else "")

    ctl._label_settle("olive oil", "same")
    got = procedures()
    check("settling it again replaces the rule rather than doubling it",
          len(got) == 1, [g.get("title") for g in got])
    check("and the statement follows the newer answer",
          bool(got) and "same line" in str(got[0].get("statement", "")),
          got[0].get("statement") if got else "")
    check("and the heading does too, so the two cannot disagree",
          bool(got) and "same line" in str(got[0].get("title", "")),
          got[0].get("title") if got else "")

    ctl._label_settle("oats", "separate")
    check("a single word is not a settled label", len(procedures()) == 1,
          [g.get("title") for g in procedures()])

    ctl._label_settle("olive paste", "bogus")
    check("a verdict that is neither answer writes nothing",
          len([g for g in procedures() if "olive paste" in
               str(g.get("title"))]) == 0)

    os.environ["REBAR_TOTEM"] = "0"
    ctl2 = tool_ctl.ToolCtl(user="probe", data=DATA)
    ctl2._label_settle("olive spread", "separate")
    os.environ["REBAR_TOTEM"] = "1"
    check("with the mirror off nothing is written",
          len([g for g in procedures() if "olive spread" in
               str(g.get("title"))]) == 0,
          [g.get("title") for g in procedures()])
finally:
    print("PROCEDURE-TEST-%s" % ("DONE" if ok else "FAILED"))
    sys.exit(0 if ok else 1)
