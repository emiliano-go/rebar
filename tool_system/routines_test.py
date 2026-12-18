"""Phase B: a habit that answers which tool, and never what a field says.

The plan wanted habits that fill an empty field from repetition. Every field in
this registry is a stated value, so that shape was refused. This is the shape
that survives: where a word has actually been filed, remember the cabinet, and
answer only when no keyword, noun or slip named a tool at all.

Doctrine under test:
- three consistent filings, most evidence on one tool, freshness in the window
- a stated tool always wins, so a routine is never consulted when a keyword or
  a noun already answered
- two tools with evidence settle nothing, and a contradicting filing suspends
  the routine instead of being averaged away
- a person's own filings settle it; the organisation answers only for words
  that person has never filed, and only on the group floor
"""
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Engine rules, so open the engine in process: the proxy's strict surface
# deliberately does not expose private helpers like _routines_path.
import rebartools.tool_ctl as _proxy
try:
    import engine_inproc as tool_ctl
except Exception:  # pragma: no cover - a checkout without the engine
    tool_ctl = _proxy
from core_py import sqlite_store

ROOT = tempfile.mkdtemp(prefix="rebar_routines_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ.pop("REBAR_CAPTURE", None)
os.environ.pop("REBAR_ORG", None)

TODAY = time.strftime("%Y-%m-%d")


def check(msg, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + msg + ("" if ok else "  | " + str(detail)))
    return 0 if ok else 1


def wipe():
    if os.path.isdir(ROOT):
        shutil.rmtree(ROOT)
    os.makedirs(ROOT)


def ctl(user="ana"):
    return tool_ctl.ToolCtl(user=user, data=ROOT)


def seed(c, tool, items, uid=None):
    """Write records into a tool's SQLite archive."""
    data_dir = c.data if uid is None else os.path.join(ROOT, "users", uid)
    recs = [{"id": "%s%d" % (tool, i), "item": it, "qty": 1}
            for i, it in enumerate(items)]
    sqlite_store.save_records(data_dir, tool, recs)
    return data_dir


def put_routines(c, d):
    with open(c._routines_path(), "w") as fh:
        json.dump({"version": 1, "routines": d}, fh)


fails = 0

# H1: three filings and the word resolves where it was filed
wipe()
c = ctl()
seed(c, "shopping", ["zorbex coffee", "zorbex tea", "zorbex soap"])
der = c.derive_routines()
r1 = c.route("zorbex")
fails += check("H1 a filed word resolves to its tool",
               r1 == "shopping" and "zorbex" in der
               and der["zorbex"]["shopping"]["n"] == 3, [r1, sorted(der)[:4]])

# H2: two tools with evidence settle nothing
wipe()
c = ctl()
seed(c, "shopping", ["zorbex coffee", "zorbex tea", "zorbex soap"])
seed(c, "expenses", ["zorbex coffee", "zorbex tea", "zorbex soap"])
c.derive_routines()
fails += check("H2 a word filed under two tools routes nowhere",
               c.route("zorbex") is None, c.route("zorbex"))

# H3: below the floor there is no routine
wipe()
c = ctl()
seed(c, "shopping", ["zorbex coffee", "zorbex tea"])
c.derive_routines()
fails += check("H3 two filings are not a routine",
               c.route("zorbex") is None, c.route("zorbex"))

# H4: a stated tool wins, and the routine is never even consulted
wipe()
c = ctl()
put_routines(c, {"meeting": {"shopping": {"n": 9, "last": TODAY}}})
fails += check("H4 a keyword beats a routine",
               c.route("schedule a meeting") == "meetings",
               c.route("schedule a meeting"))

# H5: a filing older than the window is forgotten
wipe()
c = ctl()
put_routines(c, {"zorbex": {"shopping": {"n": 9, "last": "2025-01-01"}}})
fails += check("H5 a stale filing is forgotten",
               c.route("zorbex") is None, c.route("zorbex"))

# H6: a contradicting newest filing suspends the routine
wipe()
c = ctl()
put_routines(c, {"zorbex": {"shopping": {"n": 5, "last": "2026-01-01"},
                            "expenses": {"n": 1, "last": TODAY}}})
fails += check("H6 a contradicting filing suspends",
               c.route("zorbex") is None, c.route("zorbex"))

# H7: the organisation half answers a word nobody filed locally
wipe()
os.environ["REBAR_ORG"] = "acme"
c = ctl("ana")
for uid in ("ana", "bo", "cy"):
    seed(c, "shopping", ["zorbex coffee", "zorbex tea"], uid=uid)
rep = c.consolidate_routines()
dan = ctl("dan")
org_hit = dan.route("zorbex")
fails += check("H7 the organisation answers a word nobody filed locally",
               org_hit == "shopping" and rep["routines"] == 1
               and dan._routines_get() == {}, [org_hit, rep])

# H8: one person's filings are not a group convention
wipe()
c = ctl("ana")
seed(c, "shopping", ["zorbex coffee", "zorbex tea", "zorbex soap"]
     + ["zorbex flour", "zorbex salt", "zorbex oil"], uid="ana")
rep8 = c.consolidate_routines()
os.environ.pop("REBAR_ORG", None)
fails += check("H8 one person cannot make an organisation routine",
               rep8["routines"] == 0, rep8)

print("")
print("routines: %d FAIL" % fails if fails else "routines: all pass")
sys.exit(1 if fails else 0)
