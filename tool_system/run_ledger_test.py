"""Run-ledger suite: a scheduled pipeline runs once per due instant.

The three failures this suite covers are the ones a single-process test cannot
catch honestly:

  * two workers on one due instant (two processes, real flock);
  * a crash between the run and the state save (simulated: same key again);
  * kill -9 between two mutations (a step recorded is never applied twice).

Runs are deterministic and use throwaway data roots.
"""
import datetime
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")

import run_ledger  # noqa: E402
import pipeline as pl  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:300]))


ITEM = {"name": "cellar", "keywords": ["cellar", "wine"],
        "archive": "cellar.json", "actions": ["create", "query"],
        "id_prefix": "w", "fields": {"title": "keyword"},
        "nouns": {"specific": ["rioja"], "generic": ["wine"]}}


def world():
    root = tempfile.mkdtemp(prefix="ledger_")
    os.makedirs(os.path.join(root, "users", "b"))
    with open(os.path.join(root, "users", "b", "cellar.json"), "w") as fh:
        fh.write("[]")
    ctl = ToolCtl(user="b", data=root, registry={"tools": [dict(ITEM)]})
    return root, ctl


def rows(root):
    with open(os.path.join(root, "users", "b", "cellar.json")) as fh:
        return json.load(fh)


PIPE = {"name": "one", "version": 1, "steps": [
    {"id": "s1", "tool": "cellar", "action": "create",
     "args": {"title": "rioja"}, "depends_on": []}]}


# L1: two processes, one due instant -> the record is written once
root, _ctl = world()
script = r'''
import json, os, sys
sys.path.insert(0, %r)
import pipeline as pl, run_ledger
from rebartools.tool_ctl import ToolCtl
root = %r
ctl = ToolCtl(user="b", data=root, registry={"tools": [%s]})
gate = run_ledger.RunGate(ctl.data, "one")
key = run_ledger.slot_key("one", "2026-12-16T00:00:00+00:00")
print(json.dumps(pl.run_pipeline(ctl, %s, gate=gate, key=key)))
''' % (HERE, root, ITEM, PIPE)
procs = [subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) for _ in range(4)]
outs = []
for pr in procs:
    out, err = pr.communicate(timeout=120)
    outs.append(out.strip() or err.strip()[-200:])
gate("concurrent workers: one run, the rest skip",
     len(rows(root)) == 1
     and sum(1 for o in outs if '"status": "done"' in o) == 1,
     (outs, [r.get("title") for r in rows(root)]))

# L2: the same due instant asked again after the state save was lost
root, ctl = world()
gate_ = run_ledger.RunGate(ctl.data, "one")
key = run_ledger.slot_key("one", "2026-12-16T00:00:00+00:00")
first = pl.run_pipeline(ctl, PIPE, gate=gate_, key=key)
again = pl.run_pipeline(ctl, PIPE, gate=run_ledger.RunGate(ctl.data, "one"),
                        key=key)
gate("a finished slot is skipped, not re-run",
     first["status"] == "done" and again["status"] == "skipped"
     and len(rows(root)) == 1, (first.get("status"), again.get("status"),
                                len(rows(root))))

# L3: kill -9 between two mutations -> resume starts at the unrecorded step
root, ctl = world()
two = {"name": "two", "version": 1, "steps": [
    {"id": "a", "tool": "cellar", "action": "create", "args": {"title": "a"},
     "depends_on": []},
    {"id": "b", "tool": "cellar", "action": "create",
     "args": {"title": "b"}, "depends_on": ["a"]}]}
crash = r'''
import os, signal, sys
sys.path.insert(0, %r)
import pipeline as pl, run_ledger
from rebartools.tool_ctl import ToolCtl
root = %r
ctl = ToolCtl(user="b", data=root, registry={"tools": [%s]})
orig = pl.record_entry
calls = [0]
def entry(c, e):
    calls[0] += 1
    orig(c, e)
    if calls[0] == 1:
        os.kill(os.getpid(), signal.SIGKILL)
pl.record_entry = entry
gate = run_ledger.RunGate(ctl.data, "two")
key = run_ledger.slot_key("two", "2026-12-16T01:00:00+00:00")
pl.run_pipeline(ctl, %s, gate=gate, key=key)
''' % (HERE, root, ITEM, two)
p = subprocess.run([sys.executable, "-c", crash], capture_output=True, text=True,
                   timeout=120)
killed = p.returncode != 0
before = [r.get("title") for r in rows(root)]
gate_ = run_ledger.RunGate(ctl.data, "two")
resumed = pl.run_pipeline(ctl, two, gate=gate_,
                          key=run_ledger.slot_key("two", "2026-12-16T01:00:00+00:00"))
after = [r.get("title") for r in rows(root)]
gate("the worker was killed after the first step", killed and before == ["a"],
     (p.returncode, before, p.stderr[-200:]))
gate("resume applies only the unrecorded step",
     resumed["status"] == "done" and sorted(after) == ["a", "b"],
     (resumed.get("status"), after))

# L4: an unfinished run too old to belong to anyone is abandoned, then re-run
root, ctl = world()
gate_ = run_ledger.RunGate(ctl.data, "old")
stale = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
    seconds=run_ledger.ORPHAN_SECONDS + 5)
gate_.begin("old-key", now=stale)
state, _rid, _stored = gate_.begin("old-key")
gate("a stale unfinished run is abandoned, not resumed",
     state == "fresh", state)

# L5: a torn last line from kill -9 is discarded, not fatal
with open(gate_.path, "a") as fh:
    fh.write('{"type": "step", "run_id": "hal')
state, _rid, _stored = gate_.begin("after-torn")
gate("a torn ledger line does not break replay", state == "fresh", state)

# L6: last() reports the finished run for the state entry, and is None when
# this data root never finished one
root6, ctl6 = world()
_g6 = run_ledger.RunGate(ctl6.data, "six")
_g6.begin(run_ledger.slot_key("six", "k"), now=None)
_g6.finish(_g6._slot(_g6._runs(), run_ledger.slot_key("six", "k"))[1][0],
           "done")
got = run_ledger.RunGate(ctl6.data, "six").last()
gate("last() reports a finished run", got is not None and got[0] == "done", got)
gate("last() is None before any finish",
     run_ledger.RunGate(ctl.data, "never").last() is None)

# L7: a failed step does not finish the run, so the next attempt resumes it
root, ctl = world()
gate_ = run_ledger.RunGate(ctl.data, "f")
failing = {"name": "f", "version": 1, "steps": [
    {"id": "s1", "tool": "nope", "args": {}, "depends_on": []}]}
res = pl.run_pipeline(ctl, failing, gate=gate_, key="fk")
gate("a failed run is not recorded as done",
     res["status"] == "failed" and run_ledger.RunGate(ctl.data, "f").last()
     is None, res.get("status"))

print("run_ledger_test: %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
