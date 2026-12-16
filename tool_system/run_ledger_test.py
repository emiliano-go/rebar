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
import time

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
DEL_ITEM = dict(ITEM, actions=["create", "query", "edit", "delete"])


def world(item=ITEM):
    root = tempfile.mkdtemp(prefix="ledger_")
    os.makedirs(os.path.join(root, "users", "b"))
    with open(os.path.join(root, "users", "b", "cellar.json"), "w") as fh:
        fh.write("[]")
    ctl = ToolCtl(user="b", data=root, registry={"tools": [dict(item)]})
    return root, ctl


def rows(root):
    with open(os.path.join(root, "users", "b", "cellar.json")) as fh:
        return json.load(fh)


def journal(ctl, tool="cellar"):
    path = os.path.join(ctl.data, "journal_%s.jsonl" % tool)
    out = []
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def ledger(root):
    path = os.path.join(root, run_ledger.LEDGER_NAME)
    out = []
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def crash_before_checkpoint(root, pipe, name, item=ITEM):
    """Run `pipe` in a child that is kill -9'd after its first mutation.

    The checkpoint is where the result becomes durable, so dying inside it
    leaves exactly the window the intent record exists for: the record tool
    already wrote, the ledger does not know it.
    """
    script = r'''
import os, signal, sys
sys.path.insert(0, %r)
import pipeline as pl, run_ledger
from rebartools.tool_ctl import ToolCtl
root = %r
ctl = ToolCtl(user="b", data=root, registry={"tools": [%s]})
def checkpoint(self, *a, **k):
    os.kill(os.getpid(), signal.SIGKILL)
run_ledger.RunGate.checkpoint = checkpoint
gate = run_ledger.RunGate(ctl.data, %r)
key = run_ledger.slot_key(%r, "k")
pl.run_pipeline(ctl, %s, gate=gate, key=key)
''' % (HERE, root, item, name, name, pipe)
    return subprocess.run([sys.executable, "-c", script],
                          capture_output=True, text=True, timeout=120)


def resume(ctl, pipe, name):
    return pl.run_pipeline(ctl, pipe,
                           gate=run_ledger.RunGate(ctl.data, name),
                           key=run_ledger.slot_key(name, "k"))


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

# L4: a legacy unfinished run (no owner recorded) too old to belong to anyone
# is abandoned, then re-run. Age is the only evidence such a line offers.
root, ctl = world()
gate_ = run_ledger.RunGate(ctl.data, "old")
stale = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
    seconds=run_ledger.ORPHAN_SECONDS + 5)
gate_._append({"type": "begin", "run_id": "legacy-1", "key": "old-key",
               "at": run_ledger._iso(stale)})
state, _rid, _stored = gate_.begin("old-key")
gate("a stale ownerless run is abandoned, not resumed",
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

# L8: a run whose owner is still alive is not reclaimed, however old it looks
root, ctl = world()
held = run_ledger.RunGate(ctl.data, "live")
held.begin("live-key", now=stale)
contender = run_ledger.RunGate(ctl.data, "live")
state, _rid, _stored = contender.begin("live-key")
gate("a live owner blocks reclaim after ORPHAN_SECONDS",
     state == "resuming", state)
contender.release()
held.release()

# L9: a dead owner, or a pid reused by another process, is reclaimed at once
# without losing the steps the old owner recorded
root, ctl = world()
gone = run_ledger.RunGate(ctl.data, "dead")
gone._append({"type": "begin", "run_id": "dead-1", "key": "dead-key",
              "at": run_ledger._iso(stale), "pid": 2 ** 22 + 12345,
              "pid_start": "1"})
dead_gate = run_ledger.RunGate(ctl.data, "dead")
state, rid, _stored = dead_gate.begin("dead-key")
gate("a dead owner is reclaimed, keeping its steps",
     state == "resuming" and rid == "dead-1", (state, rid))
dead_gate.release()
reused = run_ledger.RunGate(ctl.data, "reuse")
reused._append({"type": "begin", "run_id": "reuse-1", "key": "reuse-key",
                "at": run_ledger._iso(stale), "pid": os.getpid(),
                "pid_start": "0"})
reuse_gate = run_ledger.RunGate(ctl.data, "reuse")
state, _rid, _stored = reuse_gate.begin("reuse-key")
gate("a reused pid is reclaimed by start time", state == "resuming", state)
reuse_gate.release()

# L10: a run held by another process is waited for, not reclaimed, even when
# its recorded age is past ORPHAN_SECONDS
root, _ctl = world()
started = os.path.join(root, "contender.started")
answer = os.path.join(root, "contender.answer")
holder_src = r'''
import datetime, sys
sys.path.insert(0, %r)
import run_ledger
g = run_ledger.RunGate(%r, "held")
stale = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
    seconds=run_ledger.ORPHAN_SECONDS + 5)
g.begin("held-key", now=stale)
print("held", flush=True)
sys.stdin.readline()
''' % (HERE, root)
contender_src = r'''
import sys
sys.path.insert(0, %r)
import run_ledger
open(%r, "w").write("started")
state, _rid, _stored = run_ledger.RunGate(%r, "held").begin("held-key")
open(%r, "w").write(state)
''' % (HERE, started, root, answer)
holder = subprocess.Popen([sys.executable, "-c", holder_src],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True)
held_line = holder.stdout.readline().strip()
worker = subprocess.Popen([sys.executable, "-c", contender_src])
deadline = time.time() + 10
while not os.path.exists(started) and time.time() < deadline:
    time.sleep(0.05)
time.sleep(0.6)
blocked = not os.path.exists(answer)
holder.stdin.write("go\n")
holder.stdin.flush()
holder.wait(timeout=30)
worker.wait(timeout=30)
answer_state = (open(answer).read().strip()
                if os.path.exists(answer) else "missing")
gate("another process's live run blocks reclaim",
     held_line == "held" and blocked and answer_state == "resuming",
     (held_line, blocked, answer_state))

# L11: kill -9 between a create and its checkpoint -> the resumed run
# reconciles from the journal and does not create the record twice
root, ctl = world()
gap = {"name": "gap", "version": 1, "steps": [
    {"id": "a", "tool": "cellar", "action": "create", "args": {"title": "a"},
     "depends_on": []},
    {"id": "b", "tool": "cellar", "action": "create", "args": {"title": "b"},
     "depends_on": ["a"]}]}
p = crash_before_checkpoint(root, gap, "gap")
before = [r.get("title") for r in rows(root)]
resumed = resume(ctl, gap, "gap")
after = sorted(r.get("title") for r in rows(root))
creates = [e for e in journal(ctl) if e.get("action") == "create"]
gate("a create killed before its checkpoint is reconciled, not replayed",
     p.returncode != 0 and before == ["a"] and resumed["status"] == "done"
     and after == ["a", "b"] and len(creates) == 2,
     (p.returncode, before, resumed.get("status"), after, len(creates)))

# L12: the same window on a delete -> the target is not deleted twice (the
# second delete would fail on the missing record, so "done" proves it)
root, ctl = world(DEL_ITEM)
rec = ctl.do_create("cellar", {"title": "rioja"})
drop = {"name": "drop", "version": 1, "steps": [
    {"id": "d1", "tool": "cellar", "action": "delete",
     "args": {"id": rec["id"]}, "depends_on": []}]}
p = crash_before_checkpoint(root, drop, "drop", DEL_ITEM)
gone = rows(root) == []
resumed = resume(ctl, drop, "drop")
deletes = [e for e in journal(ctl) if e.get("action") == "delete"]
gate("a delete killed before its checkpoint is not executed twice",
     p.returncode != 0 and gone and resumed["status"] == "done"
     and rows(root) == [] and len(deletes) == 1,
     (p.returncode, gone, resumed.get("status"), len(deletes)))

# L13: an intent whose mutation cannot be proven either way fails the run
# closed (archive rewritten behind the journal's back: no evidence at all)
root, ctl = world(DEL_ITEM)
rec = ctl.do_create("cellar", {"title": "rioja"})
archive = os.path.join(ctl.data, "cellar.json")
with open(archive) as fh:
    kept = [r for r in json.load(fh) if r.get("id") != rec["id"]]
with open(archive, "w") as fh:
    json.dump(kept, fh)
g = run_ledger.RunGate(ctl.data, "unk")
_state, rid, _stored = g.begin("unk-key")
g.intent(rid, "d1", {"tool": "cellar", "action": "delete",
                    "args": {"id": rec["id"]}, "target": str(rec["id"]),
                    "baseline": len(journal(ctl)), "digest": "x"})
g.release()
res = pl.run_pipeline(ctl, drop,
                      gate=run_ledger.RunGate(ctl.data, "unk"),
                      key="unk-key")
gate("an unprovable intent fails closed and names the step",
     res["status"] == "failed" and res.get("failed_step") == "d1"
     and "cannot be reconciled" in res.get("reason", "")
     and rows(root) == [], res)

# L14: a query writes no intent, and a query killed before its checkpoint
# resumes by simply running again (reads are safe to repeat)
root, ctl = world()
ctl.do_create("cellar", {"title": "rioja"})
ask = {"name": "ask", "version": 1, "steps": [
    {"id": "q1", "tool": "cellar", "action": "query", "args": {},
     "depends_on": []}]}
p = crash_before_checkpoint(root, ask, "ask")
resumed = resume(ctl, ask, "ask")
intents = [r for r in ledger(root) if r.get("type") == "intent"]
answer = json.loads(resumed.get("results", {}).get("q1") or "{}")
gate("a query writes no intent and resumes by re-reading",
     p.returncode != 0 and resumed["status"] == "done"
     and answer.get("count") == 1 and not intents,
     (p.returncode, resumed.get("status"), answer.get("count"),
      len(intents)))

print("run_ledger_test: %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
