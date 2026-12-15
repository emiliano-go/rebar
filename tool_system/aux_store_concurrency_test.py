"""Aux-store concurrency battery - learn/repairs/plan cross-process writes.

Runs with plain `python3`, no torch and no server. Everything is isolated
under /tmp; the production registry and workspaces are never touched.

Why this exists: the turn lock is SHARED for readers now and only a record
mutation upgrades to the exclusive `.write.lock`. Aux stores saved during a
turn without that upgrade were only serialized by the old exclusive turn
lock, so two processes could each read/append/save the same store and one
entry vanished. Probe:

    two processes read/append/save learn.json under `_turn_scope`
      before: ['b']          (lost 'a')
      legacy `_turn_lock`: ['b', 'a']
      after:  ['b', 'a']     (both, in either order)

Gates:
  * two REAL processes append to learn.json, learned_repairs.json and
    plan.json under `_turn_scope`; both entries survive and the file stays
    parseable JSON
  * a turn that raises releases its write lock
  * an aux save that fails releases its write lock and keeps the old store
  * a child process that dies mid-turn leaves no held lock
"""

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/tmp/rebar_suites/aux_store_concurrency"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT, exist_ok=True)

os.environ["REBAR_REGISTRY_FILE"] = os.path.join(ROOT, "registry.json")
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402

shutil.copy(tool_ctl.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])

fail = 0


def gate(name, ok, detail=""):
    global fail
    print("%-62s %s%s" % (name, "PASS" if ok else "FAIL",
                          (" - " + str(detail)[:200]) if not ok else ""))
    if not ok:
        fail += 1


try:
    import fcntl
except ImportError:                       # non-POSIX: no flock to inspect
    fcntl = None


def lock_free(path):
    fh = open(path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False
    finally:
        fh.close()


# --------------------------------------------------- two real processes
# Each child reads its store, waits until its peer has also read, appends one
# entry and saves. The barrier is what makes the race deterministic: both
# hold the same snapshot before either writes.
CHILD = r'''
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
import rebartools.tool_ctl as tc
ctl = tc.ToolCtl(user="probe", data=sys.argv[2])
store, tag = sys.argv[3], sys.argv[4]
ready = os.path.join(ctl.data, "ready-" + tag)
peer = os.path.join(ctl.data, "ready-" + ("b" if tag == "a" else "a"))
with ctl._turn_scope():
    if store == "learn":
        rows = ctl._learn_get()
    elif store == "repairs":
        rows = ctl._repairs_get()
    else:
        rows = ctl.plan
    open(ready, "w").write("1")
    deadline = time.time() + 10
    while not os.path.exists(peer) and time.time() < deadline:
        time.sleep(0.005)
    if store == "learn":
        rows.append({"from": tag, "to": None, "created": "probe"})
        ctl._learn_save()
    elif store == "repairs":
        rows[tag] = {"repair": "r-" + tag, "tool": "probe",
                     "source": "probe", "created": "probe", "used": 0,
                     "last": None}
        ctl._save_repairs()
    else:
        ctl.plan = {"steps": [{"text": tag, "status": "pending",
                               "result": None}],
                    "bindings": {tag: 1}}
        ctl._plan_save()
print("done", flush=True)
'''


def two_process_round(store):
    """Wipe the workspace, run the two-process append, return the store."""
    shutil.rmtree(os.path.join(ROOT, "users"), ignore_errors=True)
    procs = [subprocess.Popen(
        [sys.executable, "-c", CHILD, HERE, ROOT, store, tag],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for tag in ("a", "b")]
    errs = []
    for p in procs:
        so, se = p.communicate(timeout=120)
        if p.returncode:
            errs.append(se[-300:])
    data = os.path.join(ROOT, "users", "probe")
    if store == "learn":
        path = os.path.join(data, "learn.json")
    elif store == "repairs":
        path = os.path.join(data, "learned_repairs.json")
    else:
        path = os.path.join(data, "plan.json")
    try:
        with open(path) as fh:
            got = json.load(fh)
        parseable = True
    except (OSError, ValueError) as e:
        got, parseable = None, False
        errs.append("unparseable %s: %s" % (path, e))
    return got, parseable, errs


learned, ok, errs = two_process_round("learn")
gate("learn.json: two processes keep both entries",
     ok and not errs
     and {e.get("from") for e in learned} >= {"a", "b"}, (learned, errs))
gate("learn.json stays parseable JSON", ok)

repairs, ok, errs = two_process_round("repairs")
gate("learned_repairs.json: two processes keep both entries",
     ok and not errs and {"a", "b"} <= set(repairs or {}), (repairs, errs))
gate("learned_repairs.json stays parseable JSON", ok)

plan, ok, errs = two_process_round("plan")
steps = {s.get("text") for s in (plan or {}).get("steps", [])}
gate("plan.json: two processes keep both steps",
     ok and not errs and {"a", "b"} <= steps, (plan, errs))
gate("plan.json stays parseable JSON", ok)

# ------------------------------------------- a failed turn releases the lock
exc = tool_ctl.ToolCtl(user="probe", data=ROOT)
try:
    with exc._turn_scope():
        exc._mark_write()
        raise RuntimeError("boom")
except RuntimeError:
    pass
if fcntl is not None:
    gate("an exception in a turn releases the write lock",
         lock_free(os.path.join(exc.data, ".write.lock")))

# ------------------------------------- a failed aux save releases the lock
sv = tool_ctl.ToolCtl(user="probe", data=ROOT)
sv._learn_get().append({"from": "kept", "to": None, "created": "probe"})
sv._learn_save()
before_rows = sv._learn_read()
real_replace = os.replace


def _refuse_replace(*a, **kw):
    raise OSError("rename refused")


os.replace = _refuse_replace
try:
    try:
        sv._learn_get().append({"from": "lost", "to": None,
                                "created": "probe"})
        sv._learn_save()
    except OSError:
        pass
finally:
    os.replace = real_replace
if fcntl is not None:
    gate("a failed aux save releases the write lock",
         lock_free(os.path.join(sv.data, ".write.lock")))
gate("a failed aux save leaves the store intact and parseable",
     sv._learn_read() == before_rows, (before_rows, sv._learn_read()))

# --------------------------------- a child dying mid-turn leaves no lock
CRASH = r'''
import sys
sys.path.insert(0, sys.argv[1])
import rebartools.tool_ctl as tc
ctl = tc.ToolCtl(user="probe", data=sys.argv[2])
with ctl._turn_scope():
    ctl._mark_write()
    raise SystemExit(3)
'''
p = subprocess.run([sys.executable, "-c", CRASH, HERE, ROOT],
                   capture_output=True, text=True, timeout=60)
if fcntl is not None:
    gate("a child that dies mid-turn leaves the write lock free",
         p.returncode == 3
         and lock_free(os.path.join(ROOT, "users", "probe", ".write.lock")),
         (p.returncode, p.stderr[-200:]))

print("\nAUX-STORE-CONCURRENCY-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
