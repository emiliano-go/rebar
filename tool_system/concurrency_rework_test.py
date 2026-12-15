"""Concurrency rework battery - lock scope and registry read copies.

Runs with plain `python3`, no torch and no server. Everything is isolated
under /tmp: the production registry and workspaces are never touched.

What it measures, and the before/after each gate is about:

  * registry reads: `_load` used to `copy.deepcopy` the whole archive on
    every cache hit and cache fill. A read now gets a per-row shallow
    snapshot; only a mutating turn gets a deep copy. Gate: zero deepcopy
    calls on the read path (warm and cold), at least one on the write path,
    and mutations still land in the archive while an earlier snapshot stays
    untouched.
  * turn locks: `_handle_turn` used to hold `self._lock` + an EXCLUSIVE
    flock for the whole turn. In-process turns still serialize (ToolCtl
    turn state lives on the instance - documented, not changed here), but
    across processes a turn now takes the flock SHARED and only a mutation
    takes the exclusive `.write.lock`. Gates measure the legacy
    `_turn_lock` against `_turn_scope` in the same run:
      - 4 readers: legacy ~4 sleeps serial, new ~1 sleep parallel
      - reader behind a 150 ms writer: legacy waits, new does not
      - 4 writers through `_turn_scope`: 20 creates, 20 rows, no loss
"""

import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/tmp/rebar_suites/concurrency_rework"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users"), exist_ok=True)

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


def archive(ctl, tool):
    with open(os.path.join(ctl.data, tool + ".json")) as fh:
        return json.load(fh)


ctl = tool_ctl.ToolCtl(user="alice", data=ROOT)
for word in ("milk", "eggs", "bread", "rice", "soap"):
    rec = ctl.do_create("shopping", {"item": word})
    assert rec, word

# ---------------------------------------------------------------- read copies
real_deepcopy = copy.deepcopy
copies = []


def counting_deepcopy(value, *a, **kw):
    copies.append(1)
    return real_deepcopy(value, *a, **kw)


import core_py.registry_api as registry_api  # noqa: E402


try:
    registry_api.copy.deepcopy = counting_deepcopy
    copies.clear()
    ctl._load_cache.pop("shopping", None)
    cold = ctl._load("shopping")          # cache fill, read path
    cold_copies = len(copies)
    copies.clear()
    warm = ctl._read("shopping")          # cache hit, read path
    warm_copies = len(copies)
finally:
    registry_api.copy.deepcopy = real_deepcopy

gate("read path: cold cache fill makes no deepcopy", cold_copies == 0,
     cold_copies)
gate("read path: warm cache hit makes no deepcopy", warm_copies == 0,
     warm_copies)
gate("read path returns the whole multi-record archive",
     len(cold) == 5 and len(warm) == 5, (len(cold), len(warm)))

try:
    registry_api.copy.deepcopy = counting_deepcopy
    copies.clear()
    with ctl._turn_scope():
        ctl._mark_write()
        ctl._load("shopping")            # mutation path keeps its deep copy
    write_copies = len(copies)
finally:
    registry_api.copy.deepcopy = real_deepcopy
gate("write path still deep-copies (mutation isolation kept)",
     write_copies >= 1, write_copies)

# ------------------------------------------------------------ mutation lands
snapshot = ctl._read("shopping")
target = next(r for r in snapshot if r.get("item") == "milk")
with ctl._turn_scope():
    edited = ctl.do_edit("shopping", target, {"item": "oat milk"})
rows = archive(ctl, "shopping")
gate("edit persists through the write window",
     edited and any(r.get("item") == "oat milk" for r in rows), rows)
gate("an earlier read snapshot is not mutated by an edit",
     target.get("item") == "milk", target)
gate("next read sees the edit",
     any(r.get("item") == "oat milk" for r in ctl._read("shopping")))

with ctl._turn_scope():
    gone = ctl.do_delete("shopping", next(r for r in ctl._read("shopping")
                                        if r.get("item") == "eggs"))
gate("delete persists through the write window", bool(gone))
gate("deleted row is gone from archive and reads",
     not any(r.get("item") == "eggs" for r in archive(ctl, "shopping"))
     and not any(r.get("item") == "eggs" for r in ctl._read("shopping")))

other = tool_ctl.ToolCtl(user="alice", data=ROOT)
with ctl._turn_scope():
    ctl.do_create("shopping", {"item": "tea"})
gate("a second instance sees the write (cache keyed on stat)",
     any(r.get("item") == "tea" for r in other._read("shopping")))

# ------------------------------------------------ a read turn takes no write
calls = []
ctl._ensure_write_lock = lambda: calls.append(1) or True
try:
    q = ctl.handle("what shopping do i have")
    gate("read-only turn never takes the write lock", not calls, calls)
    calls.clear()
    mut = tool_ctl.ToolCtl(user="alice", data=ROOT)
    mut._ensure_write_lock = lambda: calls.append(1) or True
    # an expense create executes immediately (no confirm gate)
    c = mut.handle("spent 5 dollars on lunch")
    gate("mutating turn takes the write lock", bool(calls) and
         c.get("status") == "done", (calls, c))
finally:
    del ctl._ensure_write_lock

# ------------------------------------------------------- lock before / after
SLEEP = 0.08
insts = [tool_ctl.ToolCtl(user="alice", data=ROOT) for _ in range(4)]


def hold(inst, legacy=False, sleep=SLEEP):
    cm = inst._turn_lock() if legacy else inst._turn_scope()
    with cm:
        time.sleep(sleep)


def run_parallel(target, args_list):
    t0 = time.time()
    threads = [threading.Thread(target=target, args=a) for a in args_list]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.time() - t0


legacy_4 = run_parallel(hold, [(i, True) for i in insts])
new_4 = run_parallel(hold, [(i, False) for i in insts])
print("  4 readers: legacy exclusive flock %.3fs -> shared flock %.3fs "
      "(serial floor %.3fs)" % (legacy_4, new_4, 4 * SLEEP))
gate("4 readers no longer serialize across instances",
     new_4 < 2 * SLEEP and legacy_4 >= 3 * SLEEP, (legacy_4, new_4))

one_4 = run_parallel(hold, [(insts[0], False) for _ in range(4)])
print("  4 turns on ONE ToolCtl: %.3fs (documented: serialized by instance "
      "turn state)" % one_4)
gate("documented: one ToolCtl still serializes turns",
     one_4 >= 3 * SLEEP, one_4)

# a reader must not queue behind a writer's slow hold
waits = {}


def writer():
    with insts[0]._turn_scope():
        insts[0]._mark_write()
        time.sleep(0.15)


def reader():
    time.sleep(0.03)
    t0 = time.time()
    with insts[1]._turn_scope():
        pass
    waits["new"] = time.time() - t0


def legacy_reader():
    time.sleep(0.03)
    t0 = time.time()
    with insts[2]._turn_lock():
        pass
    waits["legacy"] = time.time() - t0


tw = threading.Thread(target=writer)
tn = threading.Thread(target=reader)
tw.start()
tn.start()
tw.join()
tn.join()
gate("reader does not wait for a writer's slow I/O",
     waits["new"] < 0.08, waits)

tw = threading.Thread(target=writer)
tl = threading.Thread(target=legacy_reader)
tw.start()
tl.start()
tw.join()
tl.join()
print("  reader behind 150 ms writer: legacy %.3fs -> new %.3fs"
      % (waits["legacy"], waits["new"]))
gate("(before) the legacy exclusive lock did make the reader wait",
     waits["legacy"] > 0.08, waits)

# ------------------------------------------------------ concurrent writers
writers = [tool_ctl.ToolCtl(user="alice", data=ROOT) for _ in range(4)]
errors = []


def write(idx):
    try:
        for n in range(5):
            with writers[idx]._turn_scope():
                writers[idx].do_create(
                    "shopping", {"item": "w%d-%d" % (idx, n)})
    except Exception as e:               # a dead worker must fail the gate
        errors.append(repr(e))


before = len(archive(ctl, "shopping"))
run_parallel(write, [(i,) for i in range(4)])
rows = archive(ctl, "shopping")
gate("concurrent writers lose nothing",
     not errors and len(rows) == before + 20, (len(rows), before, errors[:2]))
gate("every concurrently written row has a unique id",
     len({r.get("id") for r in rows}) == len(rows),
     [r for r in rows if not r.get("id")][:2])

# ------------------------------------------- upgrade under contention
# Two instances share one workspace. `aud` holds the SHARED turn lock for a
# while; `aud2` must still be able to upgrade to the write lock, because the
# shared holder owns no write lock. Upgrading the shared flock itself would
# deadlock here (both hold shared, both want exclusive); the separate
# `.write.lock` is exactly what makes this safe.
aud = tool_ctl.ToolCtl(user="auditor", data=ROOT)
aud2 = tool_ctl.ToolCtl(user="auditor", data=ROOT)
entered = threading.Event()
release = threading.Event()
upgrade_wait = []


def _hold_read():
    with aud._turn_scope():
        entered.set()
        release.wait(5)


def _upgrade():
    entered.wait(5)
    t0 = time.time()
    with aud2._turn_scope():
        aud2._mark_write()
    upgrade_wait.append(time.time() - t0)


t1 = threading.Thread(target=_hold_read)
t2 = threading.Thread(target=_upgrade)
t1.start()
t2.start()
t2.join(5)
release.set()
t1.join(5)
gate("a shared read holder does not block another turn's upgrade",
     bool(upgrade_wait) and upgrade_wait[0] < 0.15, upgrade_wait)

# The serialized upgrade is the load-mutate-save guarantee: the writer that
# waited must still see the row the first writer committed.
up_a = tool_ctl.ToolCtl(user="auditor", data=ROOT)
up_b = tool_ctl.ToolCtl(user="auditor", data=ROOT)
first_in = threading.Event()
up_errors = []


def _writer_slow():
    try:
        with up_a._turn_scope():
            up_a._mark_write()
            up_a.do_create("shopping", {"item": "upgrade-a"})
            first_in.set()
            time.sleep(0.15)
    except Exception as e:
        up_errors.append(repr(e))


def _writer_after():
    try:
        first_in.wait(5)
        with up_b._turn_scope():
            up_b.do_create("shopping", {"item": "upgrade-b"})
    except Exception as e:
        up_errors.append(repr(e))


ta = threading.Thread(target=_writer_slow)
tb = threading.Thread(target=_writer_after)
ta.start()
tb.start()
ta.join(10)
tb.join(10)
up_rows = archive(up_a, "shopping")
gate("a writer that upgraded sees the earlier writer's row (no lost update)",
     not up_errors
     and any(r.get("item") == "upgrade-a" for r in up_rows)
     and any(r.get("item") == "upgrade-b" for r in up_rows),
     (up_errors, up_rows[-3:]))

# ------------------------------------------------ exception path releases
exc_inst = tool_ctl.ToolCtl(user="auditor", data=ROOT)
try:
    with exc_inst._turn_scope():
        exc_inst._mark_write()
        raise RuntimeError("boom")
except RuntimeError:
    pass
gate("an exception in a turn clears its turn state",
     not exc_inst._turn_active()
     and getattr(registry_api._TURN_STATE, "write_fh", None) is None
     and getattr(registry_api._TURN_STATE, "held", None) is None)

try:
    import fcntl as _fcntl
except ImportError:                       # non-POSIX: no flock to inspect
    _fcntl = None
if _fcntl is not None:
    _fh = open(os.path.join(exc_inst.data, ".write.lock"), "a+")
    try:
        _fcntl.flock(_fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        _free = True
    except OSError:
        _free = False
    finally:
        _fh.close()
    gate("the write lock is free after the exception", _free)

# --------------------------------------------- nested turns, other workspace
outer = tool_ctl.ToolCtl(user="auditor", data=ROOT)
inner = tool_ctl.ToolCtl(user="alice", data=ROOT)
with outer._turn_scope():
    outer._mark_write()
    with inner._turn_scope():
        inner._mark_write()
    restored = (outer._turn_active()
                and outer._in_write_transaction()
                and not inner._in_write_transaction())
gate("a nested turn on another workspace restores the outer turn state",
     restored)
gate("the outer write lock is released when the outer turn ends",
     getattr(registry_api._TURN_STATE, "write_fh", None) is None
     and not getattr(registry_api._TURN_STATE, "writing", False))

legacy = tool_ctl.ToolCtl(user="auditor", data=ROOT)
with legacy._turn_lock():
    with legacy._turn_scope():
        legacy._mark_write()
gate("a write taken inside a legacy turn is released with that turn",
     getattr(registry_api._TURN_STATE, "write_fh", None) is None
     and not getattr(registry_api._TURN_STATE, "writing", False))

# ------------------------------------------------ cache / snapshot identity
ino_ctl = tool_ctl.ToolCtl(user="auditor", data=ROOT)
ino_path = ino_ctl._path("shopping")
with open(ino_path, "w") as fh:
    json.dump([{"id": "ino1", "item": "alpha"}], fh)
getattr(ino_ctl, "_load_cache", {}).pop("shopping", None)
first_load = ino_ctl._load("shopping")
st_before = os.stat(ino_path)
tmp_rewrite = ino_path + ".rewrite"
with open(tmp_rewrite, "w") as fh:
    json.dump([{"id": "ino1", "item": "bravo"}], fh)
os.replace(tmp_rewrite, ino_path)
os.utime(ino_path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
second_load = ino_ctl._load("shopping")
gate("cache notices an atomic replace of equal size and mtime",
     first_load[0]["item"] == "alpha" and second_load[0]["item"] == "bravo",
     (first_load, second_load, os.stat(ino_path).st_size, st_before.st_size))

snap = ino_ctl._read("shopping")
snap[0]["item"] = "mutated-by-caller"
gate("a read snapshot cannot mutate the cached rows",
     ino_ctl._read("shopping")[0]["item"] == "bravo")

# ------------------------------------------------------ failed save is clean
save_ctl = tool_ctl.ToolCtl(user="auditor", data=ROOT)
sp = save_ctl._path("shopping")
good_rows = [{"id": "keep1", "item": "keep"}]
with open(sp, "w") as fh:
    json.dump(good_rows, fh)
getattr(save_ctl, "_load_cache", {}).pop("shopping", None)
real_replace = os.replace


def _refuse_replace(*a, **kw):
    raise OSError("rename refused")


os.replace = _refuse_replace
try:
    try:
        save_ctl._save("shopping", [{"id": "lost1", "item": "lost"}])
    except OSError:
        pass
finally:
    os.replace = real_replace
leftovers = [f for f in os.listdir(os.path.dirname(sp))
             if f.startswith("shopping.json.tmp.")]
with open(sp) as fh:
    on_disk = json.load(fh)
gate("a failed save keeps the old archive and leaves no temp file",
     on_disk == good_rows and not leftovers, (on_disk, leftovers))
if _fcntl is not None:
    _fh = open(os.path.join(save_ctl.data, ".write.lock"), "a+")
    try:
        _fcntl.flock(_fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        _free = True
    except OSError:
        _free = False
    finally:
        _fh.close()
    gate("a failed save releases its write lock", _free)

# ------------------------------------------------------ across processes
# Threads in one process prove the code path; only separate processes prove
# the flock itself. A child records the interval it held the lock, so two
# intervals overlapping is direct evidence the turns ran together.
CHILD = r'''
import sys, time
sys.path.insert(0, sys.argv[1])
import rebartools.tool_ctl as tc
ctl = tc.ToolCtl(user=sys.argv[2], data=sys.argv[3])
mode, budget, marker, tag = (sys.argv[4], sys.argv[5], sys.argv[6],
                             sys.argv[7])
if mode == "creates":
    for n in range(int(budget)):
        with ctl._turn_scope():
            ctl.do_create("shopping", {"item": "mp-%s-%d" % (tag, n)})
    print("done", flush=True)
else:
    cm = ctl._turn_lock() if mode == "legacy_read" else ctl._turn_scope()
    with cm:
        if mode == "write":
            ctl._mark_write()
        if marker:
            open(marker, "w").write("locked")
        t0 = time.time()
        time.sleep(float(budget))
        t1 = time.time()
    print("%.6f %.6f" % (t0, t1), flush=True)
'''


def spawn(mode, budget, marker="", tag=""):
    return subprocess.Popen(
        [sys.executable, "-c", CHILD, HERE, "auditor", ROOT, mode,
         str(budget), marker, tag],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def intervals(procs):
    out = []
    for p in procs:
        so, se = p.communicate(timeout=60)
        if p.returncode:
            raise RuntimeError("child failed: %s" % se[-400:])
        t0, t1 = so.split()
        out.append((float(t0), float(t1)))
    return out


def overlap(ivs):
    return min(t1 for _, t1 in ivs) - max(t0 for t0, _ in ivs)


gate("(cross-process) two read turns overlap",
     overlap(intervals([spawn("read", 0.35), spawn("read", 0.35)])) > 0.15)
gate("(cross-process) the legacy exclusive lock still serializes reads",
     overlap(intervals([spawn("legacy_read", 0.3),
                        spawn("legacy_read", 0.3)])) < 0.05)

marker = os.path.join(ROOT, "writer.marker")
try:
    os.unlink(marker)
except OSError:
    pass
pw = spawn("write", 0.5, marker)
deadline = time.time() + 10
while not os.path.exists(marker) and time.time() < deadline:
    time.sleep(0.005)
ivs = intervals([pw, spawn("read", 0.1)])
gate("(cross-process) a reader does not wait for a writer", overlap(ivs) > 0.05,
     ivs)

try:
    os.unlink(marker)
except OSError:
    pass
pw1 = spawn("write", 0.4, marker)
deadline = time.time() + 10
while not os.path.exists(marker) and time.time() < deadline:
    time.sleep(0.005)
pw2 = spawn("write", 0.1)
gate("(cross-process) two writers do not overlap", overlap(
    intervals([pw1, pw2])) < 0.02)

aud_rows_before = len(archive(aud, "shopping"))
mp_procs = [spawn("creates", 4, tag="p%d" % i) for i in range(3)]
for p in mp_procs:
    p.communicate(timeout=120)
mp_rows = archive(aud, "shopping")
gate("(cross-process) concurrent writers lose nothing",
     len(mp_rows) == aud_rows_before + 12
     and len({r.get("id") for r in mp_rows}) == len(mp_rows),
     (len(mp_rows), aud_rows_before))

print("\nCONCURRENCY-REWORK-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
