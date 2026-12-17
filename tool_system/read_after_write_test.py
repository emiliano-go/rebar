"""A turn sees every row written before it, from every write path.

The turn reads its user's store, <data_root>/users/<user>/rebar.db. This suite
seeds through that store (never a hand-written JSON file), asks a real turn,
and then proves the read-only path did not pay for the reload it did not need:

  1. a direct storage write (sqlite_store.save_records) is visible to a turn;
  2. a turn that writes is visible to the next turn, and asking twice does
     not duplicate the row;
  3. two controllers on one data root see each other's writes;
  4. a read-only turn is served from the cache: no reload, no version bump.

Hermetic: every scenario gets its own root under /var/tmp (never /tmp).
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("TMPDIR", "/var/tmp")

from core_py import sqlite_store  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

fails = 0
roots = []


def gate(name, ok, note=""):
    global fails
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       ("  <- " + str(note)[:220]) if note else ""))
    if not ok:
        fails += 1


def fresh(user="probe"):
    root = tempfile.mkdtemp(prefix="read_after_write_", dir="/var/tmp")
    roots.append(root)
    return root, tool_ctl.ToolCtl(user=user, data=root)


def ask(ctl, text):
    return ctl.handle(text)


try:
    # 1. a direct storage write is visible to the next turn
    root, ctl = fresh()
    rows = [{"item": "coffee", "amount": 12, "date": "2026-12-01"}]
    v1 = sqlite_store.save_records(ctl.data, "expenses", rows)
    loaded = sqlite_store.load_records(ctl.data, "expenses")
    r = ask(ctl, "how much did i spend in total")
    gate("save_records round-trips through the store",
         loaded == (v1, rows), loaded)
    gate("a turn sees a direct storage write",
         r.get("status") == "done" and r.get("sum") == 12.0
         and r.get("count") == 1,
         (r.get("status"), r.get("sum"), r.get("count")))
    v2 = sqlite_store.save_records(ctl.data, "expenses", rows + rows)
    gate("every save bumps the version", v2 == v1 + 1, (v1, v2))

    # 2. a turn write is visible to the next turn, and reads do not duplicate
    root, ctl = fresh()
    w = ask(ctl, "i spent 12 dollars on coffee")
    a = ask(ctl, "how much did i spend in total")
    b = ask(ctl, "how much did i spend in total")
    gate("a turn writes a row", w.get("status") == "done", w.get("status"))
    gate("the next turn sees the turn write",
         a.get("status") == "done" and a.get("sum") == 12.0
         and a.get("count") == 1,
         (a.get("status"), a.get("sum"), a.get("count")))
    gate("asking again does not duplicate the row",
         b.get("sum") == 12.0 and b.get("count") == 1,
         (b.get("sum"), b.get("count")))

    # 3. two controllers on one data root see each other's writes
    root = tempfile.mkdtemp(prefix="read_after_write_", dir="/var/tmp")
    roots.append(root)
    a_ctl = tool_ctl.ToolCtl(user="shared", data=root)
    b_ctl = tool_ctl.ToolCtl(user="shared", data=root)
    before = ask(a_ctl, "how much did i spend in total")
    ask(b_ctl, "i spent 12 dollars on coffee")
    after = ask(a_ctl, "how much did i spend in total")
    gate("a controller starts with nothing", before.get("sum") in (None, 0),
         before.get("sum"))
    gate("a second controller sees the first controller's write",
         after.get("sum") == 12.0 and after.get("count") == 1,
         (after.get("sum"), after.get("count")))

    # 4. a read-only turn hits the cache: no reload, no version bump
    root, ctl = fresh()
    sqlite_store.save_records(
        ctl.data, "expenses",
        [{"item": "coffee", "amount": 12, "date": "2026-12-01"}])
    ask(ctl, "how much did i spend in total")  # prime the cache
    ver_before = sqlite_store.get_version(ctl.data, "expenses")
    calls = []
    real_load = sqlite_store.load_records

    def counting_load(data_dir, tool):
        calls.append(tool)
        return real_load(data_dir, tool)

    sqlite_store.load_records = counting_load
    try:
        r = ask(ctl, "how much did i spend in total")
    finally:
        sqlite_store.load_records = real_load
    ver_after = sqlite_store.get_version(ctl.data, "expenses")
    gate("a read-only turn answers", r.get("sum") == 12.0, r.get("sum"))
    gate("a read does not bump the version", ver_after == ver_before,
         (ver_before, ver_after))
    gate("a read-only turn is served from the cache (no reload)",
         "expenses" not in calls, calls)
finally:
    for root in roots:
        shutil.rmtree(root, ignore_errors=True)

print("read_after_write_test: %s (%d gate(s) failed)"
      % ("PASS" if not fails else "FAIL", fails))
sys.exit(1 if fails else 0)
