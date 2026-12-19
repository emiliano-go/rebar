#!/usr/bin/env python3
"""The organisation tenant store: ownership, bounded handles, resources.

The spike this work answers: a 400-member organisation scan held 1,204 open
file descriptors (~3 per WAL workspace) because every workspace cached its
own SQLite connection forever. These cases pin the fix and its bookkeeping:

  T1 layout       one tenant directory per organisation, legacy beside it
  T2 ownership    owner/org/space/tag rows, indexed queries, no cross-tenant
  T3 mirror       authors backfilled from record metadata, tags and journals;
                  an unknown author becomes the organisation, never a guess
  T4 handles      a process-wide LRU bound, a TTL, and no eviction of a
                  handle that is in use
  T5 resources    400 members x 20 records: FD count, RSS delta and latency
  T6 memory       an org memory mirror lives in the tenant, migrated from the
                  legacy path on first access (dual-read, legacy kept)

Run: python3 tool_system/tenant_store_test.py
Hermetic: temp data root under TMPDIR, no network, no models.
"""
import json
import os
import resource
import sqlite3
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from core_py import tenant_store as ts  # noqa: E402

FAILS = 0


def check(name, ok, why=""):
    global FAILS
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(why)[:200]),
          flush=True)
    if not ok:
        FAILS += 1
    return ok


def rss_mb():
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def org_dir(root, org):
    path = os.path.join(root, "orgs", org)
    os.makedirs(path, exist_ok=True)
    return path


BASE = tempfile.mkdtemp(prefix="rebar_tenant_store_")
CACHE = ts.HandleCache(max_open=8, ttl=300.0)


# ---------------------------------------------------------------------- T1
def layout():
    root = os.path.join(BASE, "t1")
    org_dir(root, "acme")
    store = ts.TenantStore(root, "acme", cache=CACHE)
    check("T1 tenant data dir is per org, not per member",
          store.path == os.path.join(root, "orgs", "acme", "data", "tenant.db"),
          store.path)
    check("T1 legacy workspace is a separate read path",
          ts.legacy_workspace_dir(root, "acme") ==
          os.path.join(root, "users", "org-acme"))
    check("T1 the principal is unchanged",
          ts.org_of_workspace("org-acme") == "acme"
          and ts.org_workspace("acme") == "org-acme")
    check("T1 a person's policy path is their own workspace",
          ts.workspace_paths(root, "alice") ==
          [os.path.join(root, "users", "alice")])
    check("T1 an org's policy paths are the tenant and the legacy tree",
          ts.workspace_paths(root, "org-acme") ==
          [ts.tenant_data_dir(root, "acme"),
           ts.legacy_workspace_dir(root, "acme")])


# ---------------------------------------------------------------------- T2
def ownership():
    root = os.path.join(BASE, "t2")
    org_dir(root, "acme")
    org_dir(root, "globex")
    acme = ts.TenantStore(root, "acme", cache=CACHE)
    globex = ts.TenantStore(root, "globex", cache=CACHE)
    acme.put("record", "facts:1", value={"title": "wifi"},
             owner="alice", tags=["rebar"])
    acme.put("record", "facts:2", value={"title": "door"}, owner="bob",
             space="team")
    acme.put("record", "facts:3", value={"title": "policy"}, owner="acme")
    globex.put("record", "facts:1", value={"title": "other"}, owner="carol")

    row = acme.get("record", "facts:1")
    check("T2 an owner row keeps org, owner, space and tags",
          row["org"] == "acme" and row["owner"] == "alice"
          and row["space"] == "personal"
          and "org:acme" in row["tags"] and "user:alice" in row["tags"],
          row)
    check("T2 an org-owned row defaults to the org space",
          acme.get("record", "facts:3")["space"] == "org")
    check("T2 owner query is indexed and exact",
          [r["key"] for r in acme.query("record", owner="alice")] ==
          ["facts:1"])
    check("T2 space query",
          [r["key"] for r in acme.query("record", space="team")] == ["facts:2"])
    check("T2 tag query",
          [r["key"] for r in acme.query("record", tag="user:bob")] ==
          ["facts:2"])
    check("T2 owners report counts by owner and space",
          acme.owners("record") == [
              {"owner": "acme", "space": "org", "count": 1},
              {"owner": "alice", "space": "personal", "count": 1},
              {"owner": "bob", "space": "team", "count": 1}],
          acme.owners("record"))
    check("T2 counts are tenant-wide", acme.count("record") == 3)
    check("T2 same key in another tenant is another row",
          globex.get("record", "facts:1")["value"] == '{"title": "other"}')
    try:
        acme.query("record", org="globex")
        refused = False
    except PermissionError:
        refused = True
    check("T2 a tenant refuses a query for another org", refused)


# ---------------------------------------------------------------------- T3
def mirror():
    root = os.path.join(BASE, "t3")
    org_dir(root, "acme")
    legacy = ts.legacy_workspace_dir(root, "acme")
    os.makedirs(legacy)
    archives = [
        {"id": "r1", "title": "named", "metadata": {"rebar_user": "alice"}},
        {"id": "r2", "title": "tagged", "tags": ["user:bob"]},
        {"id": "r3", "title": "unknown"},
        {"id": "r4", "title": "journalled"},
    ]
    with open(os.path.join(legacy, "journal_facts"), "w") as fh:
        fh.write(json.dumps({"id": "r4", "user": "carol"}) + "\n")
    conn = sqlite3.connect(os.path.join(legacy, "rebar.db"))
    conn.execute("CREATE TABLE archives (tool TEXT PRIMARY KEY,"
                 " payload TEXT NOT NULL)")
    conn.execute("INSERT INTO archives VALUES ('facts', ?)",
                 (json.dumps(archives),))
    conn.commit()
    conn.close()
    with open(os.path.join(legacy, "imprint.json"), "w") as fh:
        json.dump({"entries": [
            {"owner": "alice", "key": "wifi", "value": "acme5"},
            {"owner": "", "key": "door", "value": "1234"}]}, fh)

    store = ts.TenantStore(root, "acme", cache=CACHE)
    report = store.mirror_workspace()
    check("T3 every record is mirrored", report["records"] == 4, report)
    check("T3 authors come from metadata, tags and journal",
          report["owners"].get("alice") == 1
          and report["owners"].get("bob") == 1
          and report["owners"].get("carol") == 1, report["owners"])
    check("T3 an unknown author is the org, counted",
          report["owners"].get("acme") == 1 and report["unknown"] == 1,
          report)
    check("T3 memory rows are mirrored with their owner",
          report["memory"] == 2
          and store.count("memory", owner="alice") == 1
          and store.count("memory", owner="acme") == 1, report)
    again = store.mirror_workspace()
    check("T3 the mirror is idempotent", store.count("record") == 4,
          again)


# ---------------------------------------------------------------------- T4
def handles():
    root = os.path.join(BASE, "t4")
    cache = ts.HandleCache(max_open=4, ttl=0.05)
    for i in range(12):
        org = "o%d" % i
        org_dir(root, org)
        store = ts.TenantStore(root, org, cache=cache)
        store.put("record", "k", value=i, owner=org)
    stats = cache.stats()
    check("T4 the LRU bound holds after 12 tenants", stats["open"] <= 4, stats)
    check("T4 evictions actually happened", stats["evictions"] >= 8, stats)
    time.sleep(0.12)
    cache.close_expired()
    check("T4 the TTL closes idle handles", cache.stats()["open"] == 0,
          cache.stats())
    # a borrowed handle is pinned: trimming cannot close it underneath
    held = []
    for i in range(6):
        cm = cache.borrow(os.path.join(root, "orgs", "o%d" % i, "data",
                                       "tenant.db"))
        cm.__enter__()
        held.append(cm)
    pinned = cache.stats()
    check("T4 no handle is closed while it is in use",
          pinned["in_use"] == 6 and pinned["open"] == 6, pinned)
    for cm in reversed(held):
        cm.__exit__(None, None, None)
    check("T4 releasing the pins restores the bound",
          cache.stats()["open"] <= 4, cache.stats())
    cache.close_all()


# ---------------------------------------------------------------------- T5
def resources():
    root = os.path.join(BASE, "t5")
    org_dir(root, "acme")
    cache = ts.HandleCache(max_open=8, ttl=300.0)
    store = ts.TenantStore(root, "acme", cache=cache)
    members, per = 400, 20
    fd0, rss0 = ts.open_fd_count(), rss_mb()
    t0 = time.monotonic()
    for m in range(members):
        owner = "member-%03d" % m
        for r in range(per):
            store.put("record", "%s:%d" % (owner, r),
                      value={"title": "row %d" % r, "owner": owner},
                      owner=owner, tags=["rebar", "team:acme"])
    write_s = time.monotonic() - t0

    t0 = time.monotonic()
    rows, seen = 0, set()
    for m in range(members):
        owner = "member-%03d" % m
        got = store.query("record", owner=owner, limit=per)
        rows += len(got)
        seen.add(owner)
    scan_s = time.monotonic() - t0
    fd1, rss1 = ts.open_fd_count(), rss_mb()
    total = store.count("record")
    capped = store.query("record", limit=10 ** 9)
    stats = cache.stats()

    check("T5 400 members x 20 records are all stored",
          total == members * per, total)
    check("T5 every member's 20 rows are read back by owner",
          rows == members * per and len(seen) == members, (rows, len(seen)))
    check("T5 one query is bounded, paging is the way to more",
          len(capped) == ts.MAX_QUERY_ROWS, len(capped))
    check("T5 the scan holds one store, not 400 workspaces",
          stats["open"] <= 8, stats)
    fd_delta = None if fd0 is None or fd1 is None else fd1 - fd0
    check("T5 file descriptors stay bounded",
          fd_delta is None or fd_delta <= 8 * 3 + 6, (fd0, fd1, fd_delta))
    check("T5 RSS stays bounded", rss1 - rss0 < 128,
          "%.1f -> %.1f MB" % (rss0, rss1))
    print("MEASURE 400 members x 20 records: write=%.1f ms scan=%.1f ms "
          "fd_delta=%s rss_delta=%.1f MB"
          % (write_s * 1000, scan_s * 1000, fd_delta, rss1 - rss0))
    cache.close_all()


# ---------------------------------------------------------------------- T6
def memory_mirror():
    from core_py import memory_imprint as mi
    root = os.path.join(BASE, "t6")
    org_dir(root, "acme")
    legacy_dir = os.path.join(root, "users", "org-acme")
    os.makedirs(legacy_dir)
    with open(os.path.join(legacy_dir, "imprint.json"), "w") as fh:
        json.dump({"version": 1, "owner": "org-acme", "entries": [
            {"owner": "org-acme", "key": "wifi", "value": "acme5"}]}, fh)
    saved = os.environ.get("REBAR_DATA_ROOT")
    os.environ["REBAR_DATA_ROOT"] = root
    try:
        path = mi.store_path("org-acme")
        check("T6 an org mirror resolves into the tenant",
              path == os.path.join(root, "orgs", "acme", "data", "memory",
                                   "org-acme.json"), path)
        with open(path) as fh:
            doc = json.load(fh)
        check("T6 the legacy entries were carried over",
              doc["entries"][0]["key"] == "wifi")
        check("T6 the legacy file is still there for rollback",
              os.path.exists(os.path.join(legacy_dir, "imprint.json")))
        check("T6 a person's store is unchanged",
              mi.store_path("alice") == os.path.join(
                  root, "users", "alice", "imprint.json"))
    finally:
        if saved is None:
            os.environ.pop("REBAR_DATA_ROOT", None)
        else:
            os.environ["REBAR_DATA_ROOT"] = saved


layout()
ownership()
mirror()
handles()
resources()
memory_mirror()
print("TENANT-STORE-DONE fails=%d" % FAILS)
sys.exit(1 if FAILS else 0)
