#!/usr/bin/env python3
"""Tests for the SQLite WAL storage backend (REBAR_STORAGE=sqlite).

Covers:
1. CRUD round-trip under REBAR_STORAGE=sqlite + WAL mode verification.
2. A pre-existing <tool>.json is not read implicitly; only the migrator imports it.
3. Cross-process concurrent writes to shopping: both records survive.
4. First open of a brand-new data dir from several processes at once: the
   WAL switch is retried instead of racing to "database is locked".
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "0"
os.environ["REBAR_STORAGE"] = "sqlite"

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402


def test_crud_and_wal():
    root = tempfile.mkdtemp(prefix="rebar_sqlite_crud_")
    try:
        ctl = tool_ctl.ToolCtl(data=root, user="default")
        # Create
        r = ctl.handle("add milk to my shopping list")
        assert r.get("status") == "done", f"create failed: {r}"
        # Read
        rows = ctl._load("shopping")
        assert len(rows) == 1 and rows[0]["item"] == "milk", f"read failed: {rows}"
        # Verify WAL mode on rebar.db
        db = sqlite_store.db_path(ctl.data)
        assert os.path.exists(db), f"missing rebar.db at {db}"
        conn = sqlite3.connect(db)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "wal", f"expected WAL mode, got {mode!r}"
        # Update (mark bought / edit)
        r2 = ctl.handle("change milk qty to 3")
        if r2.get("status") == "pending_confirm":
            r2 = ctl.handle("confirm")
        assert r2.get("status") == "done", f"edit failed: {r2}"
        rows = ctl._load("shopping")
        assert rows[0]["qty"] == 3, f"expected qty 3, got {rows}"
        # Delete
        r3 = ctl.handle("remove milk from shopping")
        if r3.get("status") == "pending_confirm":
            r3 = ctl.handle("confirm")
        assert r3.get("status") == "done", f"delete failed: {r3}"
        rows = ctl._load("shopping")
        assert rows == [], f"expected empty shopping after delete, got {rows}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_json_is_not_auto_imported():
    """JSON archives are migrated explicitly, never read behind SQLite's back.

    Judgement: this file stays on the JSON path on purpose. Its subject IS
    the boundary - a pre-existing <tool>.json must not be imported implicitly,
    and the migrator is the one supported way in - so seeding a JSON file is
    the test, not a leftover.
    """
    root = tempfile.mkdtemp(prefix="rebar_sqlite_import_")
    try:
        user_dir = os.path.join(root, "users", "default")
        os.makedirs(user_dir, exist_ok=True)
        # Seed pre-existing shopping.json: the deferred JSON path, on purpose.
        with open(os.path.join(user_dir, "shopping.json"), "w") as fh:
            json.dump(
                [
                    {"id": "s1", "item": "bread", "qty": 1, "bought": False},
                    {"item": "butter", "qty": 2, "bought": False},
                ],
                fh,
            )
        ctl = tool_ctl.ToolCtl(data=root, user="default")
        assert sqlite_store.get_version(ctl.data, "shopping") is None
        rows = ctl._load("shopping")
        assert rows == [], f"JSON was read without a migration: {rows}"
        assert sqlite_store.get_version(ctl.data, "shopping") is None, (
            "an implicit import wrote to SQLite")
        # The migrator is the one supported way in.
        subprocess.run(
            [sys.executable, os.path.join(HERE, "migrate_to_sqlite.py"),
             "--data-root", root,
             "--registry", os.path.join(HERE, "rebartools",
                                        "tools_registry.json")],
            check=True, capture_output=True, text=True)
        ctl._load_cache.clear()
        rows = ctl._load("shopping")
        assert len(rows) == 2, f"expected 2 migrated rows, got {rows}"
        assert rows[0]["item"] == "bread" and rows[0]["id"] == "s1"
        assert rows[1]["item"] == "butter" and rows[1].get("id"), (
            f"expected derived id on migrated row, got {rows[1]}"
        )
        ver = sqlite_store.get_version(ctl.data, "shopping")
        assert ver == 1, f"expected version 1 after migration, got {ver}"
        os.unlink(os.path.join(user_dir, "shopping.json"))
        ctl._load_cache.clear()
        rows2 = ctl._load("shopping")
        assert len(rows2) == 2, (
            f"expected 2 rows from SQLite after json removal, got {rows2}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cross_process_concurrent_writes():
    root = tempfile.mkdtemp(prefix="rebar_sqlite_mp_")
    try:
        worker_code = (
            "import os, sys; "
            "os.environ['REBAR_TOTEM']='0'; "
            "os.environ['REBAR_DECODER']='0'; "
            "os.environ['REBAR_STORAGE']='sqlite'; "
            "sys.path.insert(0, sys.argv[1]); "
            "sys.path.insert(0, sys.argv[2]); "
            "import rebartools.tool_ctl as tc; "
            "c = tc.ToolCtl(data=sys.argv[3], user='default'); "
            "r = c.handle('add ' + sys.argv[4] + ' to my shopping list'); "
            "assert r.get('status') == 'done', r"
        )
        p1 = subprocess.Popen(
            [sys.executable, "-c", worker_code, HERE, REPO, root, "apples"]
        )
        p2 = subprocess.Popen(
            [sys.executable, "-c", worker_code, HERE, REPO, root, "bananas"]
        )
        rc1 = p1.wait(timeout=30)
        rc2 = p2.wait(timeout=30)
        assert rc1 == 0 and rc2 == 0, f"worker failed: rc1={rc1}, rc2={rc2}"

        ctl = tool_ctl.ToolCtl(data=root, user="default")
        rows = ctl._load("shopping")
        items = {r["item"] for r in rows}
        assert items == {"apples", "bananas"}, f"expected both items to survive, got {items}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_first_open_race():
    """Several processes opening one brand-new rebar.db must all succeed.

    `PRAGMA journal_mode=WAL` takes a brief exclusive lock and SQLite can
    return SQLITE_BUSY for it without consulting busy_timeout, so the losing
    opener used to die with "database is locked" (reproduced 88 times in 100
    trials with 8 processes before the retry fix).
    """
    worker_code = "\n".join([
        "import os, sys, time",
        "os.environ['REBAR_TOTEM'] = '0'",
        "os.environ['REBAR_STORAGE'] = 'sqlite'",
        "sys.path.insert(0, sys.argv[1])",
        "import core_py.sqlite_store as sqlite_store",
        "start = sys.argv[3]",
        "while not os.path.exists(start):",
        "    time.sleep(0.001)",
        "sqlite_store._connect(sys.argv[2])",
        "sqlite_store.save_records(sys.argv[2], 'shopping', [{'id': 's1'}])",
        "print('opened')",
    ])
    trials, procs = 8, 8
    for trial in range(trials):
        root = tempfile.mkdtemp(prefix="rebar_sqlite_race_")
        try:
            start = os.path.join(root, "start")
            children = [
                subprocess.Popen(
                    [sys.executable, "-c", worker_code, REPO, root, start],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for _ in range(procs)]
            # let every child reach the spin, then release them together
            time.sleep(0.3)
            open(start, "w").close()
            for child in children:
                out, err = child.communicate(timeout=60)
                assert child.returncode == 0, (
                    f"trial {trial}: concurrent first open failed: {err}")
                assert "opened" in out, (trial, out, err)
            conn = sqlite3.connect(os.path.join(root, "rebar.db"))
            try:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                tables = {r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
            finally:
                conn.close()
            assert str(mode).lower() == "wal", (trial, mode)
            assert "archives" in tables, (trial, tables)
        finally:
            shutil.rmtree(root, ignore_errors=True)


def test_connection_cache_is_bounded():
    """A scan over many workspaces keeps a bounded number of handles open.

    An organisation-wide consolidation touches every member workspace in one
    thread; before the bound, each touch left a connection (and its WAL/SHM
    files) open, so 400 members meant 1,204 descriptors.
    """
    saved = os.environ.get("REBAR_DB_HANDLES")
    os.environ["REBAR_DB_HANDLES"] = "4"
    root = tempfile.mkdtemp(prefix="rebar_sqlite_handles_")
    sqlite_store.close_cached()
    try:
        for i in range(20):
            d = os.path.join(root, "users", "u%02d" % i)
            os.makedirs(d)
            sqlite_store.save_records(d, "facts", [{"id": str(i)}])
            assert sqlite_store.cached_handles() <= 4, (
                i, sqlite_store.cached_handles())
        assert sqlite_store.cached_handles() == 4, sqlite_store.cached_handles()
        # one workspace reached through a symlink is the same handle, not a
        # second one: the cache key is the real directory
        link = os.path.join(root, "linked")
        os.symlink(os.path.join(root, "users", "u00"), link)
        before = sqlite_store.cached_handles()
        sqlite_store.load_records(link, "facts")
        assert sqlite_store.cached_handles() == before, (
            before, sqlite_store.cached_handles())
        # ... and the data is still correct after evictions
        got = sqlite_store.load_records(
            os.path.join(root, "users", "u00"), "facts")
        assert got and got[1][0]["id"] == "0", got
    finally:
        sqlite_store.close_cached()
        shutil.rmtree(root, ignore_errors=True)
        if saved is None:
            os.environ.pop("REBAR_DB_HANDLES", None)
        else:
            os.environ["REBAR_DB_HANDLES"] = saved


def main():
    test_crud_and_wal()
    test_json_is_not_auto_imported()
    test_cross_process_concurrent_writes()
    test_first_open_race()
    test_connection_cache_is_bounded()
    print("sqlite_storage_test: PASS (5/5)")


if __name__ == "__main__":
    main()
