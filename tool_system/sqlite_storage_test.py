#!/usr/bin/env python3
"""Tests for the SQLite WAL storage backend (REBAR_STORAGE=sqlite).

Covers:
1. CRUD round-trip under REBAR_STORAGE=sqlite + WAL mode verification.
2. A pre-existing <tool>.json is not read implicitly; only the migrator imports it.
3. Cross-process concurrent writes to shopping: both records survive.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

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
    """JSON archives are migrated explicitly, never read behind SQLite's back."""
    root = tempfile.mkdtemp(prefix="rebar_sqlite_import_")
    try:
        user_dir = os.path.join(root, "users", "default")
        os.makedirs(user_dir, exist_ok=True)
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
        assert len(rows2) == 2, f"expected 2 rows from SQLite after json removal, got {rows2}"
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


def main():
    test_crud_and_wal()
    test_json_is_not_auto_imported()
    test_cross_process_concurrent_writes()
    print("sqlite_storage_test: PASS (3/3)")


if __name__ == "__main__":
    main()
