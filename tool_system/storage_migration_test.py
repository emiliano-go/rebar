#!/usr/bin/env python3
"""Storage migration: JSON archives -> SQLite, then JSON is refused.

Builds a synthetic JSON store (records with and without ids, an empty tool, a
registry journal, a duplicate id and a malformed journal line), runs the
migrator twice, and checks equality plus idempotency. Finally it checks that
the default backend is sqlite and that REBAR_STORAGE=json refuses with the
migration command in the message.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_py import sqlite_store  # noqa: E402

MIGRATOR = os.path.join(HERE, "migrate_to_sqlite.py")
REGISTRY = os.path.join(HERE, "rebartools", "tools_registry.json")


def run(args, env=None):
    return subprocess.run([sys.executable] + args, capture_output=True,
                          text=True, env=env, timeout=120)


def clean_env():
    env = dict(os.environ)
    env.pop("REBAR_STORAGE", None)
    return env


def seed(root):
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    with open(os.path.join(user, "shopping.json"), "w") as fh:
        json.dump([{"id": "s1", "item": "milk", "qty": 2, "bought": False},
                   {"item": "bread", "qty": 1, "bought": False}], fh)
    with open(os.path.join(user, "books.json"), "w") as fh:
        json.dump([], fh)
    with open(os.path.join(user, "journal_shopping.jsonl"), "w") as fh:
        fh.write(json.dumps({"tool": "shopping", "action": "create",
                             "before": None,
                             "after": {"id": "s1", "item": "milk",
                                       "qty": 2, "bought": False}}) + "\n")
        fh.write(json.dumps({"tool": "shopping", "action": "create",
                             "before": None,
                             "after": {"id": "s1", "item": "milk",
                                       "qty": 2, "bought": False}}) + "\n")
        fh.write("{not json\n")
        fh.write(json.dumps({"tool": "shopping", "action": "delete",
                             "before": {"id": "gone"}, "after": None}) + "\n")
    with open(os.path.join(user, "journal_registry.jsonl"), "w") as fh:
        fh.write(json.dumps({"action": "register", "spec": {"name": "books"},
                             "user": "default"}) + "\n")
    return user


def expected_shopping():
    rows = [{"id": "s1", "item": "milk", "qty": 2, "bought": False},
            {"item": "bread", "qty": 1, "bought": False}]
    from core_py.registry_api import _normalize_ids
    _normalize_ids(rows)
    return rows


def records(user, tool):
    loaded = sqlite_store.load_records(user, tool)
    return None if loaded is None else loaded[1]


def main():
    root = tempfile.mkdtemp(prefix="rebar_migration_",
                           dir=os.environ.get("TMPDIR") or "/var/tmp")
    try:
        user = seed(root)
        env = clean_env()

        first = run([MIGRATOR, "--data-root", root,
                     "--registry", REGISTRY], env=env)
        assert first.returncode == 0, first.stdout + first.stderr
        out = first.stdout
        assert "journals read: 1 file(s)" in out, out
        assert "malformed" in out, out
        assert "duplicate id" in out, out
        assert "rows converted: 2" in out, out
        assert "rebar.db:" in out and "bytes" in out, out

        assert records(user, "shopping") == expected_shopping(), \
            records(user, "shopping")
        assert records(user, "books") == [], records(user, "books")
        version = sqlite_store.get_version(user, "shopping")
        assert version is not None

        second = run([MIGRATOR, "--data-root", root,
                      "--registry", REGISTRY], env=env)
        assert second.returncode == 0, second.stdout + second.stderr
        assert "rows converted: 0" in second.stdout, second.stdout
        assert records(user, "shopping") == expected_shopping()
        assert sqlite_store.get_version(user, "shopping") == version, (
            "second run bumped the version: %r -> %r"
            % (version, sqlite_store.get_version(user, "shopping")))

        check = run(["-c", "from core_py import sqlite_store; "
                           "print(sqlite_store.storage_mode())"], env=env)
        assert check.returncode == 0, check.stderr
        assert check.stdout.strip() == "sqlite", (
            "default backend is %r, not sqlite" % check.stdout.strip())

        refused_env = dict(env, REBAR_STORAGE="json")
        refused = run(["-c", "from core_py import sqlite_store; "
                            "print(sqlite_store.storage_mode())"],
                      env=refused_env)
        assert refused.returncode != 0, (
            "REBAR_STORAGE=json was accepted: %r" % refused.stdout)
        assert "migrate_to_sqlite" in (refused.stderr + refused.stdout), (
            refused.stderr + refused.stdout)

        print("storage_migration_test: PASS")
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
