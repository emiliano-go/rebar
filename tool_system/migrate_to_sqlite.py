#!/usr/bin/env python3
"""One-way migration from rebar's JSON archives to the SQLite backend.

The JSON archives (``<tool>.json``) are what the old storage path served, so
they are the record set that must survive. The append-only journals
(``journal_<tool>.jsonl``, ``journal_registry.jsonl``) are read as evidence:
they are replayed for the report, and rows that disagree with the archive are
listed rather than resurrected over it.

Usage:
    python tool_system/migrate_to_sqlite.py --data-root ~/.rebar/tool_data
    python tool_system/migrate_to_sqlite.py --data-root <dir> --dry-run
    python tool_system/migrate_to_sqlite.py --data-root <dir> --verify

The migration is idempotent: a tool whose SQLite payload already equals its
JSON record set is skipped, so a second run changes nothing.
"""
import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_py import sqlite_store  # noqa: E402
from core_py.registry_api import _normalize_ids  # noqa: E402

DEFAULT_REGISTRY = os.path.join(HERE, "rebartools", "tools_registry.json")


# --------------------------------------------------------------------------
# reading

def user_dirs(data_root):
    """Every user data dir under a tool_data root (or the root itself)."""
    users = os.path.join(data_root, "users")
    if os.path.isdir(users):
        return [os.path.join(users, n) for n in sorted(os.listdir(users))
                if os.path.isdir(os.path.join(users, n))]
    return [data_root]


def load_registry(path):
    """tool name -> archive filename."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    tools = data.get("tools") if isinstance(data, dict) else data
    out = {}
    for spec in tools or []:
        if not isinstance(spec, dict) or not spec.get("name"):
            continue
        out[spec["name"]] = spec.get("archive") or spec["name"] + ".json"
    return out


def read_archive(path):
    """(records, error). A missing archive is an empty tool, not an error."""
    if not os.path.exists(path):
        return [], None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, TypeError) as exc:
        return None, "unreadable JSON (%s)" % exc
    if not isinstance(data, list):
        return None, "not a list"
    if not all(isinstance(r, dict) for r in data):
        return None, "a record is not an object"
    _normalize_ids(data)
    return data, None


def replay_journal(path):
    """Replay one append-only record journal. Returns (records, audit)."""
    audit = collections.Counter()
    rows = {}
    if not os.path.exists(path):
        return rows, audit
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            audit["lines"] += 1
            try:
                row = json.loads(line)
            except ValueError:
                audit["malformed"] += 1
                continue
            if not isinstance(row, dict):
                audit["malformed"] += 1
                continue
            action = row.get("action")
            before, after = row.get("before"), row.get("after")
            if action == "create":
                rid = (after or {}).get("id")
                if not rid:
                    audit["no id"] += 1
                    continue
                if rid in rows:
                    audit["duplicate id"] += 1
                rows[rid] = after
            elif action == "edit":
                rid = (after or before or {}).get("id")
                if not rid:
                    audit["no id"] += 1
                    continue
                rows[rid] = after
            elif action == "delete":
                rid = (before or after or {}).get("id")
                if rid in rows:
                    rows.pop(rid)
                else:
                    audit["delete of absent id"] += 1
            else:
                audit["unknown action"] += 1
    return rows, audit


def read_registry_journal(path):
    audit = collections.Counter()
    if not os.path.exists(path):
        return audit
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            audit["lines"] += 1
            try:
                row = json.loads(line)
            except ValueError:
                audit["malformed"] += 1
                continue
            audit[str(row.get("action"))] += 1
    return audit


# --------------------------------------------------------------------------
# comparison

def _norm(value):
    """Order-insensitive, numeric-precision-aware canonical form."""
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, (int, float)):
        return ("n", float(value))
    if isinstance(value, str):
        return ("s", value)
    if value is None:
        return ("z",)
    if isinstance(value, list):
        return ("l", tuple(_norm(v) for v in value))
    if isinstance(value, dict):
        return ("d", tuple(sorted((k, _norm(v)) for k, v in value.items())))
    return ("o", repr(value))


def canonical(records):
    return sorted(_norm(r) for r in records)


def sqlite_records(data_dir, tool):
    loaded = sqlite_store.load_records(data_dir, tool)
    if loaded is None:
        return []
    records = loaded[1]
    _normalize_ids(records)
    return records


def verify(data_dir, tools):
    print("%-14s %8s %8s  %s" % ("tool", "json", "sqlite", "equal"))
    ok = True
    for tool in sorted(tools):
        records, err = read_archive(os.path.join(data_dir, tools[tool]))
        if err:
            print("%-14s %8s %8s  %s" % (tool, "ERR", "-", err))
            ok = False
            continue
        stored = sqlite_records(data_dir, tool)
        equal = canonical(records) == canonical(stored)
        ok = ok and equal
        print("%-14s %8d %8d  %s"
              % (tool, len(records), len(stored), str(equal).lower()))
    return ok


# --------------------------------------------------------------------------
# migration

def migrate_user(data_dir, tools, dry_run):
    print("-- user dir: %s" % data_dir)
    journals = sorted(
        p for p in glob.glob(os.path.join(data_dir, "journal_*.jsonl"))
        if os.path.basename(p) != "journal_registry.jsonl")
    converted = skipped = journal_rows = 0
    reasons = collections.Counter()
    for path in journals:
        tool = os.path.basename(path)[len("journal_"):-len(".jsonl")]
        replay, audit = replay_journal(path)
        journal_rows += audit["lines"]
        for key in ("malformed", "no id", "duplicate id",
                    "delete of absent id", "unknown action"):
            if audit[key]:
                reasons["journal %s: %s" % (tool, key)] += audit[key]
                skipped += audit[key]
        archive, err = read_archive(os.path.join(data_dir,
                                                tools.get(tool, tool + ".json")))
        if err:
            reasons["archive %s: %s" % (tool, err)] += 1
            continue
        archive_ids = {r.get("id") for r in archive}
        journal_only = sorted(set(replay) - archive_ids)
        archive_only = sorted(archive_ids - set(replay))
        if journal_only:
            reasons["journal-only records not migrated (%s)" % tool] += \
                len(journal_only)
        if archive_only:
            reasons["archive records with no journal evidence (%s)" % tool] += \
                len(archive_only)

    reg = read_registry_journal(os.path.join(data_dir,
                                             "journal_registry.jsonl"))
    print("journals read: %d file(s), %d row(s)"
          % (len(journals), journal_rows))
    print("journal_registry.jsonl: %d row(s)%s"
          % (reg["lines"], "" if not reg["lines"] else
             " (" + ", ".join("%s=%d" % (k, reg[k]) for k in sorted(reg)
                              if k != "lines") + ")"))

    for tool in sorted(tools):
        archive_path = os.path.join(data_dir, tools[tool])
        records, err = read_archive(archive_path)
        if err:
            skipped += 1
            reasons["archive %s: %s" % (tool, err)] += 1
            continue
        # _connect creates the db, so a dry run on a store that has none
        # must not probe it: dry run means no writes at all.
        existing = None
        if not dry_run or os.path.exists(sqlite_store.db_path(data_dir)):
            existing = sqlite_store.load_records(data_dir, tool)
        if existing is not None and canonical(existing[1]) == canonical(records):
            skipped += 1
            reasons["already in SQLite (%s)" % tool] += len(records)
            continue
        if dry_run:
            skipped += 1
            reasons["dry run, would write (%s)" % tool] += len(records)
            continue
        sqlite_store.save_records(data_dir, tool, records)
        converted += len(records)

    print("%-14s %8s %8s" % ("tool", "records", "state"))
    for tool in sorted(tools):
        archive, err = read_archive(os.path.join(data_dir, tools[tool]))
        stored = sqlite_records(data_dir, tool)
        if err:
            state = "SKIP: " + err
        elif canonical(archive) == canonical(stored):
            state = "present" if stored else "empty"
        else:
            state = "MISMATCH"
        print("%-14s %8s %8s"
              % (tool, "ERR" if err else len(stored), state))

    print("rows converted: %d" % converted)
    print("rows skipped: %d" % skipped)
    for reason in sorted(reasons):
        print("  skipped %-55s %d" % (reason, reasons[reason]))
    db = sqlite_store.db_path(data_dir)
    if os.path.exists(db):
        size = os.path.getsize(db)
        wal = db + "-wal"
        if os.path.exists(wal):
            size += os.path.getsize(wal)
        print("rebar.db: %s (%d bytes)" % (db, size))
    else:
        print("rebar.db: %s (not created%s)" % (db, ", dry run" if dry_run else ""))
    return converted, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True,
                    help="tool_data root (contains users/) or one user dir")
    ap.add_argument("--registry", default=DEFAULT_REGISTRY,
                    help="tools registry JSON (default: bundled)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would change without writing")
    ap.add_argument("--verify", action="store_true",
                    help="compare JSON and SQLite record sets and exit 1 "
                         "on any mismatch")
    args = ap.parse_args(argv)
    tools = load_registry(args.registry)
    root = os.path.abspath(args.data_root)
    dirs = user_dirs(root)
    if args.verify:
        ok = True
        for data_dir in dirs:
            print("-- user dir: %s" % data_dir)
            ok = verify(data_dir, tools) and ok
        return 0 if ok else 1
    for data_dir in dirs:
        migrate_user(data_dir, tools, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
