#!/usr/bin/env python3
"""Check an answer against the store it says it came from.

Independent on purpose. It reads the registry and the archive (the SQLite store
the product writes, or a JSON archive where one is still the deferred path)
directly and shares no code with the path that produced the answer, so a bug in
REBAR cannot hide by agreeing with itself.

    python3 verify_answer.py answer.json --data ~/.rebar/tool_data/users/default

`--data` is the user directory that holds the store, the same one the record
files live in. Every citation is printed with OK or MISMATCH, and the exit code
is 1 when any citation failed to reproduce. Nothing is written, so this is safe
to run against the live store.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def default_registry():
    """The registry the answer was produced under.

    The tool layer (and its shipped registry) lives in rebar-mcp, so the old
    path beside this checker is only the last resort: an explicit redirect
    wins, then the rebar-mcp checkout the engine reads, then the legacy copy.
    """
    env = os.environ.get("REBAR_REGISTRY_FILE")
    if env:
        return env
    home = os.environ.get("REBAR_MCP_HOME")
    if not home:
        try:
            from rebartools import mcp_client
            home = mcp_client.mcp_home()
        except Exception:
            home = None
    if home:
        shipped = os.path.join(home, "tools_registry.json")
        if os.path.isfile(shipped):
            return shipped
    return os.path.join(HERE, "rebartools", "tools_registry.json")


REGISTRY = default_registry()


def project(spec, rec):
    """The fields an answer states about a record. Must match the answer side."""
    keys = set(spec.get("fields") or {})
    keys.update(("title", "item", "value"))
    return {k: json.dumps(rec[k], sort_keys=True, default=str)
            for k in sorted(keys) if k in rec}


def digest_of(tool, rec, spec):
    body = json.dumps({"tool": tool, "id": str(rec.get("id")),
                       "fields": project(spec, rec)},
                      sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("answer", help="JSON answer with an evidence list")
    ap.add_argument("--data", default=os.path.expanduser("~/.rebar/tool_data"),
                    help="directory holding the archive files")
    ap.add_argument("--registry", default=REGISTRY,
                    help="the tool registry the answer was produced under")
    args = ap.parse_args()

    reg = json.load(open(args.registry))
    specs = {t["name"]: t for t in reg["tools"]}
    answer = json.load(open(args.answer))
    cites = answer.get("evidence") or []
    if not cites:
        print("no citations in this answer: nothing to check")
        return 0

    failed = 0
    skipped = 0
    for cite in cites:
        # A Totem memory is not a tool-archive record: it has no tool, no
        # archive and no digest to reproduce, so it cannot be checked here.
        # Skipping it is honest; counting it as a mismatch is not.
        if str(cite.get("source") or "").lower() == "totem":
            print("SKIP %s: Totem citation, not verifiable from the tool "
                  "archive" % cite.get("id"))
            skipped += 1
            continue
        tool = cite.get("tool")
        spec = specs.get(tool) or {}
        archive = spec.get("archive")
        label = "%s %s" % (tool, cite.get("id"))
        if not archive:
            print("MISMATCH %s: the registry declares no archive" % label)
            failed += 1
            continue
        db = os.path.join(args.data, "rebar.db")
        if os.path.exists(db):
            conn = sqlite3.connect(db)
            try:
                row = conn.execute(
                    "SELECT payload FROM archives WHERE tool = ?",
                    (tool,)).fetchone()
            finally:
                conn.close()
            if row is None:
                print("MISMATCH %s: %s is not there" % (label, archive))
                failed += 1
                continue
            rows = json.loads(row[0])
        else:
            path = os.path.join(args.data, archive)
            if not os.path.exists(path):
                print("MISMATCH %s: %s is not there" % (label, archive))
                failed += 1
                continue
            rows = json.load(open(path))
        rec = next((r for r in rows
                    if str(r.get("id")) == str(cite.get("id"))), None)
        if rec is None:
            print("MISMATCH %s: not in %s any more" % (label, archive))
            failed += 1
            continue
        if cite.get("digest") != digest_of(tool, rec, spec):
            print("MISMATCH %s: %s now says something else" % (label, archive))
            failed += 1
            continue
        print("OK %s %s" % (label, archive))

    print("\n%d citations, %d failed%s"
          % (len(cites), failed,
             (", %d skipped" % skipped) if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
