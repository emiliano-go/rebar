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
import re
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


def _id_key(value):
    """An id comparable across "07", 7 and "7" without losing string ids."""
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return ("int", int(text))
    return ("str", text)


_CLAIM = re.compile(
    r"\b(?:the\s+)?([A-Za-z_][A-Za-z0-9_ ]*?)\s+"
    r"(?:is|are|was|were|equals|=|:)\s+(.+?)(?=(?:[.;]\s)|$)", re.I)


def _stated_claims(text):
    """(field, stated value) pairs from a short answer sentence."""
    if not isinstance(text, str):
        return []
    out = []
    for match in _CLAIM.finditer(text):
        field = match.group(1).strip().lower().replace(" ", "_")
        value = match.group(2).strip().rstrip(".").strip("'\"")
        out.append((field, value))
    return out


def _same_value(stated, actual):
    if isinstance(actual, bool):
        return str(stated).strip().lower() == str(actual).lower()
    if isinstance(actual, (int, float)):
        try:
            return abs(float(stated) - float(actual)) <= 1e-9
        except (TypeError, ValueError):
            return False
    return str(stated).strip().lower() == str(actual).strip().lower()


def _stated_failures(answer, rec, spec, label):
    """Claims in the answer that the cited record does not support."""
    text = answer.get("answer") or answer.get("text") or ""
    declared = set(spec.get("fields") or {}) | {"title", "item", "value", "id"}
    failures = []
    for field, stated in _stated_claims(text):
        if field not in rec:
            continue
        if field not in declared:
            failures.append("%s: the answer states undeclared field %r"
                            % (label, field))
        elif not _same_value(stated, rec.get(field)):
            failures.append("%s: the answer says %s=%r, the record says %r"
                            % (label, field, stated, rec.get(field)))
    return failures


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
    if not isinstance(answer, dict):
        sys.stderr.write("verify_answer: the answer must be a JSON object, "
                         "not %s\n" % type(answer).__name__)
        return 2
    cites = answer.get("evidence")
    if cites is None:
        cites = []
    if not isinstance(cites, list):
        sys.stderr.write("verify_answer: evidence must be a list\n")
        return 2
    if not cites:
        print("MISMATCH: no citations in this answer, so nothing is grounded")
        return 2

    failed = 0
    skipped = 0
    grounded = 0
    for cite in cites:
        if not isinstance(cite, dict):
            sys.stderr.write("verify_answer: every evidence item must be an "
                             "object\n")
            return 2
        # A Totem memory is not a tool-archive record: it has no tool, no
        # archive and no digest to reproduce, so it cannot be checked here.
        # It is ungrounded for this gate, not a silent pass.
        if str(cite.get("source") or "").lower() == "totem":
            print("UNGROUNDED %s: Totem citation, not verifiable from the tool "
                  "archive" % cite.get("id"))
            failed += 1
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
        wanted = _id_key(cite.get("id"))
        rec = next((r for r in rows
                    if _id_key(r.get("id")) == wanted), None)
        if rec is None:
            print("MISMATCH %s: not in %s any more" % (label, archive))
            failed += 1
            continue
        if cite.get("digest") != digest_of(tool, rec, spec):
            print("MISMATCH %s: %s now says something else" % (label, archive))
            failed += 1
            continue
        print("OK %s %s" % (label, archive))
        grounded += 1
        for problem in _stated_failures(answer, rec, spec, label):
            print("MISMATCH %s" % problem)
            failed += 1

    print("\n%d citations, %d failed%s"
          % (len(cites), failed,
             (", %d skipped" % skipped) if skipped else ""))
    if not grounded:
        print("MISMATCH: no citation was grounded in a tool archive")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
