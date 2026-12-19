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
import math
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


DIGEST_SCHEMA = "rebar-evidence-v2"


def digest_of(tool, rec, spec=None):
    """SHA-256 over the whole record, in a canonical JSON encoding.

    `spec` is accepted for call-site compatibility and deliberately not used:
    hashing only the declared fields (plus title/item/value) let a field the
    registry did not declare change after the citation was made without
    invalidating it.  Every actual field is part of the record an answer is
    citing, so every actual field is part of its digest.  JSON's own typing
    keeps 1, 1.0, true and "1" distinct, and sort_keys makes mapping order
    irrelevant while list order stays significant.
    """
    body = json.dumps(
        {"schema": DIGEST_SCHEMA, "tool": str(tool),
         "id": str(rec.get("id")), "record": rec},
        sort_keys=True, separators=(",", ":"), default=str,
        ensure_ascii=False)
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


_AGGREGATES = {"total": "sum", "sum": "sum", "count": "count",
               "average": "avg", "avg": "avg", "mean": "avg"}


def _number(value):
    """A finite number, or None; bool is not a number here."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _canonical(value):
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def _union_field(records, field):
    """(the one value the union gives for `field`, problem or None)."""
    missing = [str(r.get("id")) for r in records if field not in r]
    if missing:
        return None, ("field %r is absent from cited record(s) %s; a claim "
                      "cannot rest on a subset" % (field, ", ".join(missing)))
    values = [r.get(field) for r in records]
    distinct = {_canonical(v) for v in values}
    if len(distinct) > 1:
        return None, ("the cited records disagree on %r (%s); state one "
                      "record's value or an aggregate"
                      % (field, ", ".join(sorted(distinct))))
    return values[0], None


def _aggregate(records, field, declared):
    """(recomputed aggregate over the union, problem or None)."""
    shape = _AGGREGATES.get(field)
    if shape is None:
        return None, None
    if shape == "count":
        return len(records), None
    numeric = []
    for name in sorted({k for r in records for k in r if k != "id"}):
        values = [_number(r.get(name)) for r in records]
        if values and all(v is not None for v in values):
            numeric.append((name, values))
    if not numeric:
        return None, ("%r is an aggregate but the cited records carry no "
                      "complete numeric field to recompute it from" % field)
    chosen = [n for n in numeric if n[0] in declared]
    if len(chosen) != 1:
        chosen = numeric if len(numeric) == 1 else []
    if not chosen:
        base = field
        for suffix in ("_total", "_sum", "_count", "_average", "_avg", "_mean"):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
        chosen = [n for n in numeric if n[0] == base]
    if len(chosen) != 1:
        return None, ("%r does not name which numeric field it aggregates; "
                      "the union has %s"
                      % (field, ", ".join(n for n, _ in numeric)))
    values = chosen[0][1]
    got = sum(values)
    if shape == "avg":
        got /= len(values)
    return round(got, 10), None


def _stated_union_failures(answer, records, declared):
    """Claims in the answer that the union of cited records does not support."""
    text = answer.get("answer") or answer.get("text") or ""
    failures = []
    fields = {k for r in records for k in r}
    for field, stated in _stated_claims(text):
        if field in fields:
            if field not in declared:
                failures.append("the answer states undeclared field %r"
                                % field)
                continue
            actual, problem = _union_field(records, field)
        else:
            actual, problem = _aggregate(records, field, declared)
        if problem:
            failures.append(problem)
        elif actual is None:
            failures.append("the answer states field %r, which is absent from "
                            "the cited records" % field)
        elif not _same_value(stated, actual):
            failures.append("the answer says %s=%r, the cited union gives %r"
                            % (field, stated, actual))
    return failures


def union_check(answer, resolved, specs=None):
    """Deterministic audit of one turn's already digest-checked citations.

    `resolved` is [{"tool", "id", "record"}] - one item per citation, in the
    order the turn made them.  Duplicates are refused rather than counted
    twice, and every stated field or aggregate is checked against the union of
    the unique records, not each record alone.  This is the evidence-layer
    entry point an MCP/turn host can call after batching its calls; it does no
    I/O of its own.
    """
    specs = specs or {}
    seen = set()
    records = []
    failures = []
    for item in resolved or []:
        record = item.get("record") or {}
        key = (str(item.get("tool")), _id_key(item.get("id", record.get("id"))))
        if key in seen:
            failures.append("%s %s: cited more than once; a duplicate does not "
                            "add evidence"
                            % (item.get("tool"),
                               item.get("id", record.get("id"))))
            continue
        seen.add(key)
        records.append(record)
    declared = {"title", "item", "value", "id"}
    for tool in {str(i.get("tool")) for i in (resolved or [])}:
        declared |= set((specs.get(tool) or {}).get("fields") or {})
    failures.extend(_stated_union_failures(answer, records, declared))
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
    resolved = []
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
        resolved.append({"tool": tool, "id": cite.get("id"), "record": rec})

    if resolved:
        for problem in union_check(answer, resolved, specs):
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
