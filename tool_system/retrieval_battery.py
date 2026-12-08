#!/usr/bin/env python3
"""Retrieval: does the store rank better than it merely matches?

The review asks for hybrid retrieval that does not need an embedding model. This
measures the arm rather than describing it. Two procedures share the registered
noun "backup", so the registry alone ties them, and one sentence names what only
one of them says in its own words. Without the arm the turn is a question for
the person. With it, the record the sentence talks about wins.

The point of measuring it here is that a ranker is easy to add and easy to
overreach with: R3 disables the arm and expects the same sentence to become a
question again, R5 and R6 check it invents nothing when there is nothing to
rank, and R1 checks the tie is real so the rest of the file is not measuring a
scenario that never occurs.

Run: PYTHONPATH=../rebar-mcp python3 retrieval_battery.py
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(REPO), "rebar-mcp"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = "/tmp/rebar_suites/retrieval_battery"
DATA = os.path.join(ROOT, "users", "default")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(DATA, exist_ok=True)

SEED = json.load(open(tool_ctl.BUNDLED))
for seeded in SEED["tools"]:
    rows = []
    if seeded["archive"] == "procedures.json":
        rows = [
            {"id": "p1", "title": "backup",
             "value": "copy to the nas at midnight",
             "valid_from": "2026-12-01T00:00:00.000000"},
            {"id": "p2", "title": "backup",
             "value": "upload the archive to the cloud",
             "valid_from": "2026-12-02T00:00:00.000000"},
        ]
    with open(os.path.join(DATA, seeded["archive"]), "w") as fh:
        json.dump(rows, fh)

fail = 0


def verdict(name, ok, detail=""):
    global fail
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       "" if ok else " - " + str(detail)[:200]))
    if not ok:
        fail += 1


ctl = tool_ctl.ToolCtl(data=ROOT)

plain = ctl.handle("forget the backup procedure")
verdict("R1 the registry alone cannot separate the two procedures",
        plain.get("status") == "abstain"
        and plain.get("reason") == "ambiguous", plain)

named = ctl.handle("forget the cloud backup procedure")
rec = named.get("record") or {}
verdict("R2 the record the sentence talks about wins",
        named.get("status") == "pending_confirm" and rec.get("id") == "p2",
        named)

saved = ctl._rank
ctl._rank = lambda *a, **k: {}
try:
    off = ctl.handle("forget the cloud backup procedure")
finally:
    ctl._rank = saved
verdict("R3 without the arm the same sentence asks which one",
        off.get("status") == "abstain" and off.get("reason") == "ambiguous",
        off)

q = ctl.handle("what is the cloud backup procedure")
ids = [r.get("id") for r in (q.get("records") or [])]
verdict("R4 a list puts the record the turn names first", ids[:1] == ["p2"], ids)

verdict("R5 an empty turn ranks nothing",
        ctl._rank("procedures", ctl._read("procedures"), "") == {})

ranks = ctl._rank("procedures", ctl._read("procedures"), "backup procedure")
verdict("R6 a word both records share separates neither",
        ranks.get("p1") == ranks.get("p2"), ranks)

print("\nFAILS: %d" % fail)
shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(1 if fail else 0)
