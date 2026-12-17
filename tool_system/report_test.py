"""Tests for the report layer: a multi-page document assembled from records.

The layer's promise is narrow and checkable: every clause comes from a
record, appears exactly once, and nothing else is allowed into the text.
These tests fail loudly if any of that stops being true.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import report
from core_py import sqlite_store

ROOT = "/tmp/rebar_suites/report_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

ACTORS = ["Ardia", "Belor", "Celm", "Fenn", "Goran"]
VERBS = ["closed the border with", "signed a treaty with", "withdrew from",
         "reopened the port of", "cut trade with"]

facts = []
for i in range(300):
    facts.append({
        "id": "f%d" % (i + 1),
        "title": "event %d" % (i + 1),
        "value": "%s %s %s" % (ACTORS[i % 5], VERBS[i % 5],
                               ACTORS[(i + 1) % 5]),
        "year": 1930 + (i // 5),
    })

meetings = []
for i in range(40):
    meetings.append({"id": "m%d" % (i + 1),
                     "title": "planning session %d" % (i + 1),
                     "who": ACTORS[i % 5],
                     "date": "%d-03-02" % (1960 + i)})

shopping = [{"id": "s1", "item": "milk"}, {"id": "s2", "item": "bread"},
            {"id": "s3", "item": "café"}, {"id": "s4", "item": "bread"},
            {"id": "s5", "item": "bread"}]

# Judgement: the report layer is not the JSON path, so the fixture is the
# SQLite store the engine actually writes (report.load_records reads it).
for name, rows in (("facts", facts), ("meetings", meetings),
                   ("shopping", shopping)):
    sqlite_store.save_records(DATA, name, rows)

fails = []
checks = [0]


def chk(name, cond, extra=""):
    checks[0] += 1
    line = ("PASS " if cond else "FAIL ") + name
    if extra and not cond:
        line += "  " + str(extra)
    print(line)
    if not cond:
        fails.append(name)


records = report.load_records(DATA)
chk("loads every row", len(records) == 345, len(records))
chk("three sections", len({r.section for r in records}) == 3)
chk("undated rows carry no year",
    all(r.year is None for r in records if r.section == "Shopping"))

out = report.render_report(records, "Record report", 0.8, seed=5)
chk("reaches five page scale", out["pages"] >= 4.0,
    (out["words"], out["pages"]))
chk("document gate is clean", out["gate"]["ok"], out["gate"]["problems"])
chk("every paragraph clean", out["paragraphs_ok"] == out["paragraphs"],
    (out["paragraphs_ok"], out["paragraphs"]))

distinct = {r.clause for r in records}
chk("each distinct clause appears once",
    all(out["prose"].count(c) == 1 for c in distinct),
    [c for c in distinct if out["prose"].count(c) != 1][:3])

chk("repeated record marked, not duplicated", "- bread (three times)" in
    out["markdown"])
chk("provenance covers the record",
    "| event 1: Ardia closed the border with Belor | f1 |" in out["markdown"])

zero_a = report.render_report(records, "Record report", 0.0, seed=1)
zero_b = report.render_report(records, "Record report", 0.0, seed=99)
chk("temperature zero is deterministic",
    zero_a["markdown"] == zero_b["markdown"])

hot = report.render_report(records, "Record report", 1.8, seed=1)
chk("temperature changes the prose without breaking the gate",
    hot["prose"] != zero_a["prose"] and hot["gate"]["ok"])

try:
    report.render_report([], "empty")
    chk("empty record raises", False)
except ValueError:
    chk("empty record raises", True)

gate = report.check_document(out["prose"] + " In 2087 the record was audited.",
                             records)
chk("gate rejects an invented number",
    not gate["ok"] and any("2087" in p for p in gate["problems"]))

gate = report.check_document(out["prose"] + " An analyst confirmed the pattern.",
                             records)
chk("gate rejects an invented word",
    not gate["ok"] and any("analyst" in p for p in gate["problems"]))

gate = report.check_document(out["prose"] + " " + records[0].clause, records)
chk("gate rejects a duplicated clause", not gate["ok"])

print("REPORT-TEST-DONE %d/%d" % (checks[0] - len(fails), checks[0]))
sys.exit(1 if fails else 0)
