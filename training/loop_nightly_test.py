#!/usr/bin/env python
"""Regression suite for training/loop_nightly.py.

    .venv/bin/python training/loop_nightly_test.py

A night with no data must be a calm exit 0, a night with synthetic capture must
leave a frozen split and a report behind, a zero budget must be exit 3 with the
phases it did not run named, and a root inside a checkout must be refused.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_nightly as N  # noqa: E402

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def main():
    root = tempfile.mkdtemp(prefix="loop-nightly-")
    try:
        loop_root = os.path.join(root, "empty")
        code, report = N.run(loop_root, 60, now=1000)
        check("an empty night exits 0", code == 0, (code, report))
        check("an empty night observes nothing",
              report["phases"]["observe"]["events"] == 0)
        check("an empty night mines nothing",
              report["phases"]["mine"]["mined"] == 0)
        check("an empty night does not freeze a split",
              report["phases"]["freeze"]["status"] == "no curated rows")
        check("an empty night writes its report",
              os.path.exists(os.path.join(loop_root, "reports",
                                          "nightly-1970-01-01.json")))

        capture = write(os.path.join(root, "capture.jsonl"), [
            {"ts": 1000, "text": "mark mlik as bought", "reason": "no_subject",
             "verdict": "no_proposal", "proposal": "mark milk as bought",
             "replay": "mark milk as bought", "user": "u1"},
            {"ts": 1001, "text": "add 3 apples", "reason": "wrong",
             "verdict": "rejected", "proposal": "add 4 apples",
             "replay": "add 3 apples", "user": "u1"},
            {"ts": 1002, "text": "what now", "reason": "new",
             "verdict": "brand_new_verdict", "user": "u2"},
        ])
        loop_root = os.path.join(root, "with-data")
        code, report = N.run(loop_root, 60, now=1000, capture=capture)
        check("a night with capture exits 0", code == 0, (code, report))
        check("all verdicts reach the report",
              set(report["phases"]["mine"]["by_verdict"]) ==
              {"no_proposal", "rejected", "brand_new_verdict"},
              report["phases"]["mine"]["by_verdict"])
        check("one curated row survives replay",
              report["phases"]["mine"]["curated"] == 1,
              report["phases"]["mine"])
        check("the split is frozen on the first night",
              report["phases"]["freeze"]["status"] == "frozen",
              report["phases"]["freeze"])
        manifest = os.path.join(loop_root, "splits", "epoch-1.json")
        check("the manifest exists", os.path.exists(manifest))

        code, report = N.run(loop_root, 60, now=1001, capture=capture)
        check("a second night reuses the frozen epoch",
              code == 0 and report["phases"]["freeze"]["status"] ==
              "already frozen", report["phases"]["freeze"])

        loop_root = os.path.join(root, "no-budget")
        code, report = N.run(loop_root, 0, now=1000, capture=capture)
        check("a zero budget exits 3", code == 3, (code, report))
        check("a zero budget names what it skipped",
              report["skipped"] == ["observe", "mine", "freeze"],
              report["skipped"])
        check("a zero budget still writes a report",
              os.path.exists(os.path.join(loop_root, "reports",
                                          "nightly-1970-01-01.json")))

        checkout = os.path.join(root, "checkout")
        os.makedirs(checkout)
        open(os.path.join(checkout, ".git"), "w").close()
        code, report = N.run(os.path.join(checkout, "loop"), 60, now=1000)
        check("a loop root inside a checkout is refused", code == 2,
              (code, report))
        check("the refusal is named", "checkout" in report.get("error", ""),
              report.get("error"))

        code = N.main(["--root", os.path.join(root, "cli"), "--budget-seconds",
                       "60"])
        check("cli with no sources exits 0", code == 0, code)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
