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

        # A retried night (same day) must not append the same events again:
        # ids are content-derived, so a duplicate is pure growth.
        events_path = os.path.join(loop_root, "events", "1970-01-01.jsonl")
        with open(events_path) as fh:
            ids = [json.loads(line)["id"] for line in fh if line.strip()]
        check("a retried night does not duplicate events",
              len(ids) == len(set(ids)), ids)
        check("the retry reports what was already recorded",
              report["phases"]["observe"]["events_already_recorded"] > 0,
              report["phases"]["observe"])

        measured = write(os.path.join(root, "nightly-measured.json"), [
            json.dumps({"suites": {
                "a_test": {"status": "PASS", "rc": 0},
                "b_test": {"status": "FAIL", "rc": 1}}})])
        stable_root = os.path.join(root, "stable-count")
        counts = []
        for _ in range(3):
            code, report = N.run(stable_root, 60, now=1000,
                                 capture=capture, measured=measured)
            counts.append(None if code != 0 else
                          report["phases"]["observe"]
                          ["events_already_recorded"])
        check("already-recorded count does not grow on identical retries",
              counts[0] == 0 and counts[1] and counts[1] == counts[2],
              counts)

        # A production verifier is a backend, exactly as loop_mine takes one;
        # the driver used to have no way to pass it, so every real capture
        # row was quarantined for lacking an expected target.
        def accept_a_proposal(row):
            if row.get("proposal"):
                return {"accepted": True, "reason": "test_backend"}
            return False
        backend_root = os.path.join(root, "with-backend")
        code, report = N.run(backend_root, 60, now=1000, capture=capture,
                             backend=accept_a_proposal)
        check("a backend verifier produces curated rows",
              code == 0 and report["phases"]["mine"]["curated"] == 2,
              report["phases"]["mine"])
        check("a backend night freezes the split",
              report["phases"]["freeze"]["status"] == "frozen",
              report["phases"]["freeze"])

        mods = os.path.join(root, "mods")
        os.makedirs(mods)
        with open(os.path.join(mods, "nightly_backend_mod.py"), "w") as fh:
            fh.write("def accept(row):\n"
                     "    return bool(row.get('proposal'))\n")
        sys.path.insert(0, mods)
        try:
            code = N.main(["--root", os.path.join(root, "cli-backend"),
                           "--budget-seconds", "60", "--capture", capture,
                           "--backend", "nightly_backend_mod:accept"])
            bad = N.main(["--root", os.path.join(root, "cli-bad-backend"),
                          "--backend", "nonsense"])
        finally:
            sys.path.remove(mods)
        check("cli --backend is passed through", code == 0, code)
        check("an unreadable backend spec exits 2", bad == 2, bad)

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
