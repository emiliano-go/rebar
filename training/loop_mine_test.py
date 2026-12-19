#!/usr/bin/env python
"""Regression suite for training/loop_mine.py.

    .venv/bin/python training/loop_mine_test.py

Synthetic capture only. Checks that every verdict is mined (including one the
code has never heard of), that dedupe merges provenance instead of dropping
evidence, that curation keeps only replay-accepted rows, that a leaked row is
quarantined rather than re-split, and that consent changes what text is stored.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_mine as M  # noqa: E402
import loop_splits as SP  # noqa: E402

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
            handle.write((row if isinstance(row, str) else json.dumps(row)) + "\n")
    return path


def main():
    root = tempfile.mkdtemp(prefix="loop-mine-")
    try:
        capture = write(os.path.join(root, "capture.jsonl"), [
            {"ts": 1000, "text": "mark mlik as bought", "reason": "no_subject",
             "verdict": "no_proposal", "proposal": "mark milk as bought",
             "replay": "mark milk as bought", "user": "u1"},
            {"ts": 1001, "text": "mark mlik as bought", "reason": "no_subject",
             "verdict": "no_proposal", "proposal": "mark milk as bought",
             "replay": "mark milk as bought", "user": "u1"},
            {"ts": 1002, "text": "add 3 apples", "reason": "wrong_amount",
             "verdict": "rejected", "proposal": "add 4 apples",
             "replay": "add 3 apples", "user": "u2"},
            {"ts": 1003, "text": "hello there", "reason": "new_kind",
             "verdict": "brand_new_verdict", "user": "u2"},
            {"ts": 1004, "text": "spent 5 on lunch", "reason": "ok",
             "verdict": "accepted", "proposal": "record lunch 5",
             "replay": "record lunch 5", "user": "u1"},
        ])
        raw, problems = M.read_capture_failures(capture, salt="s")
        check("every capture row is mined", len(raw) == 5 and not problems,
              (len(raw), problems))
        check("all verdicts are present",
              {row["verdict"] for row in raw} ==
              {"no_proposal", "rejected", "brand_new_verdict", "accepted"},
              {row["verdict"] for row in raw})
        check("accepted is kept but not marked a failure",
              [row["is_failure"] for row in raw if row["verdict"] == "accepted"]
              == [False])
        check("capture text is redacted and normalised",
              raw[0]["text_norm"] == "mark mlik as bought"
              and raw[0]["skeleton"])

        # -- dedupe ----------------------------------------------------
        mined = M.mine(raw)
        first = [row for row in mined if row["text"] == "mark mlik as bought"]
        check("duplicate lesson collapses to one row", len(first) == 1, first)
        check("duplicates are counted", first[0]["duplicates"] == 1,
              first[0]["duplicates"])
        check("provenance keeps both source lines",
              len(first[0]["provenance"]) == 2,
              first[0]["provenance"])
        check("mine is stable across runs",
              [row["id"] for row in mined] == [row["id"] for row in M.mine(raw)])
        check("dedupe key is recorded", all(row["dedupe_key"] for row in mined))

        # -- curation: replay ------------------------------------------
        curated, quarantine, leak = M.curate(mined, root=root, epoch=1)
        check("exact-expected rows are curated", len(curated) == 2, len(curated))
        check("mismatched and missing proposals are quarantined",
              len(quarantine) == 2, [q["quarantine_reason"] for q in quarantine])
        reasons = {q["quarantine_reason"] for q in quarantine}
        check("quarantine names why",
              "proposal_differs_from_expected" in reasons
              and "no_proposal" in reasons, reasons)
        check("curated rows validate",
              all(M.validate_curated(row) is row for row in curated))
        check("curated rows carry replay evidence",
              all(row["verified_by"] and row["replay_digest"] for row in curated))
        check("no leakage check without a split set", leak is None)
        check("template is stored without consent",
              all(row["privacy"]["consent"] == "template-only"
                  and row["text"] == row["template"] for row in curated))

        # -- curation: consent ----------------------------------------
        consented, _, _ = M.curate(mined, root=root, epoch=1, consent=True)
        with_text = [row for row in consented
                     if row["text"] == "mark milk as bought"]
        check("consent stores the repaired text", len(with_text) == 1, with_text)
        check("consent is recorded",
              with_text[0]["privacy"]["consent"] == "dataset")

        # -- curation: leakage ----------------------------------------
        # A frozen epoch whose dev rows share the first candidate's text.
        train = [{"id": "t1", "text": "mark mlik as bought",
                  "expected": "mark milk as bought"}]
        leaked, quarantine, leak = M.curate(mined, root=root, epoch=1,
                                            split_rows=train)
        check("a leaked row is not curated",
              len(leaked) == len(curated) - 1, (len(leaked), len(curated)))
        check("leakage is reported", leak and leak["leaked"] >= 1, leak)
        check("leaked rows are quarantined as leakage",
              any(q["stage"] == "leakage" for q in quarantine),
              [q.get("stage") for q in quarantine])

        # -- split grouping -------------------------------------------
        keys = [SP.split_key({"text": "add 3 apples"}),
                SP.split_key({"text": "add 9 apples"})]
        check("same template groups into the same split key", keys[0] == keys[1])
        check("split assignment is deterministic",
              SP.assign_split(keys[0]) == SP.assign_split(keys[0]))
        check("split assignment is one of the three",
              SP.assign_split(keys[0]) in SP.SPLITS)

        # -- end-to-end run -------------------------------------------
        loop_root = os.path.join(root, "loop")
        report = M.run(loop_root, capture, None, None, 1, False, "s")
        check("run mines and curates", report["mined"] == 4
              and report["curated"] == 2, report)
        check("run counts verdicts", set(report["by_verdict"]) ==
              {"no_proposal", "rejected", "brand_new_verdict", "accepted"},
              report["by_verdict"])
        for path in report["paths"].values():
            check("run wrote %s" % os.path.basename(path), os.path.exists(path))
        report2 = M.run(loop_root, capture, None, None, 1, False, "s")
        with open(report["paths"]["curated"]) as handle:
            again = [json.loads(line) for line in handle if line.strip()]
        check("rerun replaces rather than appends",
              len(again) == report2["curated"], (len(again), report2["curated"]))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
