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

        # -- per-owner grouping ----------------------------------------
        by_owner = {}
        for row in mined:
            by_owner.setdefault(row["owner"], []).append(row)
        check("two owners stay two groups", len(by_owner) == 2, by_owner)
        try:
            M.curate(mined, root=root, epoch=1)
            mixed_refused = False
        except ValueError:
            mixed_refused = True
        check("curating a mixed-owner set is refused", mixed_refused)

        def curate_owner(owner, **kw):
            return M.curate(by_owner[owner], root=root, epoch=1, **kw)

        # -- curation: replay ------------------------------------------
        u1 = next(owner for owner, rows in by_owner.items()
                  if any(r["text"] == "mark mlik as bought" for r in rows))
        u1_rows = [r for r in mined if r["owner"] == u1]
        u2 = next(owner for owner in by_owner if owner != u1)
        u2_rows = by_owner[u2]
        curated, quarantine, leak = M.curate(u1_rows, root=root, epoch=1)
        curated2, quarantine2, _ = M.curate(u2_rows, root=root, epoch=1)
        curated, quarantine = curated + curated2, quarantine + quarantine2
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
        consented, _, _ = M.curate(u1_rows, root=root, epoch=1, consent=True)
        with_text = [row for row in consented
                     if row["text"] == "mark milk as bought"]
        check("consent stores the repaired text", len(with_text) == 1, with_text)
        check("consent is recorded",
              with_text[0]["privacy"]["consent"] == "dataset")

        # -- curation: leakage ----------------------------------------
        # A frozen epoch whose dev rows share the first candidate's text.
        train = [{"id": "t1", "text": "mark mlik as bought",
                  "expected": "mark milk as bought", "owner": u1}]
        leaked, quarantine, leak = M.curate(u1_rows, root=root, epoch=1,
                                            split_rows=train)
        check("a leaked row is not curated",
              len(leaked) == len(curated) - 1, (len(leaked), len(curated)))
        check("leakage is reported", leak and leak["leaked"] >= 1, leak)
        check("leaked rows are quarantined as leakage",
              any(q["stage"] == "leakage" for q in quarantine),
              [q.get("stage") for q in quarantine])
        other_train = [{"id": "t2", "text": "mark mlik as bought",
                        "expected": "mark milk as bought",
                        "owner": "sha256:" + "0" * 16}]
        not_leaked, _, other_leak = M.curate(u1_rows, root=root, epoch=1,
                                            split_rows=other_train)
        check("another owner's training rows are not a leak",
              len(not_leaked) == len(curated) and other_leak["leaked"] == 0,
              (len(not_leaked), other_leak))
        try:
            SP.leak_check([{"id": "a", "owner": "u1"},
                           {"id": "b", "owner": "u2"}], [])
            mixed_leak_refused = False
        except ValueError:
            mixed_leak_refused = True
        check("the leakage check refuses mixed-owner candidates",
              mixed_leak_refused)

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
        check("run reports one section per owner",
              len(report["owners"]) == 2, report["owners"])
        for kind in ("raw", "curated", "quarantine"):
            for path in report["paths"][kind]:
                check("run wrote %s" % os.path.basename(path),
                      os.path.exists(path))
        per_file = []
        for path in report["paths"]["curated"]:
            with open(path) as handle:
                per_file.append({json.loads(line)["privacy"]["owner_hash"]
                                 for line in handle if line.strip()})
        check("no curated file holds two owners",
              all(len(owners) <= 1 for owners in per_file), per_file)
        check("both owners are reported",
              len(report["owners"]) == 2, report["owners"])
        report2 = M.run(loop_root, capture, None, None, 1, False, "s")
        with open(report["paths"]["curated"][0]) as handle:
            again = [json.loads(line) for line in handle if line.strip()]
        check("rerun replaces rather than appends",
              len(again) <= report2["curated"], (len(again), report2["curated"]))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
