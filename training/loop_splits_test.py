#!/usr/bin/env python
"""Regression suite for training/loop_splits.py.

    .venv/bin/python training/loop_splits_test.py

The two invariants: an epoch manifest is write-once and byte-stable for the
same rows, and a row that shares a text or template with the training splits
is reported as leaked (so it can never be evaluated as held-out).
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_splits as SP  # noqa: E402
from loop_schema import digest  # noqa: E402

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


def rows(n=30):
    out = []
    for index in range(n):
        out.append({"id": "r%d" % index,
                    "text": "do task %d please" % index,
                    "expected": "task %d done" % index})
    # two rows that differ only in a slot: same command template
    out.append({"id": "twin-a", "text": "add 3 apples", "expected": "add 3 apples"})
    out.append({"id": "twin-b", "text": "add 9 apples", "expected": "add 9 apples"})
    return out


def main():
    root = tempfile.mkdtemp(prefix="loop-splits-")
    try:
        data = rows()
        key = SP.split_key({"text": "add 3 apples"})
        check("split key is template shaped", key.startswith("skeleton:"), key)
        bucket = int(digest(key), 16) % 5
        check("assignment follows the documented buckets",
              SP.assign_split(key) == SP.SPLIT_BUCKETS[bucket],
              (bucket, SP.assign_split(key)))
        check("assignment is deterministic",
              {SP.assign_split(key) for _ in range(5)} ==
              {SP.assign_split(key)})
        check("every assignment is a real split",
              all(SP.assign_split("k%d" % i) in SP.SPLITS for i in range(50)))

        # -- freeze ----------------------------------------------------
        path, manifest = SP.freeze(data, 1, root)
        check("manifest is written", os.path.exists(path), path)
        SP.validate_manifest(manifest)
        check("every row is placed",
              sum(manifest["rows"].values()) == len(data), manifest["rows"])
        check("manifest records a hash per split",
              all(len(manifest["sha256"][name]) == 64 for name in SP.SPLITS),
              manifest["sha256"])
        try:
            SP.freeze(data, 1, root)
            raised = False
        except FileExistsError:
            raised = True
        check("an epoch is write-once", raised)

        # -- crash residue ---------------------------------------------
        # The manifest is written last, so a crash can leave the split rows
        # without it. That folder is residue, not a frozen epoch: the retry
        # must rebuild it instead of raising FileExistsError forever.
        os.unlink(path)
        path3, manifest3 = SP.freeze(data, 1, root)
        check("an epoch folder without its manifest is rebuilt",
              os.path.exists(path3) and manifest3["sha256"] == manifest["sha256"],
              (path3, manifest3["sha256"], manifest["sha256"]))
        try:
            SP.freeze(data, 1, root)
            raised2 = False
        except FileExistsError:
            raised2 = True
        check("the rebuilt epoch is write-once again", raised2)

        # -- stability -------------------------------------------------
        root2 = os.path.join(root, "second")
        _, manifest2 = SP.freeze(data, 1, root2)
        check("the same rows freeze to the same hashes",
              manifest["sha256"] == manifest2["sha256"],
              (manifest["sha256"], manifest2["sha256"]))

        # -- grouping --------------------------------------------------
        split_rows = SP.load_split_rows(root, 1)
        where = {}
        for name in SP.SPLITS:
            for row in split_rows[name]:
                where[row["id"]] = name
        check("rows sharing a template share a split",
              where["twin-a"] == where["twin-b"],
              (where["twin-a"], where["twin-b"]))
        check("split files together hold every row",
              sum(len(v) for v in split_rows.values()) == len(data),
              {k: len(v) for k, v in split_rows.items()})
        loaded = SP.load_manifest(path)
        check("manifest round-trips", loaded["sha256"] == manifest["sha256"])

        # -- leakage ---------------------------------------------------
        train = SP.manifest_train_rows(root, 1, exclude="heldout")
        heldout_ids = {row["id"] for row in split_rows["heldout"]}
        check("training rows exclude the held-out split",
              not ({row["id"] for row in train} & heldout_ids))
        candidate = [{"id": "c1", "text": train[0]["text_key"],
                      "expected": "unrelated"}]
        result = SP.leak_check(candidate, train)
        check("a copied row is caught as leakage",
              result["leaked"] >= 1 and result["text_overlap"] >= 1, result)
        candidate = [{"id": "c1b", "text": "unrelated words",
                      "expected": train[0]["skeleton_key"]}]
        result = SP.leak_check(candidate, train)
        check("a shared template is caught as leakage",
              result["leaked"] >= 1 and result["skeleton_overlap"] >= 1, result)
        clean = [{"id": "c2", "text": "zzz never seen zzz",
                  "expected": "zzz never seen zzz"}]
        result = SP.leak_check(clean, train)
        check("a disjoint row is clean", result["leaked"] == 0, result)

        # -- cli -------------------------------------------------------
        source = os.path.join(root, "rows.jsonl")
        with open(source, "w") as handle:
            for row in data:
                handle.write(json.dumps(row) + "\n")
        cli_root = os.path.join(root, "cli")
        code = SP.main(["--root", cli_root, "--rows", source, "--freeze",
                        "--epoch", "2"])
        check("cli freeze exits 0", code == 0, code)
        code = SP.main(["--root", cli_root, "--rows", source, "--leak",
                        "--epoch", "2"])
        check("cli leak exits 1 when rows are in the training splits", code == 1,
              code)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
