#!/usr/bin/env python
"""Regression suite for training/loop_verify.py.

    .venv/bin/python training/loop_verify_test.py

The contract under test: nothing is accepted without a replay that accepts it,
the same backend answer is required twice (a flipping backend is a veto, not an
average), and a bad backend spec is a reported error rather than an import
crash.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_verify as V  # noqa: E402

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


class Flipping:
    """Accepts on the first call, rejects on the second."""

    def __init__(self):
        self.calls = 0

    def __call__(self, row):
        self.calls += 1
        if self.calls % 2:
            return {"accepted": True, "reason": "first"}
        return {"accepted": False, "reason": "second"}


def main():
    root = tempfile.mkdtemp(prefix="loop-verify-")
    try:
        good = {"id": "r1", "text": "mark mlik as bought",
                "expected": "mark milk as bought",
                "proposal": "mark milk as bought"}
        evidence = V.replay_row(good)
        check("exact expected repair is accepted", evidence["accepted"], evidence)
        check("acceptance records the backend",
              evidence["backend"] == "exact_replay", evidence)
        check("acceptance carries a digest", len(evidence["digest"]) == 64)
        check("both answers are recorded", len(evidence["answers"]) == 2,
              evidence["answers"])

        cases = {
            "mismatch": dict(good, proposal="mark mlik as bought"),
            "no proposal": dict(good, proposal=None),
            "no expected": {"id": "r2", "text": "x", "proposal": "y"},
            "proposal is source": dict(good, text="mark milk as bought"),
        }
        for name, row in cases.items():
            evidence = V.replay_row(row)
            check("%s is rejected" % name, not evidence["accepted"], evidence)

        accepted, rejected = V.verify_rows([good, cases["mismatch"]])
        check("verify_rows splits accepted", len(accepted) == 1
              and len(rejected) == 1, (accepted, rejected))
        check("accepted rows name their verifier",
              accepted[0]["verified_by"] == ["replay:exact_replay"],
              accepted[0].get("verified_by"))
        check("rejected rows carry a quarantine reason",
              rejected[0]["quarantine_reason"] ==
              "proposal_differs_from_expected",
              rejected[0].get("quarantine_reason"))

        evidence = V.replay_row(good, backend=Flipping())
        check("a nondeterministic backend is rejected",
              not evidence["accepted"], evidence)
        check("nondeterminism is named",
              evidence["reason"].startswith("nondeterministic"),
              evidence["reason"])

        backend, error = V.load_backend("operator:truth")
        check("a callable backend loads", backend is not None and error is None,
              error)
        backend, error = V.load_backend("no_such_module:replay")
        check("a missing backend is an error, not a crash",
              backend is None and error, error)
        backend, error = V.load_backend("not-a-spec")
        check("a malformed spec is an error",
              backend is None and "module:callable" in error, error)

        # -- cli -------------------------------------------------------
        rows = os.path.join(root, "rows.jsonl")
        with open(rows, "w") as handle:
            for row in (good, cases["mismatch"], cases["no proposal"]):
                handle.write(json.dumps(row) + "\n")
        out = os.path.join(root, "accepted.jsonl")
        rejects = os.path.join(root, "rejected.jsonl")
        code = V.main(["--rows", rows, "--out", out, "--rejects", rejects])
        check("cli exits 0 on a mixed file", code == 0, code)
        with open(out) as handle:
            written = [json.loads(line) for line in handle if line.strip()]
        check("cli wrote only the accepted row", len(written) == 1, written)
        with open(rejects) as handle:
            written = [json.loads(line) for line in handle if line.strip()]
        check("cli wrote the rejects", len(written) == 2, written)
        code = V.main(["--rows", rows, "--backend", "no_such_module:x"])
        check("cli exits 2 on a bad backend", code == 2, code)
        code = V.main(["--rows", os.path.join(root, "nope.jsonl")])
        check("cli tolerates a missing rows file", code == 0, code)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
