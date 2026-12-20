#!/usr/bin/env python3
"""Check the replay instrument against the saved run row by row.

The CAG numbers are only meaningful if this script's EM/F1/local-judge
recomputation reproduces the saved full-500 row labels exactly.  Exit code 0
means all three fields match on every row.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.environ.get("CAG_SAVED", "/data/agent-work/lme-semantic-results")


def main() -> int:
    results = json.load(open(os.path.join(HERE, "results.json"),
                            encoding="utf-8"))
    saved = {r["index"]: r for r in json.load(
        open(os.path.join(SAVED, "sem-final.json"), encoding="utf-8"))["rows"]}
    bad = {"em": 0, "f1": 0, "judge": 0}
    n = 0
    for row in results["runs"]["base"]["rows"]:
        ref = saved[row["index"]]
        n += 1
        bad["em"] += int(row["before"]["em"] != ref["em"])
        bad["f1"] += int(abs(row["before"]["f1"] - ref["f1"]) > 1e-9)
        bad["judge"] += int(bool(row["before"]["judge"])
                            != bool(ref["judge_label"]))
    print("rows %d  mismatches %s" % (n, bad))
    return 0 if not any(bad.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
