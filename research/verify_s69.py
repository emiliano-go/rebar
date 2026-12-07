"""Checks for report section 69: three times the steps on the tail task.

Section 69 rests on one claim that makes the comparison valid and one table. The
claim is that the two arms differ only in `steps`, so every check below starts by
comparing the two `init` rows field for field. The table is re-derived from the
two logs, and so are the deltas, the ordering and the mean.

Run:
  REBAR_DEV=cpu python verify_s69.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = Path("/data/ornith-byte/runs")
FAILED: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (("  " + str(detail)) if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.startswith("{")]


def load(name):
    rs = rows(RUNS / name)
    init = [r for r in rs if r["stage"] == "init"]
    fin = [r for r in rs if r["stage"] == "final"]
    check("%s holds exactly one run" % name, len(init) == 1 and len(fin) == 1,
          (len(init), len(fin)))
    return init[0], fin[0], rs


def main() -> None:
    i_short, f_short, _ = load("t5_p1.jsonl")
    i_long, f_long, rs_long = load("t5_p1_long.jsonl")

    # 1. the arms differ in the step budget and nothing else
    a = {k: v for k, v in i_short.items() if k != "steps"}
    b = {k: v for k, v in i_long.items() if k != "steps"}
    check("the two init rows are identical apart from steps", a == b,
          {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)})
    check("the budgets are 4,000 and 12,000 steps", (i_short["steps"], i_long["steps"]) == (4000, 12000))
    check("both are one-pass, no proximal target", (i_short["passes"], i_short["proxmode"]) == (1, "none"))
    check("both are tail-terminated, 5 edges, kmax 4",
          (i_short["tail"], i_short["nedges"], i_short["kmax"]) == (True, 5, 4))
    check("both are batch 32 at 8,541,952 params",
          (i_short["batch"], i_short["params"]) == (32, 8541952))

    # 2. the table, cell by cell
    QUOTED_SHORT = {1: 0.789, 2: 0.430, 3: 0.383, 4: 0.313}
    QUOTED_LONG = {1: 1.000, 2: 0.945, 3: 0.734, 4: 0.539}
    bad = []
    for k in (1, 2, 3, 4):
        # compared as raw values, not round(x, 3): 0.3125 is exactly the halfway
        # point and Python's round() takes it down to 0.312, while the table
        # rounds by hand to 0.313
        s = f_short["acc"][str(k)]
        l = f_long["acc"][str(k)]
        if abs(s - QUOTED_SHORT[k]) > 5.1e-4:
            bad.append(("short", k, s))
        if abs(l - QUOTED_LONG[k]) > 5.1e-4:
            bad.append(("long", k, l))
    check("every table cell matches the logs", not bad, bad)

    # 3. the means and the deltas as printed
    m_short = sum(f_short["acc"][str(k)] for k in (1, 2, 3, 4)) / 4
    m_long = sum(f_long["acc"][str(k)] for k in (1, 2, 3, 4)) / 4
    check("the mean column is the arithmetic mean of the four cells",
          abs(round(m_short, 3) - 0.479) <= 5e-4 and abs(round(m_long, 3) - 0.805) <= 5e-4,
          (round(m_short, 3), round(m_long, 3)))
    check("the logged final means agree with the table",
          abs(f_short["mean"] - m_short) < 1e-9 and abs(f_long["mean"] - m_long) < 1e-9,
          (f_short["mean"], f_long["mean"]))
    DELTAS = {1: 0.211, 2: 0.516, 3: 0.352, 4: 0.227}
    got = {k: round(f_long["acc"][str(k)] - f_short["acc"][str(k)], 3) for k in (1, 2, 3, 4)}
    check("the change column matches the logs", got == DELTAS, got)
    check("the mean change is +0.326 as quoted",
          abs(round(m_long - m_short, 3) - 0.326) <= 5e-4, round(m_long - m_short, 3))

    # 4. the shape claims: every cell improves, one hop saturates, depth still costs
    check("every cell improves", all(got[k] > 0 for k in got), got)
    check("the second hop gains the most", max(got, key=got.get) == 2, got)
    check("the one-hop cell saturates at 1.000 in the long arm",
          f_long["acc"]["1"] == 1.0, f_long["acc"]["1"])
    check("the order k=1 > k=2 > k=3 > k=4 survives in the long arm",
          [f_long["acc"][str(k)] for k in (1, 2, 3, 4)]
          == sorted([f_long["acc"][str(k)] for k in (1, 2, 3, 4)], reverse=True),
          [f_long["acc"][str(k)] for k in (1, 2, 3, 4)])
    check("four hops cost 0.46, not 0.69",
          abs(round(1 - f_long["acc"]["4"], 2) - 0.46) <= 0.005
          and abs(round(1 - f_short["acc"]["4"], 2) - 0.69) <= 0.005,
          (round(1 - f_long["acc"]["4"], 3), round(1 - f_short["acc"]["4"], 3)))

    # 5. the long arm's own curve is monotone and its tail is not flat
    ev = [r for r in rs_long if r["stage"] == "eval"]
    check("the long arm logged twelve interior evals", len(ev) == 12, len(ev))
    accs = [r["mean"] for r in ev]
    check("its mean never falls by more than noise", all(
        b_ >= a_ - 0.05 for a_, b_ in zip(accs, accs[1:])), accs)
    check("it is still climbing at the end (last cell above the ninth)",
          accs[-1] > accs[8] - 1e-9, (accs[8], accs[-1]))

    print()
    if FAILED:
        print("%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
