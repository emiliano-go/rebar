"""Checks for section 66: the ten-pass depth arm against one pass, at equal and at 3x compute.

Every number in the section is asserted against the JSONL logs it came from, so a
stale log or a typo fails here instead of publishing a wrong table.

  d10_p1        one pass,  48,000 steps
  d10_p10       ten passes, 4,800 steps   -> 48,000 pass-steps
  d10_p10_long  ten passes, 14,400 steps  -> 144,000 pass-steps

Run: python verify_s66.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = Path("/data/ornith-byte/runs")
FAILED: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("  " + str(detail) if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def rows(name):
    with open(RUNS / (name + ".jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def final(name):
    return [r for r in rows(name) if r.get("stage") == "final"][-1]


def mean_of(rec):
    acc = rec["acc"]
    return sum(acc.values()) / len(acc)


def main() -> None:
    curves = {}
    for name in ("d10_p1", "d10_p10", "d10_p10_long"):
        rec = final(name)
        curves[name] = rec
        check("%s has ten hops" % name, len(rec["acc"]) == 10, len(rec["acc"]))
        check("%s mean matches its own curve" % name,
              abs(mean_of(rec) - sum(rec["acc"].values()) / 10) < 1e-9)

    # the published means, to four decimals
    want = {"d10_p1": 0.2547, "d10_p10": 0.0500, "d10_p10_long": 0.1695}
    for name, w in want.items():
        got = mean_of(curves[name])
        check("%s mean is %.4f" % (name, w), abs(got - round(got, 4)) < 5e-5
              and abs(round(got, 4) - w) < 6e-5, round(got, 4))

    # the published full curves, cell by cell
    full = {
        "d10_p1": [0.766, 0.430, 0.273, 0.234, 0.203, 0.156, 0.148, 0.141, 0.094, 0.102],
        "d10_p10": [0.094, 0.070, 0.070, 0.055, 0.070, 0.031, 0.023, 0.031, 0.016, 0.039],
        "d10_p10_long": [0.297, 0.234, 0.195, 0.203, 0.195, 0.133, 0.117, 0.109, 0.109, 0.102],
    }
    for name, cells in full.items():
        for i, want_cell in enumerate(cells, start=1):
            got = curves[name]["acc"][str(i)]
            check("%s k=%d is %.3f" % (name, i, want_cell), abs(got - want_cell) < 6e-4, got)

    # the four trajectory cells quoted
    for step, want_mean in ((7200, 0.0516), (8400, 0.1016), (10800, 0.1344), (14400, 0.1766)):
        r = next(x for x in rows("d10_p10_long") if x.get("stage") == "eval" and x["step"] == step)
        check("long arm at step %d is %.4f" % (step, want_mean),
              abs(r["mean"] - want_mean) < 6e-4, r["mean"])

    # the published k=1 and k=10 cells
    for name, k1, k10 in (("d10_p1", 0.766, 0.102), ("d10_p10", 0.094, 0.039),
                          ("d10_p10_long", 0.297, 0.102)):
        check("%s k=1 is %.3f" % (name, k1), abs(curves[name]["acc"]["1"] - k1) < 6e-4,
              curves[name]["acc"]["1"])
        check("%s k=10 is %.3f" % (name, k10), abs(curves[name]["acc"]["10"] - k10) < 6e-4,
              curves[name]["acc"]["10"])

    # the compute-normalised claim: 3x the pass-steps, still behind one pass
    equal = mean_of(curves["d10_p1"]) / mean_of(curves["d10_p10"])
    per_step_long = mean_of(curves["d10_p1"]) / mean_of(curves["d10_p10_long"])
    check("equal pass-steps: one pass beats ten by about five times",
          4.6 < equal < 5.6, round(equal, 2))
    check("3x pass-steps: one pass still beats ten by about 1.5 times",
          1.4 < per_step_long < 1.6, round(per_step_long, 2))
    check("tripling compute improves the loop", mean_of(curves["d10_p10_long"])
          > mean_of(curves["d10_p10"]))

    # the trajectory claim: the arm only starts learning after step 7,200
    ev = [r for r in rows("d10_p10_long") if r.get("stage") == "eval"]
    steps = [r["step"] for r in ev]
    check("long arm has twelve evals", len(ev) == 12, len(ev))
    before = [r["mean"] for r in ev if r["step"] <= 7200]
    after = [r["mean"] for r in ev if r["step"] > 7200]
    check("nothing above 0.06 before step 7,200", max(before) < 0.06, max(before))
    check("above 0.10 after step 7,200", min(after) > 0.10, min(after))
    check("still rising at the end: last eval above the 12,000-step eval",
          ev[-1]["mean"] > ev[9]["mean"], (ev[-1]["mean"], ev[9]["mean"]))
    rise = ev[-1]["mean"] - ev[-4]["mean"]
    check("the last 3,600 steps add 0.042", 0.03 < rise < 0.06, round(rise, 4))
    # a straight-line fit of that last quarter is the only basis for saying how
    # much more compute parity would need; it is an extrapolation, and the
    # section says so.
    need_total = 144000 + 36000 * (mean_of(curves["d10_p1"]) - ev[-1]["mean"]) / rise
    check("parity would need about 4.4x the single-pass pass-steps",
          4.0 < need_total / 48000 < 5.0, round(need_total / 48000, 2))

    # the mechanism claim: the passes agree with each other
    for name in ("d10_p10", "d10_p10_long"):
        evs = [r for r in rows(name) if r.get("stage") == "eval"]
        pa = [v for k, vs in evs[-1]["pass_agree"].items() for v in vs]
        m = sum(pa) / len(pa)
        check("%s passes agree about 0.87 of the time" % name, 0.82 < m < 0.92, round(m, 3))
        check("%s has nine agreement pairs per edge" % name,
              all(len(v) == 9 for v in evs[-1]["pass_agree"].values()))

    # the run finished inside its budget rather than being cut off
    for name, budget in (("d10_p1", 7200), ("d10_p10", 7200), ("d10_p10_long", 7200)):
        el = final(name)["elapsed_s"]
        check("%s finished inside its budget" % name, el < budget, el)

    print()
    if FAILED:
        print("%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
