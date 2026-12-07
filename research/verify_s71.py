"""Checks for report section 71: the eight-digit wall was the budget.

Four kinds of claim, each checked against a source on disk:
  1. the arm is the one §68 ran, only longer (init row of think_n8_long.jsonl)
  2. the curve and the final cell-by-cell table come from the log
  3. the claim that the rate is a cosine over the whole run is checked against
     every logged lr, and the two rates quoted in the text are derived from it
  4. the contrast and the two ratios come from think_n8_none.jsonl and
     wide_rand.jsonl

Run:
  REBAR_DEV=cpu python verify_s71.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNS = Path("/data/ornith-byte/runs")

FAILED: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (("  " + str(detail)) if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def rows(name):
    return [json.loads(x) for x in (RUNS / name).read_text().splitlines() if x.startswith("{")]


def main() -> None:
    rs = rows("think_n8_long.jsonl")
    init = [r for r in rs if r["stage"] == "init"]
    evals = {r["step"]: r for r in rs if r["stage"] == "eval"}
    train = {r["step"]: r for r in rs if r["stage"] == "train"}
    final = [r for r in rs if r["stage"] == "final"]

    # 1. the arm is §68's arm with a longer budget
    check("one run, one init row, one final row",
          len(init) == 1 and len(final) == 1, (len(init), len(final)))
    cfg = init[0]
    check("no scratch block, eight digit counts, cosine over 16,000 steps",
          (cfg["scratch"], cfg["kmax"], cfg["steps"]) == ("none", 8, 16000), cfg)
    # xthink.py does not log seq in its init row, so that one comes from the
    # queue command (`--seq 320`) and is not asserted here.
    check("batch 12 and lr 3e-4 as quoted",
          (cfg["batch"], cfg["lr"]) == (12, 3e-4), cfg)
    check("8,541,952 params, the same model as §68 and §70",
          cfg["params"] == 8541952, cfg["params"])

    # 2. the curve, cell by cell
    QUOTED = {
        2000: {1: 0.156, 2: 0.000, 4: 0.000, 6: 0.000, 8: 0.000, "mean": 0.020},
        6000: {1: 1.000, 2: 0.125, 4: 0.000, 6: 0.000, 8: 0.000, "mean": 0.141},
        8000: {1: 1.000, 2: 0.594, 4: 0.000, 6: 0.000, 8: 0.000, "mean": 0.203},
        10000: {1: 1.000, 2: 0.781, 4: 0.000, 6: 0.000, 8: 0.000, "mean": 0.246},
        12000: {1: 1.000, 2: 0.844, 4: 0.750, 6: 0.313, 8: 0.156, "mean": 0.527},
        14000: {1: 1.000, 2: 1.000, 4: 0.969, 6: 0.906, 8: 0.938, "mean": 0.926},
        16000: {1: 1.000, 2: 1.000, 4: 1.000, 6: 0.938, 8: 0.969, "mean": 0.949},
    }
    bad = []
    for step, cells in QUOTED.items():
        ev = evals[step]
        for k, q in cells.items():
            got = ev["mean"] if k == "mean" else ev["acc"][str(k)]
            if abs(got - q) > 5.1e-4:
                bad.append((step, k, got, q))
    check("every table cell matches the log", not bad, bad)
    check("eight interior evals at 2,000-step spacing", len(evals) == 8, len(evals))

    # 3. the final eval, and the arithmetic of the two ratios
    fin = final[0]
    accs = [fin["acc"][str(k)] for k in range(1, 9)]
    check("final per-digit row is 1.000 1.000 0.969 0.953 0.875 1.000 0.938 0.969",
          [round(v, 3) for v in accs] == [1.0, 1.0, 0.969, 0.953, 0.875, 1.0, 0.938, 0.969],
          accs)
    check("final mean is 0.963 as quoted", abs(fin["mean"] - 0.962890625) < 1e-9, fin["mean"])
    check("64 examples per digit count in the final eval",
          all(abs(v * 64 - round(v * 64)) < 1e-9 for v in accs), accs)
    check("the model started at 0.000 everywhere",
          all(v == 0.0 for v in fin["init"].values()), fin["init"])
    check("865,709 supervised answer bytes as quoted",
          fin["answer_bytes"] == 865709, fin["answer_bytes"])

    base = [r for r in rows("think_n8_none.jsonl") if r["stage"] == "final"][0]
    check("the short arm is 6,000 steps and 324,910 answer bytes",
          base["answer_bytes"] == 324910, base["answer_bytes"])
    check("its final mean is 0.133 as quoted", abs(base["mean"] - 0.1328125) < 1e-9, base["mean"])
    check("its two-digit cell is 0.047 and 0.016 at three",
          abs(base["acc"]["2"] - 0.046875) < 1e-9 and abs(base["acc"]["3"] - 0.015625) < 1e-9,
          base["acc"])
    ratio = fin["answer_bytes"] / base["answer_bytes"]
    check("the extra exposure is 2.66x as quoted", abs(ratio - 2.66) < 0.01, ratio)
    check("the run took 937.8 s as quoted",
          abs(fin["elapsed_s"] - 937.8) < 0.5, fin["elapsed_s"])

    wide = [r for r in rows("wide_rand.jsonl") if r["stage"] == "final"][0]
    cost = fin["elapsed_s"] / wide["elapsed_s"]
    check("the fixed-layout arm took 183 s as quoted",
          abs(wide["elapsed_s"] - 182.9) < 0.5, wide["elapsed_s"])
    check("5.1x the wall time as quoted", abs(cost - 5.1) < 0.05, cost)
    check("the fixed arm is exact where this one is 0.963",
          wide["mean_exact"] == 1.0 and fin["mean"] < 1.0, (wide["mean_exact"], fin["mean"]))

    # 4. the schedule: every logged lr is the cosine over the whole run, and the
    #    two rates the text quotes fall out of it
    worst = 0.0
    for step, r in train.items():
        want = 3e-4 * 0.5 * (1 + math.cos(math.pi * step / 16000))
        worst = max(worst, abs(r["lr"] - want))
    check("every logged rate is the 16,000-step cosine (so no early anneal)",
          worst < 1e-12, worst)
    lr12 = 3e-4 * 0.5 * (1 + math.cos(math.pi * 12000 / 16000))
    lr14 = 3e-4 * 0.5 * (1 + math.cos(math.pi * 14000 / 16000))
    check("the rate at 12,000 steps rounds to 4.4e-5", round(lr12 * 1e6, 1) == 43.9, lr12)
    check("the rate at 14,000 steps rounds to 1.1e-5", round(lr14 * 1e6, 1) == 11.4, lr14)
    check("the logged rates agree with those two figures",
          abs(train[12000]["lr"] - lr12) < 1e-12 and abs(train[14000]["lr"] - lr14) < 1e-12,
          (train[12000]["lr"], train[14000]["lr"]))
    check("the quoted losses at 12,000 and 14,000 are 0.330 and 0.089",
          abs(train[12000]["loss"] - 0.330) < 5.1e-4 and abs(train[14000]["loss"] - 0.089) < 5.1e-4,
          (train[12000]["loss"], train[14000]["loss"]))
    check("the rate reaches exactly zero at the last step",
          train[16000]["lr"] == 0.0, train[16000]["lr"])
    check("the rate is already below 1e-4 at 10,000 steps",
          train[10000]["lr"] < 1e-4, train[10000]["lr"])

    # 5. the shape the section claims: seven tenths of the gain after 10,000
    gain_after = (fin["mean"] - evals[10000]["mean"]) / fin["mean"]
    check("seven tenths of the final mean arrives after step 10,000",
          gain_after > 0.7, gain_after)
    check("the mean rises monotonically over the curve",
          all(evals[a]["mean"] <= evals[b]["mean"] + 1e-12
              for a, b in zip(sorted(QUOTED), sorted(QUOTED)[1:])))

    print()
    if FAILED:
        print("%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
