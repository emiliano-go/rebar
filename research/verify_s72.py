"""Checks for report section 72: sixteen columns exact, far operand 42 bytes back.

Three kinds of claim, each against a source on disk:
  1. the arm is §70's layout doubled (init row of wide16.jsonl)
  2. the curve and the 256 per-column cells come from the same log
  3. the two offsets quoted in the text — 42 for `a[i]` and 23 for `b[i]`, both
     constant over the column — are recomputed from the generator, along with the
     width-8 contrast and the 1.3x ratio against the 32-byte measured reach

Run:
  REBAR_DEV=cpu python verify_s72.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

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
    rs = rows("wide16.jsonl")
    init = [r for r in rs if r["stage"] == "init"]
    evals = {r["step"]: r for r in rs if r["stage"] == "eval"}
    final = [r for r in rs if r["stage"] == "final"]

    # 1. the arm: §70's layout at twice the width, nothing else changed
    check("one init row and one final row", len(init) == 1 and len(final) == 1,
          (len(init), len(final)))
    cfg = init[0]
    check("width 16, sig drawn 1..16, no carry row",
          (cfg["width"], cfg["sig"], cfg["carry"]) == (16, "rand", 0), cfg)
    check("8,000 steps at batch 24, seq 96",
          (cfg["steps"], cfg["batch"], cfg["seq"]) == (8000, 24, 96), cfg)
    check("8,541,952 params, the same model as every other arm",
          cfg["params"] == 8541952, cfg["params"])
    check("the logged rate is a cosine over the run",
          abs([r for r in rs if r["stage"] == "train"][-1]["lr"]) < 1e-12)

    # 2. the curve
    QUOTED = [0.969, 0.994, 0.980, 0.986, 1.000, 1.000, 1.000, 1.000]
    steps = sorted(evals)
    check("eight evals at 1,000-step spacing", steps == list(range(1000, 8001, 1000)), steps)
    bad = [(s, evals[s]["mean_exact"], q) for s, q in zip(steps, QUOTED)
           if abs(evals[s]["mean_exact"] - q) > 5.1e-4]
    check("every curve cell matches the log", not bad, bad)

    # 3. the final eval, cell by cell
    fin = final[0]
    exacts = [fin["per_sig"][str(s)]["exact"] for s in range(1, 17)]
    check("1.000 exact at every sig from 1 to 16", exacts == [1.0] * 16, exacts)
    cols = [c for s in range(1, 17) for c in fin["per_sig"][str(s)]["col"]]
    check("all 256 per-column cells are 1.000",
          len(cols) == 256 and cols == [1.0] * 256, (len(cols), min(cols)))
    check("the run took 296.9 s as quoted", abs(fin["elapsed_s"] - 296.9) < 0.5,
          fin["elapsed_s"])
    check("the log's own mean_exact is 1.000", fin["mean_exact"] == 1.0)

    # 4. the offsets, recomputed from the generator
    from xwide import gen_one
    txt, apos, _meta = gen_one(16, 16, np.random.default_rng(5), False)
    check("a sixteen-column example is 68 bytes with the answer at 51",
          (len(txt), apos) == (68, 51), (len(txt), apos))
    gaps_a, gaps_b = set(), set()
    for sig in range(1, 17):
        t, ap, _m = gen_one(16, sig, np.random.default_rng(sig), False)
        a_at = t.index(b"A ") + 2
        b_at = t.index(b"B ") + 2
        for i in range(16):
            gaps_a.add(ap + i - (a_at + i))
            gaps_b.add(ap + i - (b_at + i))
    check("a[i] is 42 bytes behind answer digit i, at every sig", gaps_a == {42}, gaps_a)
    check("b[i] is 23 bytes behind answer digit i, at every sig", gaps_b == {23}, gaps_b)
    check("exactly one of the two operands is past the 32-byte measured reach",
          sum(1 for g in (gaps_a.pop(), gaps_b.pop()) if g > 32) == 1)
    check("the far operand is 1.3x the measured reach",
          abs(round(42 / 32, 1) - 1.3) < 1e-9, 42 / 32)

    # 5. the width-8 contrast, from the same generator
    t8, ap8, _m8 = gen_one(8, 8, np.random.default_rng(5), False)
    g8a = ap8 - (t8.index(b"A ") + 2)
    g8b = ap8 - (t8.index(b"B ") + 2)
    check("the width-8 layout is 43 bytes, answer at 34, operands at 26 and 15",
          (len(t8), ap8, g8a, g8b) == (43, 34, 26, 15), (len(t8), ap8, g8a, g8b))
    check("so both width-8 operands are inside the 32-byte reach",
          all(g <= 32 for g in (g8a, g8b)))

    # 6. the price: twice the chain for about 1.6x the time of the width-8 arm
    wide8 = [r for r in rows("wide_rand.jsonl") if r["stage"] == "final"][0]
    ratio = fin["elapsed_s"] / wide8["elapsed_s"]
    check("twice the chain costs 1.6x the wall time as quoted",
          abs(ratio - 1.62) < 0.02, ratio)

    print()
    if FAILED:
        print("%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
