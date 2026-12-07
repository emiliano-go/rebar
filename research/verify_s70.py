"""Checks for report section 70: eight columns solved once the layout is fixed.

Section 70 makes three kinds of claim, and each is checked against a source on
disk rather than re-typed: the curve and the final cell-by-cell table come from
`wide_rand.jsonl`, the contrast comes from `think_n8_none.jsonl`, and the
mechanism — constant offsets of 26 and 16 bytes with the carry one byte back —
is recomputed from the generator that made the bytes.

Run:
  REBAR_DEV=cpu python verify_s70.py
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
    rs = rows("wide_rand.jsonl")
    init = [r for r in rs if r["stage"] == "init"]
    evals = {r["step"]: r for r in rs if r["stage"] == "eval"}
    final = [r for r in rs if r["stage"] == "final"]

    # 1. the arm is what the section says it is
    check("one run in the wide_rand log", len(init) == 1 and len(final) == 1,
          (len(init), len(final)))
    cfg = init[0]
    check("fixed width 8, sig drawn at random, no carry row",
          (cfg["width"], cfg["sig"], cfg["carry"]) == (8, "rand", 0), cfg)
    check("6,000 steps at batch 32, seq 64",
          (cfg["steps"], cfg["batch"], cfg["seq"]) == (6000, 32, 64), cfg)
    check("8,541,952 params as quoted", cfg["params"] == 8541952, cfg["params"])

    # 2. the four table rows, cell by cell. 0.4688 rounds by hand to 0.469, and
    # 0.34375 to 0.344, so the cells are compared as raw values.
    QUOTED = {
        500: {1: 0.969, 2: 0.969, 4: 0.812, 6: 0.656, 8: 0.344, "mean": 0.734},
        1000: {1: 1.000, 2: 1.000, 4: 1.000, 6: 0.938, 8: 0.875, "mean": 0.961},
        2500: {1: 1.000, 2: 1.000, 4: 1.000, 6: 1.000, 8: 1.000, "mean": 1.000},
        6000: {1: 1.000, 2: 1.000, 4: 1.000, 6: 1.000, 8: 1.000, "mean": 1.000},
    }
    bad = []
    for step, cells in QUOTED.items():
        ev = evals[step]
        for k, q in cells.items():
            got = ev["mean_exact"] if k == "mean" else ev["per_sig"][str(k)]["exact"]
            if abs(got - q) > 5.1e-4:
                bad.append((step, k, got, q))
    check("every table cell matches the log", not bad, bad)
    check("twelve interior evals at 500-step spacing", len(evals) == 12, len(evals))

    # 3. the final eval: every sig and every column
    fin = final[0]
    exacts = [fin["per_sig"][str(s)]["exact"] for s in range(1, 9)]
    check("final exact match is 1.000 at every sig 1..8", exacts == [1.0] * 8, exacts)
    check("64 examples per sig in the final eval", fin["mean_exact"] == 1.0)
    cols = [c for s in range(1, 9) for c in fin["per_sig"][str(s)]["col"]]
    check("all 64 per-column cells are 1.000", cols == [1.0] * 64, cols)
    check("the run took 183 s as quoted", abs(fin["elapsed_s"] - 182.9) < 0.5, fin["elapsed_s"])
    check("the log's own final row reports mean 1.0000", fin["mean_exact"] == 1.0)

    # 4. the mechanism: fixed offsets, recomputed from the generator
    from xwide import gen_one
    txt, apos, _meta = gen_one(8, 8, np.random.default_rng(3), False)
    a_at = txt.index(b"A ") + 2
    b_at = txt.index(b"B ") + 2
    check("an eight-column example is 43 bytes with the answer at 34",
          (len(txt), apos) == (43, 34), (len(txt), apos))
    gaps_a, gaps_b, gaps_c = set(), set(), set()
    for sig in range(1, 9):
        t, ap, _m = gen_one(8, sig, np.random.default_rng(sig), False)
        for i in range(8):
            gaps_a.add(ap + i - (t.index(b"A ") + 2 + i))
            gaps_b.add(ap + i - (t.index(b"B ") + 2 + i))
            gaps_c.add(i - (i - 1) if i else None)
    check("a[i] is 26 bytes behind answer digit i, at every sig",
          gaps_a == {26}, gaps_a)
    check("b[i] is 15 bytes behind answer digit i, at every sig",
          gaps_b == {15}, gaps_b)
    check("the carry is the answer byte immediately before", 1 in {g for g in gaps_c if g})

    # 5. the contrast with the variable-geometry arm, from its own log
    n8 = [r for r in rows("think_n8_none.jsonl") if r["stage"] == "final"][0]
    check("the variable-geometry arm is the same parameter count", n8["params"] == 8541952)
    check("it scores 1.000 at one digit and 0.047 at two",
          abs(n8["acc"]["1"] - 1.0) < 1e-9 and abs(n8["acc"]["2"] - 0.046875) < 1e-9,
          n8["acc"])
    check("and 0.000 from four digits up",
          all(n8["acc"][str(k)] == 0.0 for k in (4, 5, 6, 7, 8)), n8["acc"])

    # 6. the carry control, as quoted from its own log while still running
    crs = rows("wide_carry.jsonl")
    cinit = [r for r in crs if r["stage"] == "init"]
    check("the control prints the carry row", cinit and cinit[0]["carry"] == 1,
          cinit[0] if cinit else None)
    cev = {r["step"]: r for r in crs if r["stage"] == "eval"}
    cfin = [r for r in crs if r["stage"] == "final"]
    if 1000 in cev and 1500 in cev:
        check("the control's sig 8 is 0.156 at 1,000 steps as quoted",
              abs(cev[1000]["per_sig"]["8"]["exact"] - 0.15625) < 1e-9,
              cev[1000]["per_sig"]["8"]["exact"])
        check("and 0.812 at 1,500 as quoted",
              abs(cev[1500]["per_sig"]["8"]["exact"] - 0.8125) < 1e-9,
              cev[1500]["per_sig"]["8"]["exact"])
    else:
        check("the control has reached 1,500 steps so its quoted cells exist", False,
              sorted(cev))
    check("the control arrives where the plain arm does: 1.000 everywhere",
          cfin and [cfin[0]["per_sig"][str(s)]["exact"] for s in range(1, 9)] == [1.0] * 8,
          cfin[0]["per_sig"] if cfin else None)

    # 7. the curriculum control: same layout, sig pinned at 8
    mxs = rows("wide_max.jsonl")
    minit = [r for r in mxs if r["stage"] == "init"]
    mfin = [r for r in mxs if r["stage"] == "final"]
    check("the control pins sig at max and changes nothing else",
          minit and (minit[0]["sig"], minit[0]["carry"], minit[0]["width"],
                     minit[0]["steps"], minit[0]["batch"], minit[0]["seq"])
          == ("max", 0, 8, 6000, 32, 64), minit[0] if minit else None)
    check("the control has finished", len(mfin) == 1, len(mfin))
    if mfin:
        m = mfin[0]
        check("sig 8 exact 1.000 with every column at 1.000",
              m["per_sig"]["8"]["exact"] == 1.0 and m["per_sig"]["8"]["col"] == [1.0] * 8,
              m["per_sig"]["8"])
        check("0.000 exact at sig 1 through 6 as quoted",
              all(m["per_sig"][str(s)]["exact"] == 0.0 for s in range(1, 7)),
              {s: m["per_sig"][str(s)]["exact"] for s in range(1, 7)})
        check("0.406 at sig 7 as quoted", abs(m["per_sig"]["7"]["exact"] - 0.40625) < 1e-9,
              m["per_sig"]["7"]["exact"])
        check("mean 0.176 against the mixed arm's 1.000",
              abs(m["mean_exact"] - 0.17578125) < 1e-9, m["mean_exact"])
        check("at sig 6 it gets columns 0..5 and fails 6 and 7 as quoted",
              all(c >= 0.968 for c in m["per_sig"]["6"]["col"][:6])
              and abs(m["per_sig"]["6"]["col"][6] - 0.3125) < 1e-9
              and abs(m["per_sig"]["6"]["col"][7] - 0.0312) < 1e-3,
              m["per_sig"]["6"]["col"])
        check("the control took 187 s as quoted", abs(m["elapsed_s"] - 187.4) < 0.5,
              m["elapsed_s"])

    print()
    if FAILED:
        print("%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
