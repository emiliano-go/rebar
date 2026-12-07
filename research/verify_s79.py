"""Verifier for §79: the carry row is read at 39 bytes, and destroying it proves it.

The claim is not "the arm scored 1.000" — that number is compatible with a model
that recomputes the sum from the operands. The claim is that the intermediate
state is read, and the checks below are built around the three things that
distinguish it: the checkpoint reproduces the answer under the true row, it
collapses when the row is destroyed rather than merely contradictory, and the
model's output under a contradiction is not a clean choice between the two
answers. The layout checks matter because the section withdraws a reach
prediction the corpus used to assert, so the constant distance has to be
measured, not quoted.

    python verify_s79.py
"""
from __future__ import annotations

import json
import subprocess
import sys

R = "/data/ornith-byte/runs"
HERE = "/home/eclipse/Documents/GitHub/rebar"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        fails.append(name)


def load(arm):
    recs = [json.loads(l) for l in open(f"{R}/{arm}.jsonl") if l.strip()]
    init = [r for r in recs if r.get("stage") == "init"][-1]
    fin = [r for r in recs if r.get("stage") == "final"][-1]
    ev = [(r["step"], r["exact"]) for r in recs if r.get("stage") == "eval"]
    return init, fin, ev


print("--- the arm as recorded ---")
i, f, ev = load("car32_given")
check("width 32", f["width"] == 32, str(f["width"]))
check("mode given", f["mode"] == "given", str(f["mode"]))
check("measured from scratch: init exact 0.0", f["init"] == 0.0, str(f["init"]))
check("final exact 1.0", f["exact"] == 1.0, str(f["exact"]))
check("every one of the 32 columns at 1.0",
      len(f["col"]) == 32 and set(f["col"]) == {1.0}, str(set(f["col"])))
check("8,541,952 params", f["params"] == 8541952, str(f["params"]))
check("4,096,000 supervised bytes", f["supervised_bytes"] == 4096000,
      str(f["supervised_bytes"]))
check("385.3 s wall", f["elapsed_s"] == 385.3, str(f["elapsed_s"]))
check("the trajectory quoted in the section",
      [s for s, _ in ev] == [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
      and [e for _, e in ev] == [0.21875, 0.75, 0.84375, 0.9375, 0.96875, 1.0, 1.0, 1.0],
      str([e for _, e in ev]))
check("the flip arm scored 0.0 on 64 examples",
      f["flip"]["exact"] == 0.0 and f["flip"]["n"] == 64,
      "%s n=%s" % (f["flip"]["exact"], f["flip"]["n"]))
check("the flip's weakest column is the farthest one at 0.0156",
      f["flip"]["col"][0] == 0.0156, str(f["flip"]["col"][0]))

print("--- the probe, from its saved output ---")
p = json.load(open(f"{HERE}/probe_carry32.json"))
check("128 examples, width 32", p["n"] == 128 and p["width"] == 32,
      "%s x %s" % (p["n"], p["width"]))
check("four rows scored", set(p["conds"]) == {"true", "flip", "zero", "noise"},
      str(sorted(p["conds"])))
c = p["conds"]
check("true row: every column is the true answer",
      c["true"]["frac_total"].get("res") == 1.0 and c["true"]["exact_res"] == 1.0)
check("noise row: correctness collapses to 0.138",
      c["noise"]["frac_total"].get("res") == 0.1382, str(c["noise"]["frac_total"].get("res")))
check("that collapse is near the 0.1 a random digit scores",
      0.05 < c["noise"]["frac_total"]["res"] < 0.20, str(c["noise"]["frac_total"]["res"]))
check("noise row: no example is right",
      c["noise"]["exact_res"] == 0.0, str(c["noise"]["exact_res"]))
check("inverted row: 0.255 follow the corruption",
      c["flip"]["frac_total"].get("row") == 0.2546, str(c["flip"]["frac_total"].get("row")))
check("inverted row: 0.123 still give the true answer",
      c["flip"]["frac_total"].get("res") == 0.1226, str(c["flip"]["frac_total"].get("res")))
check("inverted row: 0.622 are neither, so the flip is not a clean choice",
      c["flip"]["frac_total"].get("other") == 0.6228, str(c["flip"]["frac_total"].get("other")))
check("the offsets concentrate at -1 and -2",
      c["flip"]["offsets"]["9"] == 0.3655 and c["flip"]["offsets"]["8"] == 0.1296,
      "9:%s 8:%s" % (c["flip"]["offsets"]["9"], c["flip"]["offsets"]["8"]))
check("the zeros row lands between the other two",
      c["zero"]["frac_total"].get("res") == 0.2517, str(c["zero"]["frac_total"].get("res")))
check("no condition but the true row is exact on a single example",
      all(c[k]["exact_res"] == 0.0 for k in ("flip", "zero", "noise")))

print("--- the layout, measured rather than quoted ---")
sys.path.insert(0, HERE)
import importlib
import os
os.environ.setdefault("REBAR_DEV", "cpu")
xc = importlib.import_module("xcarry")
for width, want in ((4, 11), (16, 23), (32, 39)):
    txt, apos, _plen, meta = xc.render([1] * width, [2] * width, "given")
    row = meta["row"]
    check("width %d: the carry-to-answer distance is a constant %d"
          % (width, want), apos - row == want, str(apos - row))
    check("width %d: carry_gaps agrees with the measured constant" % width,
          xc.carry_gaps(width) == [want] * width, str(xc.carry_gaps(width)[:3]))
    check("width %d: it never decrements" % width,
          len(set(xc.carry_gaps(width))) == 1, str(xc.carry_gaps(width)[:3]))
out = subprocess.run([sys.executable, f"{HERE}/xcarry.py", "--check", "--width", "32"],
                     capture_output=True, text=True, env={**os.environ, "REBAR_DEV": "cpu"})
check("the layout checks still pass after the fix",
      "layout invariants ok" in out.stdout and "FAIL" not in out.stdout,
      out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-200:])
n_ok = sum(1 for l in out.stdout.splitlines() if l.startswith("ok"))
check("the section's invariant count is the real one", n_ok == 89, str(n_ok))

print("--- xreport reads the arm's schema ---")
rep = subprocess.run([sys.executable, f"{HERE}/xreport.py", "car32_given"],
                     capture_output=True, text=True)
row = [l for l in rep.stdout.splitlines() if l.startswith("| car32_given")]
check("one row, with mode width exact flip and elapsed",
      len(row) == 1
      and "given" in row[0] and " 32 " in row[0] and "1.0000" in row[0]
      and "0.0000" in row[0] and "385.3" in row[0],
      row[0] if row else rep.stdout[:120])

print("--- the prose says what the data says ---")
txt = open(REPORT).read()
for s in ("### 79. The carry row is read across 39 bytes",
          "0.219 at step 1,000, 0.750 at 2,000, 0.938 at 4,000, and 1.000 from step 6,000 on",
          "per-column correctness falls from 1.000 to 0.138",
          "produces the corrupted implication on 25.5 % of columns",
          "the true answer on 12.3 %, and neither on 62.2 %",
          "concentrate at −1 (36.6 %) and −2 (13.0 %)",
          "the first carry digit is at byte 79 and the first answer digit at 118",
          "89 invariants pass",
          "The logged `gaps` array in `car32_given.jsonl` is the old vector"):
    check("report contains: %s" % s[:52], s in txt)
check("the section withdraws the per-column reach prediction",
      "was never testable" in txt and "Widths carry the reach question" in txt)
check("G66 records that the flip is not the falsifier it was meant to be",
      "the **flip test alone is not the falsifier it was meant to be**" in txt.lower()
      or "flip test alone is not the falsifier" in txt)

print()
if fails:
    print("%d FAILURES" % len(fails))
    sys.exit(1)
print("verify_s79: all checks pass")
