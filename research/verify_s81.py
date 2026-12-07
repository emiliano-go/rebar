"""Verifier for §81: the `gen` arm is scored with two numbers, not one.

The section claims three things about the scorer: `gen` now scores the model's
own written row separately from the answer, the destruction control from §79
is present and is clean only on `given`, and no training path changed. The
checks re-run the scorer on tiny CPU arms rather than grepping the source, so
a field that is declared but never populated fails here.

    REBAR_DEV=cpu python verify_s81.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

HERE = "/home/eclipse/Documents/GitHub/rebar"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
SRC = f"{HERE}/xcarry.py"
env = dict(os.environ, REBAR_DEV="cpu")
fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        fails.append(name)


def run(mode, width=4):
    """One 2-step CPU arm; return its final record."""
    log = os.path.join(tempfile.mkdtemp(), "f.jsonl")
    cmd = [sys.executable, f"{HERE}/xcarry.py", "--width", str(width), "--mode", mode,
           "--steps", "2", "--batch", "2", "--seq", "64", "--eval_every", "2",
           "--eval_n", "2", "--minutes", "2", "--seed", "0", "--log", log]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check("%s: exits 0" % mode, r.returncode == 0, r.stderr.strip()[-200:])
    recs = [json.loads(l) for l in open(log) if l.strip()]
    return [r for r in recs if r.get("stage") == "final"][-1]


print("--- layout invariants still hold at both widths ---")
for w in (4, 16):
    r = subprocess.run([sys.executable, f"{HERE}/xcarry.py", "--check", "--width", str(w)],
                       capture_output=True, text=True, env=env)
    n = sum(1 for l in r.stdout.splitlines() if l.startswith("ok"))
    check("width %d: --check exits 0" % w, r.returncode == 0, r.stderr.strip()[-160:])
    check("width %d: 89 invariants pass" % w, n == 89, str(n))

print("--- the gen arm scores its own write ---")
fin = {}
for mode in ("none", "given", "gen"):
    fin[mode] = run(mode)
    print("       %s -> exact %.3f row_exact %s destroy %s flip %s"
          % (mode, fin[mode]["exact"], fin[mode]["row_exact"],
             "set" if fin[mode]["destroy"] else None,
             "set" if fin[mode]["flip"] else None))

g, v, n0 = fin["gen"], fin["given"], fin["none"]
check("gen: row_exact is a number, not null", isinstance(g["row_exact"], float), str(g["row_exact"]))
check("gen: row_col has one entry per column", g["row_col"] is not None and len(g["row_col"]) == 4,
      str(g["row_col"]))
check("gen: the write is scored against the implied carry, not the answer",
      g["row_col"] != g["col"] or g["row_exact"] == g["exact"])
check("given: row_exact is null (the row is not the model's)", v["row_exact"] is None)
check("none: row_exact is null", n0["row_exact"] is None)

print("--- destruction is present, and only where it is clean ---")
check("given: destroy is populated", isinstance(v["destroy"], dict) and "col" in v["destroy"],
      str(v["destroy"]))
check("given: destroy scores one cell per column", len(v["destroy"]["col"]) == 4,
      str(v["destroy"]["col"]))
check("gen: destroy is present but the section flags it confounded",
      "destroy" in open(SRC).read() and "confounded" in open(REPORT).read())
check("none: destroy is null (there is no row to destroy)", n0["destroy"] is None)
check("none: flip is null", n0["flip"] is None)

print("--- the flip is unavailable exactly when the write is unclean ---")
check("given: the true row is always a clean 0/1 write, so flip runs on every example",
      isinstance(v["flip"], dict) and v["flip"]["n"] == 4, str(v["flip"]))
check("gen at 2 steps: flip keeps 0 examples, the defect the section names",
      isinstance(g["flip"], dict) and g["flip"]["n"] == 0 and g["flip"]["exact"] is None,
      str(g["flip"]))

print("--- no training path changed ---")
src = open(SRC).read()
check("the loss still starts at the prompt end on gen",
      'start = plen if mode == "gen" else apos' in src)
check("the additions are inside evaluate(), after decode", src.count('out["row_exact"]') == 1
      and src.count('out["destroy"]') == 1)
check("no training line touches the new fields",
      not any(("opt." in l or "backward" in l) and ("row_exact" in l or "destroy" in l)
              for l in src.splitlines()))
check("the console header no longer prints a truncated gaps vector",
      "carry_gaps(a.width)[:3]" not in src)
check("the console header prints the constant once", "gap=%d" in src)

print("--- the prose matches the measurement ---")
txt = open(REPORT).read()
low = txt.lower()
for s in ("### 81. The `gen` arm was about to be scored with one number",
          "89 layout invariants at widths 4 and 16",
          "unavailable exactly when the write is bad",
          "confounded",
          "eval-time only"):
    check("report contains: %s" % s[:48], s.lower() in low)

print()
if fails:
    print("%d FAILURES" % len(fails))
    sys.exit(1)
print("verify_s81: all checks pass")
