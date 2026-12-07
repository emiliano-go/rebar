"""Checks for the recall-training experiment.

  C1 harness   the rig can learn a trivial version (proof the null result is not a bug)
  C2 learning  4-key recall is actually learned by plain CE
  C3 contrast  the repetition+answer-only intervention is measured against plain CE, not assumed
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np, torch
from arch_rope import Net

DEV = "cpu"
fails = 0
def check(name, ok, detail=""):
    global fails
    if not ok: fails += 1
    print("%-12s %-56s %s" % (name, detail, "ok" if ok else "FAIL"), flush=True)

res = json.load(open(os.path.join(HERE, "recall_training.json")))
plain, rep = res["plain"], res["repeat_weighted"]

check("C1 harness", plain > 0.50,
      "plain CE learns 4-key recall at %.2f - the rig is not broken" % plain)
check("C2 learning", plain >= 0.90, "in-context copying reached %.2f" % plain)
check("C3 contrast", abs(plain - rep) > 0.05,
      "plain %.2f vs repeat+answer-only %.2f (delta %+.2f)" % (plain, rep, rep - plain))
print("\n3 checks, %d failed" % fails, flush=True)
raise SystemExit(1 if fails else 0)
