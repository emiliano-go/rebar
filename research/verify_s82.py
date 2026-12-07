"""Verifier for §82: the 2,048-position wall is not the distance distribution.

The section quotes three arms and one arithmetic. Every cell is read back from
the per-arm jsonl rather than from the driver logs, because the drivers
interleave under a non-FIFO lock and reading them is how a false result nearly
got into this report once already. The three claims that would make the section
wrong are checked explicitly:

  * the "last six readings" of `ctx2048_r1400` average 3.1694 and sit 0.0887
    under `ln 26` -- i.e. the arm does learn something, and §82 must say so;
  * the final eval is 0.0439 per byte, which is 1.14x the 1/26 chance rate, with
    `exact = 0.000` at all eight distances;
  * `ctx_far` reaches 1.000 at 704 bytes, so the contrast is between a solved
    arm and a chance arm and not between two budget effects.

    REBAR_DEV=cpu python verify_s82.py
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = "/home/eclipse/Documents/GitHub/rebar"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
RUNS = "/data/ornith-byte/runs"
fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        fails.append(name)


def recs(arm):
    out = []
    with open(f"{RUNS}/{arm}.jsonl") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def train_at(rs, step):
    for r in rs:
        if r.get("stage") == "train" and r.get("step") == step:
            return r["loss"]
    return None


def eval_acc(rs, step):
    for r in rs:
        if r.get("stage") == "eval" and r.get("step") == step:
            return r["acc"]
    return None


def final(rs):
    for r in rs:
        if r.get("stage") == "final":
            return r
    return None


r1400 = recs("ctx2048_r1400")
seq128 = recs("ctx_seq128")
far = recs("ctx_far")

# -- the init records: the arms differ in the way the table says --------------
i1 = r1400[0]
check("r1400 init seq 2048 / batch 4 / dmax 1400",
      (i1["seq"], i1["batch"], i1["dmax"]) == (2048, 4, 1400), str(i1)[:90])
i2 = seq128[0]
check("seq128 init seq 2048 / batch 4 / dmax 1900",
      (i2["seq"], i2["batch"], i2["dmax"]) == (2048, 4, 1900), str(i2)[:90])
i3 = far[0]
check("ctx_far init seq 768 / batch 16 / dmax 704",
      (i3["seq"], i3["batch"], i3["dmax"]) == (768, 16, 704), str(i3)[:90])

# -- the table ---------------------------------------------------------------
cells = [
    ("ctx_seq128 @1500", train_at(seq128, 1500), 3.2873),
    ("ctx_seq128 @3000", train_at(seq128, 3000), 3.2786),
    ("ctx_seq128 @3800", train_at(seq128, 3800), 3.2700),
    ("ctx_seq128 @8200", train_at(seq128, 8200), 3.2083),
    ("ctx2048_r1400 @1500", train_at(r1400, 1500), 3.2925),
    ("ctx2048_r1400 @3000", train_at(r1400, 3000), 3.2598),
    ("ctx2048_r1400 @3800", train_at(r1400, 3800), 3.2471),
    ("ctx2048_r1400 @8200", train_at(r1400, 8200), 3.2233),
    ("ctx_far @1500", train_at(far, 1500), 0.7944),
    ("ctx_far @3000", train_at(far, 3000), 0.0842),
    ("ctx_far @3800", train_at(far, 3800), 0.0077),
    ("ctx_far @6000", train_at(far, 6000), 0.0015),
]
for name, got, want in cells:
    check(name, got is not None and abs(got - want) < 5e-4, "got %s want %s" % (got, want))

# -- the drift below ln 26 ---------------------------------------------------
drift_steps = (4700, 4900, 5500, 6100, 6400, 6900)
drift_want = (3.1630, 3.2002, 3.1422, 3.1438, 3.1881, 3.1789)
drift = [train_at(r1400, s) for s in drift_steps]
check("the six drift readings are present and match",
      all(g is not None and abs(g - w) < 5e-4 for g, w in zip(drift, drift_want)),
      str(drift))
mean6 = sum(drift) / 6
check("their mean is 3.1694 +- 5e-4", abs(mean6 - 3.1694) < 5e-4, "%.4f" % mean6)
ln26 = math.log(26)
check("ln 26 is 3.2581", abs(ln26 - 3.2581) < 5e-5, "%.4f" % ln26)
check("the drift is 0.0887 nats under it",
      abs((ln26 - mean6) - 0.0887) < 5e-4, "%.4f" % (ln26 - mean6))
# 32 supervised bytes per step: one byte at 0.5 confidence moves the mean by
# ln(2)/32
check("one confident byte moves a 32-byte step mean by 0.0216",
      abs(math.log(2) / 32 - 0.0216) < 1e-4, "%.4f" % (math.log(2) / 32))

# -- the final evals ---------------------------------------------------------
f1, f2, f3 = final(r1400), final(seq128), final(far)
check("r1400 has a final record", f1 is not None)
check("r1400 exact = 0.000 at all eight distances",
      all(f1["acc"][str(d)] == 0.0 for d in (32, 96, 192, 384, 704, 1024, 1536, 1900)),
      str({k: v for k, v in f1["acc"].items() if not k.startswith("byte_")}))
m1400 = sum(v for k, v in f1["acc"].items() if k.startswith("byte_")) / 8
check("r1400 final per-byte mean is 0.0439 +- 5e-4", abs(m1400 - 0.0439) < 5e-4,
      "%.4f" % m1400)
chance = 1 / 26
check("that is 1.14x chance 1/26", abs(m1400 / chance - 1.14) < 0.01,
      "%.2fx" % (m1400 / chance))
check("r1400 final params 8541952", f1["params"] == 8541952, str(f1["params"]))
m128 = sum(v for k, v in f2["acc"].items() if k.startswith("byte_")) / 8
check("seq128 final per-byte mean is 0.0742 +- 5e-4", abs(m128 - 0.0742) < 5e-4,
      "%.4f" % m128)
check("seq128 is 1.9x chance", abs(m128 / chance - 1.9) < 0.05, "%.2fx" % (m128 / chance))
check("ctx_far is exact 1.000 at 32/96/192/384/704",
      all(f3["acc"][str(d)] == 1.0 for d in (32, 96, 192, 384, 704)),
      str({d: f3["acc"][str(d)] for d in (32, 96, 192, 384, 704)}))
check("ctx_far final per-byte 1.000 at 704", f3["acc"]["byte_704"] == 1.0)
# the factor the text quotes: ctx_far's distance to ln 26 against r1400's
check("ctx_far ends 2172x below chance: by a factor of 2,000",
      abs(ln26 / 0.0015 - 2172) < 5, "%.0f" % (ln26 / 0.0015))

# -- the report says what the data says --------------------------------------
low = open(REPORT).read().lower()
for s in ("### 82. the 2,048-position wall is not the distance distribution",
          "both arms hang at chance entropy for the whole budget",
          "average 3.1694",
          "0.0887 nats under",
          "1.14× chance",
          "0.0439",
          "3.2233 (step 8,200)",
          "within 1.2× of chance per byte"):
    check("report contains: %s" % s[:52], s in low)
check("report no longer claims chance from the first eval to the last",
      "sit on chance entropy from the first eval to the last" not in low)

print()
if fails:
    print("%d FAILURES" % len(fails))
    sys.exit(1)
print("verify_s82: all checks pass")
