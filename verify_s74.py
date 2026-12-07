"""Assert section 74: the copy arm against the latent arm at equal bytes.

Reads the three run logs, takes the last run in each (runs.py splits runs at
`init`, and think_n8_none has an earlier run in the same file), and compares
against the numbers the section prints.

Run:  python verify_s74.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = Path("/data/ornith-byte/runs")
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAIL.append(name)


def last_run(name):
    rows, cur = [], []
    for line in open(RUNS / f"{name}.jsonl"):
        rec = json.loads(line)
        if rec.get("stage") == "init" and cur:
            rows.append(cur)
            cur = []
        cur.append(rec)
    if cur:
        rows.append(cur)
    return rows[-1]


none, latent, full = (last_run(n) for n in
                      ("think_n8_none", "think_n8_long", "think_n8_full_long"))


def final(run):
    return [r for r in run if r.get("stage") == "final"][-1]


def evals(run):
    return [(r["step"], r["mean"]) for r in run
            if r.get("stage") == "eval" and "mean" in r]


cf, cl, cn = final(full), final(latent), final(none)
check("the copy arm finishes at 1.000 with every width exact",
      cf["mean"] == 1.0 and all(v == 1.0 for v in cf["acc"].values()), str(cf["acc"]))
check("the copy arm is at 0.957 by its first eval, step 2,000",
      evals(full)[0] == (2000, 0.95703125), str(evals(full)[0]))
check("the copy arm holds 1.000 from step 4,000 onward",
      all(m == 1.0 for s, m in evals(full) if s >= 4000))
check("the latent arm needs step 12,000 to pass 0.5",
      [s for s, m in evals(latent) if m >= 0.5][0] == 12000, str(evals(latent)))
check("the latent arm is at 0.203 at step 8,000",
      dict(evals(latent))[8000] == 0.203125)
check("the latent arm finishes at 0.963 with five widths short of exact",
      cl["mean"] == 0.962890625 and cl["acc"]["5"] == 0.875
      and sum(1 for v in cl["acc"].values() if v < 1.0) == 5, str(cl["acc"]))
check("the two long arms saw the same number of answer bytes",
      cf["answer_bytes"] == cl["answer_bytes"] == 865709,
      f'{cf["answer_bytes"]} vs {cl["answer_bytes"]}')
check("and the same wall clock, within 1%",
      abs(cf["elapsed_s"] - cl["elapsed_s"]) / cl["elapsed_s"] < 0.01,
      f'{cf["elapsed_s"]} s vs {cl["elapsed_s"]} s')
check("only the prompt differs: scratch full against none",
      cf["scratch"] == "full" and cl["scratch"] == "none")
check("the short arm stays at 0.133 with its budget of 324,910 bytes",
      cn["mean"] == 0.1328125 and cn["answer_bytes"] == 324910, str(cn["mean"]))
check("the short arm solves one digit and nothing from four up",
      cn["acc"]["1"] == 1.0 and cn["acc"]["4"] == 0.0 and cn["acc"]["8"] == 0.0)

print()
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all checks passed")
