"""Verifier for §80: an eight-times wider carried buffer moves nothing.

The claim is a null on one variable, so the checks are: the two arms differ in
that variable and nothing else, neither arm has any cell above zero, and the one
difference that does exist (step count under the same wall cap) is recorded
rather than hidden. A section that compared two arms differing in two flags
would fail here.

    python verify_s80.py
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
    train = [r for r in recs if r.get("stage") == "train"]
    return init, fin, train


a, af, at = load("ctx_seq128")
b, bf, bt = load("ctx_seq1024")

print("--- one variable, by construction ---")
diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
check("the two arms differ in exactly one recorded field", diff == {"win_kv"}, str(sorted(diff)))
check("that field is the carried buffer: 128 against 1,024",
      (a["win_kv"], b["win_kv"]) == (128, 1024), "%s %s" % (a["win_kv"], b["win_kv"]))
for k in ("seq", "window", "dmax", "steps", "batch", "anchor", "seed"):
    if k in a or k in b:
        check("same %s" % k, a.get(k) == b.get(k), "%s %s" % (a.get(k), b.get(k)))

print("--- nothing above zero, either arm ---")
for name, f in (("ctx_seq128", af), ("ctx_seq1024", bf)):
    acc = {k: v for k, v in f["acc"].items() if not k.startswith("byte_")}
    check("%s: eight distances measured" % name, len(acc) == 8, str(sorted(acc, key=int)))
    check("%s: every distance is exactly 0.000" % name, set(acc.values()) == {0.0},
          str(sorted(set(acc.values()))))
    byte = [v for k, v in f["acc"].items() if k.startswith("byte_")]
    check("%s: byte accuracy stays at noise, 0.01-0.12" % name,
          byte and min(byte) > 0.0 and max(byte) < 0.12,
          "%.4f..%.4f" % (min(byte), max(byte)))

print("--- the exposure difference is recorded, not hidden ---")
check("both hit the same wall cap", af["elapsed_s"] == 1502.3 and bf["elapsed_s"] == 1503.5,
      "%s %s" % (af["elapsed_s"], bf["elapsed_s"]))
check("the wider buffer ran fewer steps (8,200 against 6,800)",
      (at[-1]["step"], bt[-1]["step"]) == (8200, 6800),
      "%s %s" % (at[-1]["step"], bt[-1]["step"]))
check("that is the 17 % the section states",
      round(100 * (1 - bt[-1]["step"] / at[-1]["step"])) == 17,
      str(round(100 * (1 - bt[-1]["step"] / at[-1]["step"]))))
check("both are 8,541,952 params", af["params"] == bf["params"] == 8541952)

print("--- xreport reads both rows ---")
rep = subprocess.run([sys.executable, f"{HERE}/xreport.py", "ctx_seq128", "ctx_seq1024"],
                     capture_output=True, text=True)
rows = [l for l in rep.stdout.splitlines() if l.startswith("| ctx_seq")]
check("two rows, each all-zero across eight distances", len(rows) == 2
      and all(r.count("0.0000") == 8 for r in rows), str(len(rows)))
check("the rows carry the differing win_kv", "| 128 |" in rows[0] and "| 1024 |" in rows[1])

print("--- the prose matches ---")
txt = open(REPORT).read()
for s in ("### 80. An eight-times wider carried buffer moves nothing",
          "1.6–11.7 %",
          "2.3–7.8 %",
          "8,200 against 6,800",
          "the carried buffer is visible only to the first 128 rows",
          "`ctx2048_r1400` repeats the arm at `dmax 1400`"):
    check("report contains: %s" % s[:50], s in txt)
check("the section records that the null could only have been categorical",
      "only a categorical one" in txt)

print()
if fails:
    print("%d FAILURES" % len(fails))
    sys.exit(1)
print("verify_s80: all checks pass")
