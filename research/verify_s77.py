"""Verifier for §77: the 2,048-position null was the distance distribution, not the sequence.

Asserts the arm record itself (every distance zero, the supervised loss it ended
at, the elapsed time), then re-runs `chk_seq2048.py` and asserts the table it
prints, so the section cannot survive a probe that stops separating the two
explanations. Then asserts the prose that carries the claim.

    REBAR_DEV=cpu python verify_s77.py
"""
from __future__ import annotations

import json
import subprocess
import sys

R = "/data/ornith-byte/runs"
HERE = "/home/eclipse/Documents/GitHub/rebar"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
D = ("32", "96", "192", "384", "704", "1024", "1536", "1900")
fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        fails.append(name)


def load(arm):
    recs = [json.loads(l) for l in open(f"{R}/{arm}.jsonl") if l.strip()]
    init = [r for r in recs if r.get("stage") == "init"][-1]
    fin = [r for r in recs if r.get("stage") == "final"][-1]
    ev = {r["step"]: r["acc"] for r in recs if r.get("stage") == "eval"}
    tr = {r["step"]: r for r in recs if r.get("stage") == "train"}
    return init, fin, ev, tr


init, fin, ev, tr = load("ctx_seq128")

# --- the arm as recorded --------------------------------------------------
check("ctx_seq128 ran seq 2048 with dmax 1900 and win_kv 128",
      (init["seq"], init["dmax"], init["win_kv"]) == (2048, 1900, 128))
check("ctx_seq128 shares the parameter count 8,541,952", init["params"] == 8541952)
check("every final distance is exactly 0.000",
      all(fin["acc"][d] == 0.0 for d in D),
      json.dumps(fin["acc"]))
check("byte accuracy sits between 0.016 and 0.117, around the 1/27 letter chance level",
      min(fin["acc"]["byte_" + d] for d in D) == 0.0156
      and max(fin["acc"]["byte_" + d] for d in D) == 0.1172)
check("the supervised loss was still climbing at 3.1663 on step 8100",
      tr[8100]["loss"] == 3.1663, str(tr[8100]["loss"]))
check("the arm spent 1502.3 s", fin["elapsed_s"] == 1502.3)
check("no eval at any step ever read above zero",
      all(all(v[d] == 0.0 for d in D) for v in ev.values()))

# --- the probe that separates the two explanations ------------------------
proc = subprocess.run([sys.executable, "chk_seq2048.py"], capture_output=True, text=True,
                      cwd=HERE, env={"REBAR_DEV": "cpu", "PATH": "/usr/bin:/bin"},
                      timeout=1800)
check("chk_seq2048.py passes: the 2,048 forward reproduces the 768 reach",
      proc.returncode == 0,
      (proc.stdout.strip().splitlines() or [proc.stderr[-200:]])[-1])

rows = {}
for line in proc.stdout.splitlines():
    line = line.strip()
    if line.startswith("{"):
        rec = json.loads(line)
        rows[rec.get("stage")] = rec
        if rec.get("stage") == "eval":
            rows.setdefault("evals", {})[rec["seq"]] = rec

prefix = [json.loads(l) for l in proc.stdout.splitlines()
          if l.strip().startswith("{" ) and '"prefix"' in l]
check("the first-tile logits do not move at 2,048 positions",
      len(prefix) == 3 and all(p["max_abs_logit_gap"] < 1e-4 and p["same_argmax"]
                               for p in prefix),
      json.dumps([p["max_abs_logit_gap"] for p in prefix]))
check("the probe reports 4.77e-06 at d=32 and 1.19e-05 at d=704",
      abs(prefix[0]["max_abs_logit_gap"] - 4.77e-06) < 1e-8
      and abs(prefix[2]["max_abs_logit_gap"] - 1.19e-05) < 1e-7)

e768, e2048 = rows["evals"][768], rows["evals"][2048]
check("seq 768 and seq 2048 agree at every shared distance",
      all(e768[d] == e2048[d] for d in ("32", "96", "192", "384", "704")),
      json.dumps({d: (e768[d], e2048[d]) for d in ("32", "704")}))
check("704 reads 0.875 at 8 trials in both columns", e768["704"] == e2048["704"] == 0.875)
check("the untrained distances read exactly 0.000 at 2,048",
      all(e2048[d] == 0.0 for d in ("1024", "1536", "1900")))
check("the untrained distances sit at 0.031-0.063 byte accuracy",
      (e2048["byte_1024"], e2048["byte_1536"], e2048["byte_1900"]) ==
      (0.0312, 0.0469, 0.0625))

# --- the prose that carries the claim ------------------------------------
report = open(REPORT).read()
sec = report.split("### 77. The 2,048-position arm")[1].split("## Contradictions")[0]
check("section 77 leads with the null and refuses the reach reading",
      "0.000 exact at every evaluated distance" in sec
      and "No reach story explains failing at 32" in sec)
check("section 77 names the probe and what it loads",
      "chk_seq2048.py" in sec and "trained* 768-position checkpoint" in sec)
check("section 77 quotes the three logit gaps", all(
    g in sec for g in ("4.77e-06", "4.29e-06", "1.19e-05")))
check("section 77 gives the 0.85 % figure and the 1,536-byte composition bound",
      "0.85 %" in sec and "1,536" in sec and "8 × (128 + 64)" in sec)
check("section 77 says seq is not a variable in this system at all",
      "not a variable in this system at all" in sec)
check("section 77 records that the arm is a design failure, not evidence",
      "design failure and not evidence" in sec)
check("section 77 queues the corrected arm at dmax 1400",
      "ctx2048_r1400" in sec and "1400" in sec)
check("section 77 states its limits: one seed, arithmetic not measurement",
      "arithmetic on the anchor geometry" in sec)

print(f"\n{len(fails)} failed" if fails else "\nall checks passed")
sys.exit(1 if fails else 0)
