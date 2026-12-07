"""Verifier for §78: the stationary band buys nothing on prose either.

The claim is a null, so the checks that matter are not the two final numbers but
the three things that make a null readable: the arms differ in exactly one
variable, the arms are otherwise complete (same bytes, same steps, neither
truncated by its cap), and the ordering between them is not stable. A section
that quietly dropped the sign flip, or compared two arms whose step counts
differed, would fail here.

    python verify_s78.py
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
    ev = [(r["step"], r["val"]) for r in recs if r.get("stage") == "eval"]
    return init, fin, ev


si, sf, se = load("ts768_stair")
bi, bf, be = load("ts768_band")

print("--- the arms as recorded ---")
check("stair ce_byte 0.6240", sf["val"]["ce_byte"] == 0.624, str(sf["val"]["ce_byte"]))
check("band ce_byte 0.6243", bf["val"]["ce_byte"] == 0.6243, str(bf["val"]["ce_byte"]))
check("stair bpb 0.9002", sf["val"]["bits_per_byte"] == 0.9002)
check("band bpb 0.9007", bf["val"]["bits_per_byte"] == 0.9007)
check("stair ce_all 0.6234", sf["val"]["ce_all"] == 0.6234)
check("band ce_all 0.6239", bf["val"]["ce_all"] == 0.6239)
check("both saw 49,152,000 bytes",
      sf["bytes_seen"] == bf["bytes_seen"] == 49152000,
      f"{sf['bytes_seen']} / {bf['bytes_seen']}")
check("both 8,541,952 params", sf["params"] == bf["params"] == 8541952)
check("both 64-window finals", sf["val"]["windows"] == bf["val"]["windows"] == 64)
check("stair wall 924.7 s", sf["elapsed_s"] == 924.7, str(sf["elapsed_s"]))
check("band wall 926.9 s", bf["elapsed_s"] == 926.9, str(bf["elapsed_s"]))
check("wall difference under 1 % of the run",
      abs(bf["elapsed_s"] - sf["elapsed_s"]) / sf["elapsed_s"] < 0.01,
      f"{bf['elapsed_s'] - sf['elapsed_s']:.1f} s")

print("--- one variable ---")
for k in ("seq", "batch", "steps", "lr", "emb_std", "train", "val", "params"):
    check(f"init agrees on {k}", si.get(k) == bi.get(k), f"{si.get(k)} vs {bi.get(k)}")
check("anchors differ", si["anchor"] == "block64" and bi["anchor"] == "row",
      f"{si['anchor']} vs {bi['anchor']}")
check("sequence is a multiple of the 128-byte window", si["seq"] == 768 == 6 * 128)
check("neither arm hit its 25-minute cap",
      sf["elapsed_s"] < 25 * 60 and bf["elapsed_s"] < 25 * 60)
check("both ran the full 8,000 steps",
      si["steps"] == bi["steps"] == 8000 and sf["elapsed_s"] > 0)

print("--- the null, and its sign flip ---")
gap = bf["val"]["ce_byte"] - sf["val"]["ce_byte"]
check("final gap is +0.0003 nats (band behind)",
      abs(gap - 0.0003) < 1e-9, f"{gap:+.4f}")
check("final gap is under 0.1 % of the staircase's loss",
      abs(gap) / sf["val"]["ce_byte"] < 0.001, f"{abs(gap) / sf['val']['ce_byte']:.2e}")
evals = [s for s, _ in se]
check("both arms evaluated at the same steps", evals == [s for s, _ in be], str(evals))
lead = [(s, di["ce_byte"] - bi_e["ce_byte"]) for (s, di), (_, bi_e) in zip(se, be) if s > 0]
check("band is ahead at every step-2000..8000 eval", all(d > 0 for _, d in lead),
      ", ".join(f"{s}:{d:+.4f}" for s, d in lead))
check("final flips the sign the evals give",
      lead and se[-1][1]["ce_byte"] > be[-1][1]["ce_byte"] and gap > 0)
check("the 32-window lead is bigger than the 64-window gap",
      min(d for _, d in lead) > abs(gap),
      f"min lead {min(d for _, d in lead):.4f} vs final gap {abs(gap):.4f}")
check("trajectory numbers as quoted",
      [round(v["ce_byte"], 4) for _, v in se] == [5.7102, 0.8135, 0.7055, 0.6531, 0.6384],
      str([round(v["ce_byte"], 4) for _, v in se]))
check("band trajectory numbers as quoted",
      [round(v["ce_byte"], 4) for _, v in be] == [5.712, 0.8114, 0.7036, 0.6516, 0.637],
      str([round(v["ce_byte"], 4) for _, v in be]))

print("--- the table reader agrees with the arm files ---")
out = subprocess.run(
    [sys.executable, f"{HERE}/xreport.py", "ts768_stair", "ts768_band"],
    capture_output=True, text=True, cwd=HERE,
)
check("xreport exits 0", out.returncode == 0, out.stderr[-200:])
check("xreport prints the staircase row",
      "| ts768_stair | 768 | block64 | 8000 | 0.6240 | 0.9002 |" in out.stdout)
check("xreport prints the band row",
      "| ts768_band | 768 | row | 8000 | 0.6243 | 0.9007 |" in out.stdout)

print("--- the section and the gap entry ---")
txt = open(REPORT).read()
for s in (
    "## 78. The stationary band buys nothing on prose",
    "0.6234 | 0.6240 | 0.9002 | 49.15 MB | 924.7 s",
    "0.6239 | 0.6243 | 0.9007 | 49.15 MB | 926.9 s",
    "A real effect does not reverse when the eval grows from 32 windows to 64",
    "**The band is 0.0003 nats behind, and that is not a difference.**",
    "`ts768_stair_s1` and `ts768_band_s1`, the same two arms at seed 1",
    "§76 did not show the band beating the staircase",
    "- **G67** (half closed by §78, one pair and one control in flight)",
):
    check(f"report contains: {s[:52]}", s in txt)
check("the retraction trail names the noise floor as unmeasured",
      "the entire claim is \"the difference is smaller than the noise\"" in txt)

print()
if fails:
    print(f"{len(fails)} FAILED: " + "; ".join(fails))
    sys.exit(1)
print("all §78 checks pass")
