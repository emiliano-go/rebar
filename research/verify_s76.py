"""Verifier for §76: the training distribution sets learnable reach, not the mask.

Asserts the three-arm comparison against the arm files themselves, so a re-run,
a changed default or an edited table cannot keep the section alive. Also asserts
that the section keeps the record of the hypothesis that its own control killed.

    REBAR_DEV=cpu python verify_s76.py
"""
from __future__ import annotations

import json
import subprocess
import sys

R = "/data/ornith-byte/runs"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
BUCKETS = ("32", "96", "192", "384", "704")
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
    return init, fin, ev


si, sf, sev = load("ctx_short")
fi, ff, fev = load("ctx_far")
bi, bf, bev = load("ctx_band128")

# --- equal budget, one knob ----------------------------------------------
check("all three arms share the parameter count 8,541,952",
      si["params"] == fi["params"] == bi["params"] == 8541952)
check("all three arms share seq, batch, steps, lr and emb_std",
      all(si[k] == fi[k] == bi[k] for k in ("seq", "batch", "steps", "lr", "emb_std")))
check("all three arms share window 128 and win_kv 128",
      si["window"] == fi["window"] == bi["window"] == 128
      and si["win_kv"] == fi["win_kv"] == bi["win_kv"] == 128)
check("ctx_far and ctx_band128 differ in the anchor and nothing else but dmax",
      fi.get("anchor", "block64") == "block64" and bi["anchor"] == "row"
      and fi["dmax"] == bi["dmax"] == 704,
      f"far {fi.get('anchor', 'absent')} band {bi['anchor']}")
check("wall clock across the three arms is within 1 %",
      max(sf["elapsed_s"], ff["elapsed_s"], bf["elapsed_s"])
      / min(sf["elapsed_s"], ff["elapsed_s"], bf["elapsed_s"]) < 1.01,
      f"{sf['elapsed_s']} {ff['elapsed_s']} {bf['elapsed_s']}")

# --- the table -----------------------------------------------------------
fa, ba, sa = ff["acc"], bf["acc"], sf["acc"]
check("ctx_short is 1.000 at 32, 0.9688 at 96 and exactly 0.000 at 192/384/704",
      sa["32"] == 1.0 and sa["96"] == 0.9688
      and all(sa[k] == 0.0 for k in ("192", "384", "704")),
      str([sa[k] for k in BUCKETS]))
check("ctx_far is 1.000 at every bucket including 704",
      all(fa[k] == 1.0 for k in BUCKETS), str([fa[k] for k in BUCKETS]))
check("ctx_band128 is 1.000 at every bucket from 96 up",
      all(ba[k] == 1.0 for k in BUCKETS[1:]), str([ba[k] for k in BUCKETS]))
check("the two dmax-704 arms agree within one bucket at every distance",
      all(abs(fa[k] - ba[k]) <= 0.0625 for k in BUCKETS),
      str([(fa[k], ba[k]) for k in BUCKETS]))
check("both dmax-704 arms carry byte accuracy 1.0 at 704",
      fa["byte_704"] == 1.0 and ba["byte_704"] == 1.0)
check("ctx_short byte accuracy past 192 is within 0.02 of chance 1/26",
      all(abs(sa["byte_" + k] - 1 / 26) < 0.02 for k in ("192", "384", "704")),
      str([sa["byte_" + k] for k in ("192", "384", "704")]))

# --- the trajectory table, verbatim --------------------------------------
traj = {2000: (0.1875, 0.3125, 0.125, 0.0),
        3000: (0.625, 0.8125, 0.4375, 0.125),
        4000: (0.9375, 0.75, 0.5625, 0.625),
        5000: (1.0, 1.0, 1.0, 0.9375)}
for step, (f384, b384, f704, b704) in traj.items():
    got = (fev[step]["384"], bev[step]["384"], fev[step]["704"], bev[step]["704"])
    check(f"trajectory at step {step} matches the table", got == (f384, b384, f704, b704),
          str(got))
check("neither geometry leads on all cells (the trajectory is a null)",
      not (all(fev[s]["384"] >= bev[s]["384"] for s in traj)
           or all(bev[s]["384"] >= fev[s]["384"] for s in traj)))

# --- the section's prose, including the correction trail ------------------
report = open(REPORT).read()
sec = report.split("### 76. Reach is learned from the training distribution")[1] \
            .split("## Contradictions")[0]
check("section 76 states the distribution, not the geometry, is the variable",
      "The geometry makes no difference" in sec)
check("section 76 states 704 is 5.5x the window", "5.5 times their own 128-byte window" in sec)
check("section 76 keeps the dead hypothesis on the record",
      "It is false: the staircase composes to 704 bytes too" in sec)
check("section 76 notes that the first draft of the section was wrong and why",
      "The earlier draft of this section declared that prediction refuted" in sec)
check("section 76 resolves the pre-registration as confirmed, not refuted",
      "is confirmed at the endpoint" in sec)
check("section 76 keeps §75's influence bound while denying it is a learnable bound",
      "bound on measurable *influence*" in sec
      and "not a bound on what is *learnable*" in sec)
check("section 76 makes no speed claim from one seed",
      "that is a null, not a win" in sec)
check("section 76 names the four queued prose/code arms",
      all(a in sec for a in ("ts768_stair", "ts768_band", "code768_stair", "code768_band")))
check("section 75's pre-registration is left standing, not rewritten",
      "within one eval bucket" in report)

# --- the knob is live in the prose path too -------------------------------
chk = subprocess.run([sys.executable, "chk_bandx.py"], capture_output=True, text=True,
                     cwd="/home/eclipse/Documents/GitHub/rebar",
                     env={"REBAR_DEV": "cpu", "PATH": "/usr/bin:/bin"})
check("chk_bandx.py: --anchor row changes the prose-path mask and the logits",
      chk.returncode == 0,
      chk.stdout.strip().splitlines()[-1] if chk.stdout.strip() else chk.stderr[-200:])

print(f"\n{len(fails)} failed" if fails else "\nall checks passed")
sys.exit(1 if fails else 0)
