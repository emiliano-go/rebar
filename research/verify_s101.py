"""Verify §101: the gate fixed point and the two-tile organ fit.

Every figure in §101 is either recomputed from the layer or matched against the
log that produced it.  The two cheap recomputations that matter most: that the
gated organ tensors get exactly zero gradient at ``gate == 0`` (the trap), and
that a gates-shut ``full`` model is numerically the ``lean`` one (which is what
licenses reading the fit as an organs-only comparison).
"""
import json
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REP = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
RUNS = "/data/ornith-byte/runs"
sys.path.insert(0, REBAR)

import xgrap  # noqa: E402

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# -- 1. the length ladder -----------------------------------------------------
lad = rows(f"{RUNS}/xgrap_ladder.out")
check([r["seq"] for r in lad] == [1024, 2048, 3072, 4096], "ladder lost a length")
check([r["tiles"] for r in lad] == [1, 2, 3, 4], "ladder tiles do not follow seq")
check(lad[0]["absent"] == ["bank", "zp"], "one tile: absent set is not {bank, zp}")
check(lad[0]["zero"] == ["slow"], "one tile: slow is not the only exactly-zero gate")
for r in lad[1:]:
    check(r["absent"] == [], f"{r['tiles']} tiles: a gate is out of the graph")
    check(r["zero"] == [], f"{r['tiles']} tiles: a gate is exactly zero")
slow = [r["grads"]["slow"] for r in lad]
check(slow[0] == 0.0 and slow[1] > 0 and slow[2] > slow[1] and slow[3] > slow[2],
      f"slow is not 0 then increasing: {slow}")
check(abs(slow[1] / 1 / 0.110006 - 1) < 1e-3, f"two-tile slow is {slow[1]}")
idx = [r["grads"]["index"] for r in lad]
check(idx[1] < 0 < idx[2], f"index does not change sign between two and three: {idx}")
check(abs(lad[1]["grads"]["zp"] - (-0.401667)) < 1e-4, "two-tile zp is not -0.401667")

# -- 2. the trap: zero gradient through a shut gate ---------------------------
dead = rows(f"{RUNS}/xgate_deadlock.out")
by_g = {r["gate_value"]: r for r in dead if r["event"] == "gate_grad"}
check(set(by_g) == {0.0, 0.25, 1.0}, "deadlock log lost a gate value")
check(by_g[0.0]["gated_organ_grad_l1"] == 0.0,
      f"organ gradient at g=0 is {by_g[0.0]['gated_organ_grad_l1']}, expected exactly 0.0")
check(by_g[0.0]["organ_grad_l1"] > 1000,
      "the non-organ gradient is also zero at g=0, so the measurement is broken")
check(by_g[0.25]["gated_organ_grad_l1"] > 1000, "organ gradient is still zero at g=0.25")
check(by_g[1.0]["gated_organ_grad_l1"] / by_g[0.25]["gated_organ_grad_l1"] > 2,
      "opening from 0.25 to 1.0 does not raise the organ gradient")
desc = [r for r in dead if r["event"] == "descent_from_zero"][0]
check(desc["traj"][-1]["gated_organ_grad_l1"] < by_g[0.25]["gated_organ_grad_l1"] / 10,
      "descent from zero reaches a normal organ gradient, so the scale argument fails")

# -- 3. the sweep: best value is exactly zero ---------------------------------
sw = [r for r in rows(f"{RUNS}/xgate_sweep.out") if r["event"] == "sweep"][0]
pts = sw["points"]
check([p["g"] for p in pts] == [0.0, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0], "sweep grid changed")
check(all(b["val_ce"] > a["val_ce"] for a, b in zip(pts, pts[1:])),
      "the sweep is not strictly increasing in g")
check(sw["best"]["g"] == 0.0, f"best gate value is {sw['best']['g']}, not 0")
check(abs(sw["closed_ce"] - 0.343602) < 1e-6, f"closed CE is {sw['closed_ce']}")
check(abs(pts[4]["val_ce"] - 0.438894) < 1e-6, "the g=0.25 point moved")
check(abs(pts[6]["delta_vs_closed"] - 1.247223) < 1e-6, "the g=1.0 delta moved")

one = {r["organ"]: r for r in rows(f"{RUNS}/xgate_sweep.out") if r["event"] == "sweep_one"}
check(set(one) == {"bank", "index", "slow", "moe", "zp"}, "per-organ sweep lost an organ")
check(one["zp"]["delta_vs_closed"] == 0.0, "zp is no longer inert, so the note is stale")
check(one["bank"]["delta_vs_closed"] > 0 and one["moe"]["delta_vs_closed"] > 0,
      "bank or moe no longer costs loss when opened alone")

# -- 4. the ablation: a shut full model is the lean model ---------------------
abl = rows(f"{RUNS}/xgraft_ablate.out")
ces = [r["val_ce"] for r in abl]
check(len(abl) == 6, f"ablation has {len(abl)} variants")
check(max(ces) - min(ces) < 1e-6, f"gates-shut variants differ: {ces}")
lean_p = [r for r in abl if r["name"] == "lean"][0]["params"]
full_p = [r for r in abl if r["name"] == "full_gates_closed"][0]["params"]
check(full_p > lean_p, "the full arm does not carry more parameters")
check(round(full_p / lean_p, 2) == 1.44, f"parameter ratio is {full_p / lean_p}")

ts = rows(f"{RUNS}/xgraft_ablate_ts.out")
ts_lean = [r for r in ts if r["name"] == "lean"][0]["val_ce"]
check(abs(ts_lean - 13.634953) < 1e-6,
      f"the final_ts correction reads {ts_lean}, not 13.634953")
check(abs(ts_lean - sw["closed_ce"]) > 10,
      "final_ts is no longer the outlier §101 corrects")

# -- 5. the three arms -------------------------------------------------------
TAB = {"g76_lean": (0.3710, None), "g76_pin025": (0.3761, 0.4389), "g76_pin100": (0.3796, 1.5908)}
finals = {}
for name, (want_final, want_start) in TAB.items():
    ev = [r for r in rows(f"{RUNS}/{name}.log") if r["stage"] == "final"][-1]
    finals[name] = ev["val_ce"]
    check(abs(ev["val_ce"] - want_final) < 1e-4,
          f"{name} final is {ev['val_ce']}, table says {want_final}")
check(finals["g76_lean"] < finals["g76_pin025"] < finals["g76_pin100"],
      f"arm order is {finals}, table says lean < 0.25 < 1.0")
check(finals["g76_pin025"] - finals["g76_lean"] < 0.02,
      "the organ penalty is larger than the drift argument allows")
best025 = min(r["val_ce"] for r in rows(f"{RUNS}/g76_pin025.log") if r["stage"] == "eval")
check(best025 < 0.4389 - 0.05,
      f"the pinned arm did not recover its initialisation cost: best {best025}")
check(abs(pts[4]["val_ce"] - 0.4389) < 1e-3,
      "the pinned arm's logged start does not match the sweep's g=0.25 point")

# -- 6. the flags the figures depend on --------------------------------------
src = open(f"{REBAR}/runwide.py").read()
check("--base_lr_scale" in src, "runwide lost --base_lr_scale")
check("default=0.2" in src, "the base scale default is not 0.2")
check("--pin_gates" in src, "runwide lost --pin_gates")
check("requires_grad_(False)" in src, "the pin no longer freezes the gate")
check('g["base_lr"]' in src, "the schedule no longer keys off the per-group base rate")

# -- 7. the report carries the numbers ---------------------------------------
rep = open(REP).read()
check("### 101." in rep, "§101 heading missing")
for needle in ("0.343602", "0.438894", "1.590826", "0.3761", "+0.0051",
               "13.634953", "36,147.8544", "exactly zero", "parity, not profit"):
    check(needle in rep, f"§101 does not carry {needle!r}")
check("**G76** (closed by §101" in rep, "G76 is not closed")
check("**G77**" in rep, "the follow-up gap G77 is missing")

if fails:
    print(f"FAIL {len(fails)} of {n}")
    for f in fails:
        print("  " + f)
    sys.exit(1)
print(f"OK {n} checks")
