"""Verify §102: the two lineages' gate sweeps and the scramble control.

The claim is a contrast, so most checks are about the two curves' *polarity*
and about the one number that licenses comparing them at all: the shut-gate
CE, which must be identical because the scramble replaced organ tensors and
nothing else.  The architecture inference is checked directly against the
three checkpoints it has to serve.
"""
import json
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REP = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
RUNS = "/data/ornith-byte/runs"
sys.path.insert(0, REBAR)

from v6 import arch_from_state  # noqa: E402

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


def sweep(path):
    r = rows(path)
    init = [x for x in r if x["event"] == "init"][0]
    alls = [x for x in r if x["event"] == "sweep" and x["mode"] == "all"][0]
    ones = [x for x in r if x["event"] == "sweep_one"]
    return init, alls, {x["organ"]: x for x in ones}


# -- 1. architecture inference ------------------------------------------------
ARCH = {
    "rebar8_v6_clean.pt": {"d": 128, "layers": 8, "heads": 4},
    "ab_lean256.pt": {"d": 256, "layers": 8, "heads": 8},
    "runs/final_ts.pt": {"d": 256, "layers": 8, "heads": 8},
}
for name, want in ARCH.items():
    sd = torch.load(f"/data/ornith-byte/{name}", map_location="cpu",
                    weights_only=False)["model"]
    check(arch_from_state(sd) == want, f"arch_from_state({name}) != {want}")

try:
    arch_from_state({"blocks.0.qkv.weight": torch.zeros(3, 1)})
    check(False, "arch_from_state accepted a state dict with no emb.weight")
except KeyError:
    check(True, "arch_from_state rejects a state dict with no emb.weight")

# the two scripts must build from the tensors, not from a width default
sweep_src = open(f"{REBAR}/xgate_sweep.py").read()
grap_src = open(f"{REBAR}/xgrap.py").read()
for name, src in (("xgate_sweep", sweep_src), ("xgrap", grap_src)):
    check("arch_from_state" in src, f"{name} does not use arch_from_state")
    check("Rebar6(d=256" not in src and "d=256," not in src.replace("d=256\n", ""),
          f"{name} still hardcodes a width")

# -- 2. the trained lineage ---------------------------------------------------
tr_init, tr, tr_one = sweep(f"{RUNS}/xgate_sweep_v6.out")
check(tr_init["arch"] == {"d": 128, "layers": 8, "heads": 4},
      "trained sweep did not record the inferred arch")
check(tr_init["scrambled"] is False, "trained sweep is flagged as scrambled")
check(tr_init["missing_keys"] == 0,
      "the d=128 checkpoint did not load into its own architecture")
gates = tr_init["gates"]
check(set(gates) == {"bank", "index", "slow", "moe", "zp"}, "gate names changed")
check(all(2.7 < v < 2.8 for v in gates.values()),
      "the rebar8 gates are not all in the constructed-open band")

pts = tr["points"]
check([p["g"] for p in pts] == [0.0, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0],
      "trained sweep lost a grid point")
ces = [p["val_ce"] for p in pts]
check(all(b < a for a, b in zip(ces, ces[1:])),
      "trained sweep is not strictly monotone: opening the gates must help")
check(tr["best"]["g"] == 1.0, "trained sweep's best gate is not 1.0")
check(round(tr["closed_ce"], 6) == 0.635270, "trained shut-gate CE moved")
check(round(pts[-1]["delta_vs_closed"], 6) == -0.044005,
      "trained delta at g=1.0 is not -0.044005")

# -- 3. the scramble control --------------------------------------------------
sc_init, sc, _ = sweep(f"{RUNS}/xgate_sweep_v6_scr.out")
check(sc_init["scrambled"] is True, "control run is not flagged as scrambled")
check(sc_init["arch"] == tr_init["arch"], "control changed the architecture")
check(sc_init["params"] == tr_init["params"], "control changed the parameter count")
check(sc_init["gates"] == tr_init["gates"], "control changed the gate values")
check(round(sc["closed_ce"], 6) == round(tr["closed_ce"], 6),
      "control moved the shut-gate CE: it touched more than the organ tensors")

sp = [p["val_ce"] for p in sc["points"]]
check(all(b > a for a, b in zip(sp, sp[1:])),
      "scrambled sweep is not strictly monotone: random organs must hurt")
check(sc["best"]["g"] == 0.0, "scrambled sweep's best gate is not 0")

flip = sc["points"][-1]["val_ce"] - tr["points"][-1]["val_ce"]
check(round(flip, 6) == 0.166371,
      f"the swing at g=1.0 is {flip:.6f}, not 0.166371")

# -- 4. polarity contrast with §101 ------------------------------------------
_ref, ref, _ = sweep(f"{RUNS}/xgate_sweep.out")
ref_p = [p["val_ce"] for p in ref["points"]]
check(all(b > a for a, b in zip(ref_p, ref_p[1:])),
      "the ab_lean256 sweep is no longer monotone-worse")
check(ref["best"]["g"] == 0.0, "the ab_lean256 sweep's best gate is no longer 0")
check(ref["closed_ce"] < tr["closed_ce"],
      "the d=256 base is not the stronger model, so the transfer caveat is wrong")

# -- 5. per-organ attribution -------------------------------------------------
want = {"moe": -0.032109, "index": -0.002847, "slow": -0.002409,
        "bank": 0.000044, "zp": -0.0}
check(set(tr_one) == set(want), "per-organ rows do not cover the five organs")
for organ, delta in want.items():
    got = round(tr_one[organ]["delta_vs_closed"], 6)
    check(abs(got - delta) < 1e-9, f"{organ} delta is {got}, not {delta}")
check(tr_one["moe"]["delta_vs_closed"] < tr_one["index"]["delta_vs_closed"],
      "moe is not the dominant organ")

moe = {p["g"]: p["val_ce"] for p in tr_one["moe"]["points"]}
check(all(moe[b] < moe[a] for a, b in ((0.1, 0.25), (0.25, 1.0))),
      "moe is not monotone-helpful, so 'still falling at the grid top' is wrong")
slow = {p["g"]: p["val_ce"] for p in tr_one["slow"]["points"]}
check(min(slow, key=slow.get) == 0.1, "slow's optimum is no longer interior at 0.1")
check(slow[1.0] > slow[0.1], "slow does not hurt when wide")
zp = [p["val_ce"] for p in tr_one["zp"]["points"]]
check(len(set(zp)) == 1, "zp is not exactly inert")
check(round(zp[0], 6) == round(tr["closed_ce"], 6),
      "zp's rows do not equal the shut-gate CE")

# -- 6. the report says what the logs say ------------------------------------
doc = open(REP).read()
# the report sets numbers in a typographic minus (U+2212), not a hyphen.
for s in ("\u22120.044005", "+0.122367", "0.635270", "0.343602", "2.732363",
          "2.787680", "arch_from_state", "0.166371"):
    check(s in doc, f"report does not carry {s}")
check("### 102." in doc, "no §102 section")

print(f"{'FAIL' if fails else 'OK'} {n} checks")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
