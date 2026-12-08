"""Verify §100: three graft gates have no learning signal at one tile.

The section's claim is arithmetic, so this file re-derives it rather than
trusting a log: build the full arm, stream a sample, read each gate's gradient.
Every check fails if the graft writes move back above the block pass, if
``fresh_mems`` stops starting at zero, if the state carry stops detaching, if
``runwide`` starts defaulting to more than one tile, or if the census changes.
"""
import json
import re
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, REBAR)

import xgrap  # noqa: E402
import v2  # noqa: E402

fails = []
n = 0

P1024 = {"bank": None, "index": -0.406576, "slow": 0.0, "moe": 7.849269, "zp": None}
P2048 = {"bank": -0.373263, "index": -0.025844, "slow": 0.106202,
         "moe": 7.422800, "zp": -0.315448}


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
model = xgrap.build(dev)
model.eval()

# -- 1. one tile: two gates absent, one exactly zero, pinned magnitudes --------
loss1, g1 = xgrap.grads_at(model, dev, 1024, 2)
check(g1["bank"] is None, f"bank has a gradient at one tile: {g1['bank']}")
check(g1["zp"] is None, f"zp has a gradient at one tile: {g1['zp']}")
check(g1["slow"] == 0.0, f"slow gradient at one tile is {g1['slow']}, expected 0.0")
for k in ("index", "moe"):
    check(g1[k] is not None, f"{k} is out of the graph at one tile")
    check(abs(g1[k] - P1024[k]) < 1e-4,
          f"{k} gradient {g1[k]} != pinned {P1024[k]}")

# -- 2. two tiles: all five present, none zero, pinned magnitudes --------------
loss2, g2 = xgrap.grads_at(model, dev, 2048, 2)
for k, want in P2048.items():
    check(g2[k] is not None, f"{k} is out of the graph at two tiles")
    if g2[k] is not None:
        check(g2[k] != 0.0, f"{k} gradient is exactly zero at two tiles")
        check(abs(g2[k] - want) < 1e-4, f"{k} gradient {g2[k]} != pinned {want}")

# -- 3. the zero does not depend on the weights: memories start at zero -------
slow = model.slow
mems = slow.fresh_mems(1, dev, torch.float32)
check(len(mems) == slow.levels, f"{len(mems)} memories for {slow.levels} levels")
for i, m in enumerate(mems):
    check(float(m.abs().max()) == 0.0,
          f"level {i} memory starts at {float(m.abs().max())}, not zero")

# -- 4. the cross-call carry is detached, so it cannot train the grafts -------
ids = torch.randint(65, 90, (1, 2048), device=dev)
st = {}
out = model(ids, state_out=st)
for key in ("read_vec", "bank"):
    v = st.get(key)
    check(v is not None, f"state_out lost {key}")
    if v is not None:
        check(v.requires_grad is False, f"state_out carries {key} with a grad path")
check(st["mems"] is not None, "state_out lost the slow memories")
for i, m in enumerate(st["mems"] or []):
    check(m.requires_grad is False, f"carried memory {i} keeps a grad path")
check(st["t"] == 2048, f"state_out t is {st['t']}, expected 2048")

# -- 5. runwide still defaults one sample to one tile ------------------------
src = open(f"{REBAR}/runwide.py").read()
m_seq = re.search(r'"--seq",\s*type=int,\s*default=(\d+)', src)
m_tile = re.search(r'"--tile",\s*type=int,\s*default=(\d+)', src)
check(m_seq is not None and m_tile is not None, "runwide lost --seq or --tile")
if m_seq and m_tile:
    check(m_seq.group(1) == m_tile.group(1),
          f"runwide --seq default {m_seq.group(1)} != --tile {m_tile.group(1)}")

# -- 6. the census on the card ------------------------------------------------
raw = open("/data/ornith-byte/runs/xckpt_census.out").read()
rows = [r for r in raw.splitlines() if "graft_keys" in r]
check(len(rows) > 50, f"census has {len(rows)} checkpoints")


def counts_of(gate):
    out = {}
    for v in re.findall(rf"gates\.{gate}': ([-0-9.]+)", raw):
        out[v] = out.get(v, 0) + 1
    return out


slow_counts = counts_of("slow")
zp_counts = counts_of("zp")
check(sum(slow_counts.values()) == 16,
      f"{sum(slow_counts.values())} gates.slow entries, expected 16")
check(sum(zp_counts.values()) == 16,
      f"{sum(zp_counts.values())} gates.zp entries, expected 16")

# the two gates outside the graph at one tile are the two that never move: one
# value shared by eight files, against two for each differentiable gate.
check(slow_counts.get("2.734709") == 8,
      f"slow 2.734709 appears {slow_counts.get('2.734709')} times, expected 8")
check(zp_counts.get("2.735069") == 8,
      f"zp 2.735069 appears {zp_counts.get('2.735069')} times, expected 8")
for gate, value in (("bank", "2.734891"), ("index", "2.740413"), ("moe", "2.787831")):
    c = counts_of(gate)
    check(c.get(value) == 2, f"{gate} {value} appears {c.get(value)} times, expected 2")
    check(max(v for k, v in c.items() if k != "0.0") <= 2,
          f"{gate} has a value shared by more than two files: {c}")
check(slow_counts.get("0.0") == 4, f"slow at 0.0 in {slow_counts.get('0.0')} files, expected 4")
check(zp_counts.get("0.0") == 4, f"zp at 0.0 in {zp_counts.get('0.0')} files, expected 4")

# -- 7. the logged run and the report agree with the above --------------------
logged = [json.loads(l) for l in
          open("/data/ornith-byte/runs/xgrap.out").read().splitlines() if l.strip()]
check([r["seq"] for r in logged] == [1024, 2048], "xgrap.out lost a sequence length")
check(logged[0]["absent"] == ["bank", "zp"], "xgrap.out absent set changed")
check(logged[0]["zero"] == ["slow"], "xgrap.out zero set changed")
check(logged[1]["absent"] == [] and logged[1]["zero"] == [],
      "xgrap.out reports an absent or zero gate at two tiles")

probe = open("/data/ornith-byte/runs/xgate200.out").read()
check("slow    1.000000 -> 0.993191  moved -0.006809" in probe,
      "the 200-step slow trajectory is not the logged one")
check("bank    1.000000 -> 1.004907  moved +0.004907" in probe,
      "the 200-step bank trajectory is not the logged one")

rep = open("/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md").read()
check("### 100." in rep, "§100 heading missing")
for needle in ("not in graph", "0.106202", "2.734709", "−0.373263",
               "1.004907", "0.993191", "graft_share_of_gap 0.007"):
    check(needle in rep, f"§100 does not carry {needle!r}")
check("**G76**" in rep, "G76 is missing")
check("\u22120.001460" in rep or "-0.001460" in rep, "§100 loses the 5-step move")

if fails:
    print(f"FAIL {len(fails)} of {n}")
    for f in fails:
        print("  " + f)
    sys.exit(1)
print(f"OK {n} checks")
