"""Verify §91 against the run log, the model code, and two forward passes.

The claim: `sc2k_plain` (slow clock on, levels 4) reads chance on every line, and
the mechanism is that at `tile 1024` a 2,048-byte example is two tiles, so levels
1-3 never fire — levels 1, 2 and 3 sit at exactly zero on all 43 train lines
because `fresh_mems` starts them at zeros, and the schedule needs 4, 16 and 64
tiles. Level 0 does fire and writes an RMS of 0.028-0.036 without moving the loss.

Everything is recomputed: the loss ladder, the `mem` vector, the parameter delta,
the level schedule, the two forward probes, and the quotes in the section.
"""
import json
import math
import os
import sys

os.environ["REBAR_DEV"] = "cpu"
REBAR = "/home/eclipse/Documents/GitHub/rebar"
ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
R = "/data/ornith-byte/runs"
sys.path.insert(0, REBAR)

check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


def load(name):
    return [json.loads(l) for l in open(f"{R}/{name}.jsonl")]


# ---------------------------------------------------------------- the run log
recs = load("sc2k_plain")
init = recs[0]
final = recs[-1]
train = [r for r in recs if r["stage"] == "train"]
evals = [r for r in recs if r["stage"] == "eval"]

check(init["stage"] == "init" and final["stage"] == "final", "log is not one run")
check(sum(1 for r in recs if r["stage"] == "init") == 1, "more than one init record")
check(sum(1 for r in recs if r["stage"] == "final") == 1, "more than one final record")
check(len(train) == 43, f"expected 43 train lines, got {len(train)}")
check(len(evals) == 3, f"expected 3 periodic evals, got {len(evals)}")

# the arm is the lean arm plus the slow clock and nothing else
for key, want in (("seq", 2048), ("batch", 4), ("dmax", 1900), ("levels", 4),
                  ("gdn2", 0), ("win_kv", 128)):
    check(init[key] == want, f"init {key} is {init[key]}, expected {want}")
LEAN = 8541952
check(init["params"] == 8804101, f"params {init['params']}")
check(init["params"] - LEAN == 262149,
      f"delta {init['params'] - LEAN} is not 262,149")
# four d x d projections plus four read gates plus one graft gate
check(4 * 256 * 256 + 4 + 1 == 262149, "262,149 is not 4*65536 + 4 + 1")

# loss is chance throughout
losses = [r["loss"] for r in train]
check(min(losses) == 3.2106, f"min loss {min(losses)}")
check(max(losses) == 3.3844, f"max loss {max(losses)}")
check(all(3.20 <= v <= 3.40 for v in losses), "a loss left the chance band")
LN26 = math.log(26)
check(abs(LN26 - 3.2581) < 1e-4, f"ln 26 = {LN26}")
check(train[-1]["step"] == 4300, f"last train step {train[-1]['step']}")
check(final["elapsed_s"] == 1505.4, f"elapsed {final['elapsed_s']}")
# the clock is read between steps, so the cap overshoots by one step
check(abs(final["elapsed_s"] - 1500) < 30,
      f"elapsed {final['elapsed_s']} is not a 25-minute cap stop")

# every line carries mem, and levels 1-3 are exactly zero
for r in train:
    check("mem" in r, f"step {r['step']} has no mem field")
    mem = r["mem"]
    check(len(mem) == 4, f"step {r['step']} mem has {len(mem)} levels")
    check(mem[1] == 0.0 and mem[2] == 0.0 and mem[3] == 0.0,
          f"step {r['step']}: levels 1-3 not zero: {mem}")
    check(0.0279 <= mem[0] <= 0.0359, f"step {r['step']}: level 0 rms {mem[0]}")
check(train[0]["mem"][0] == 0.0296, f"first line rms {train[0]['mem'][0]}")
check(train[-1]["mem"][0] == 0.0317, f"last line rms {train[-1]['mem'][0]}")

# exact is zero at all eight distances, at every eval and at the end
DISTS = ("32", "96", "192", "384", "704", "1024", "1536", "1900")
for r in evals + [final]:
    for d in DISTS:
        check(r["acc"][d] == 0.0, f"{r['stage']} {r.get('step')} distance {d} is {r['acc'][d]}")

# ------------------------------------------------------------- the mechanism
from v2 import SlowPath  # noqa: E402

sp = SlowPath(8, levels=4)
check([sp.level_for(t) for t in range(4)] == [0, 0, 0, 1], "level schedule over 4 tiles")
check(sp.level_for(15) == 2, "tile 15 is not level 2")
check(sp.level_for(63) == 3, "tile 63 is not level 3")
check(sp.level_for(1) == 0, "tile 1 is not level 0")
check(list(sp.gates.detach().numpy()) == [1.0, 0.5, 0.25, 0.125], "gates changed")
# the byte counts the section quotes
check([1024 * 4 ** l for l in (1, 2, 3)] == [4096, 16384, 65536],
      "the level byte thresholds are not 4096/16384/65536")
# a 2,048-byte example is two tiles, so the largest tile index is 1
check(2048 // 1024 == 2 and (2048 // 1024) - 1 == 1, "2048 bytes is not 2 tiles")

src_v2 = open(f"{REBAR}/v2.py").read()
check("torch.zeros(B, self.d, self.d" in src_v2, "fresh_mems no longer zero-initialises")
check("(tile_idx + 1) % (self.branch ** lvl) == 0" in src_v2, "level_for modulus changed")

# the two forward probes: 1 tile leaves levels 1-3 silent, 4 tiles fires level 1
import torch  # noqa: E402
import xcode  # noqa: E402


def probe(seq, levels=4):
    torch.manual_seed(0)
    m = xcode.build(levels=levels)
    m.eval()
    with torch.no_grad():
        xcode.forward(m, torch.randint(1, 200, (1, seq)))
    return m, (m.slow.norms() if m.slow is not None else None)


_, n1 = probe(1024)
check(n1[1] == 0.0 and n1[2] == 0.0 and n1[3] == 0.0, f"1 tile fired a level: {n1}")
check(n1[0] > 0.0, "level 0 did not write at one tile")
_, n4 = probe(4096)
check(n4[1] > 0.0, f"level 1 did not fire at 4 tiles: {n4}")
check(n4[2] == 0.0 and n4[3] == 0.0, f"levels 2-3 fired early: {n4}")
_, n0 = probe(1024, levels=0)
check(n0 is None, "levels 0 still builds a slow path")

src_x = open(f"{REBAR}/xcode.py").read()
check('ap.add_argument("--levels"' in src_x, "xcode.py has no --levels")
check('ap.add_argument("--gdn2"' in src_x, "xcode.py has no --gdn2")
check('rec["mem"] = model.slow.norms()' in src_x, "xcode.py does not log mem")
check('kw["levels"] = levels' in src_x, "build() does not pass levels")

# ------------------------------------------------------------------- the text
report = open(f"{ROOT}/report.md").read()
check("### 91." in report, "no section 91")
sec = report[report.index("### 91."):report.index("### 92.")]
for q in ("8,804,101", "8,541,952", "262,149", "4,300", "1,505.4",
          "3.2106", "3.3844", "3.2581", "0.0279", "0.0359", "0.0296", "0.0317",
          "4,096", "16,384", "65,536", "0.0150", "0.0152", "[0.0296, 0.0, 0.0, 0.0]",
          "[0.0317, 0.0, 0.0, 0.0]", "43 train lines", "slow_sc16k_off", "slow_sc16k_on",
          "5.6 GiB", "7.67 GiB", "slow_sc8k_off", "slow_sc8k_on", "8,192",
          "2.8 GiB", "8 tiles", "2,000 steps", "1,000 at 16,384"):
    check(q in sec, f"section does not quote {q}")
# the section must not claim an improvement it does not have
check("It does not, and the reason is mechanical rather than statistical" in sec,
      "section lost its null framing")
check("no number in this file has ever had level 1, 2 or 3 live" in sec,
      "section lost the scope claim")
check(report.index("### 90.") < report.index("### 91."), "section 91 is out of order")
check(report.index("### 91.") < report.index("- **G73**"), "section 91 is after the gap list")
check("- **G70** (open, redesigned by §91" in report, "G70 was not redesigned")

print(f"OK {check_n} checks")
