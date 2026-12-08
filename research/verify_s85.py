"""Verifier for §85: the slow clock was never switched on.

§85 makes four kinds of claim and three of them are checkable without training:
the update schedule (which level fires on which 64-byte tile), the read (a gated
sum over levels with fixed coefficients), the parameter cost (+4.6 % on the base
model, measured by building both), and the level coverage at 2,048 positions
(level 3 never fires, so the 4,096-byte memory is untestable this round). The
fourth -- whether the channel buys reach -- is an arm and not a check.

    REBAR_DEV=cpu python verify_s85.py
"""
from __future__ import annotations

import os
import sys

HERE = "/home/eclipse/Documents/GitHub/rebar"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
os.environ.setdefault("REBAR_DEV", "cpu")
sys.path.insert(0, HERE)
fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (("  " + detail) if detail else ""))
    if not ok:
        fails.append(name)


import torch  # noqa: E402
from v2 import SlowPath  # noqa: E402
import xctx  # noqa: E402

# -- the read coefficients ---------------------------------------------------
sp = SlowPath(d=8, levels=4, branch=4, gdn2=False)
check("read gates are [1, 0.5, 0.25, 0.125]",
      [float(g) for g in sp.gates] == [1.0, 0.5, 0.25, 0.125],
      str([float(g) for g in sp.gates]))
check("four levels, branch 4", (sp.levels, sp.branch) == (4, 4))

# -- the update schedule -----------------------------------------------------
tiles = list(range(32))                       # 32 tiles = 2,048 bytes at 64 B
sched = [sp.level_for(t) for t in tiles]
check("level 0 fires on 24 of 32 tiles", sched.count(0) == 24, str(sched.count(0)))
check("level 1 fires on 6 of 32 tiles", sched.count(1) == 6, str(sched.count(1)))
check("level 2 fires exactly at tiles 15 and 31",
      [t for t in tiles if sched[t] == 2] == [15, 31], str([t for t in tiles if sched[t] == 2]))
check("level 3 never fires below 4,096 bytes",
      sched.count(3) == 0 and [t for t in range(64) if sp.level_for(t) == 3] == [63],
      str([t for t in range(64) if sp.level_for(t) == 3]))
check("30 of 32 tiles are level 0 or 1", sched.count(0) + sched.count(1) == 30)

# -- no decay unless gdn2 ----------------------------------------------------
src = open(f"{HERE}/v2.py").read()
check("the plain rule has no decay term", "mems[lvl] = M + upd" in src)
check("gdn2 is an erase/write sigmoid pair",
      "b_g[:, :, None] * M + w_g[:, :, None] * upd" in src)
check("the read is tanh-limited", "return torch.tanh(self.read_proj(read))" in src)
check("the write value is tanh-limited", "v = torch.tanh(self.wv(z))" in src)

# -- the parameter cost, measured -------------------------------------------
m0 = xctx.build(128, levels=0, gdn2=False)
m1 = xctx.build(128, levels=4, gdn2=False)
m2 = xctx.build(128, levels=4, gdn2=True)
p0 = sum(p.numel() for p in m0.parameters())
p1 = sum(p.numel() for p in m1.parameters())
p2 = sum(p.numel() for p in m2.parameters())
check("base is 8,541,952 with the clock off", p0 == 8541952, str(p0))
check("four projections add 262,144 + 5 gate scalars", p1 - p0 == 262149, str(p1 - p0))
check("gdn2 adds 131,584 more", p2 - p1 == 131584, str(p2 - p1))
check("total is 8,935,685, i.e. +4.6 %", p2 == 8935685 and abs((p2 - p0) / p0 - 0.0461) < 5e-4,
      "%d  %.3f%%" % (p2, 100 * (p2 - p0) / p0))
check("the clock is off in the lean arm", xctx.ARM_OVERRIDES["lean"]["levels"] == 0)
check("xctx exposes the switch", hasattr(xctx, "build"))

# -- the report says the same ------------------------------------------------
low = open(REPORT).read().lower()
for s in ("### 85. the long-context graft was never switched on",
          "64/256/1,024/4,096 bytes",
          "393,733 with gdn-2 on",
          "4.6 %",
          "level 2 fires twice",
          "level 3 never fires at all",
          "mems[lvl] = m + upd",
          "sleep-time",
          "1.14×"):
    txt = s if "1.14" in s or "§" in s else s
    check("report contains: %s" % s[:48], txt in low)
check("§85 names the two arms as a 2x2 on the failing config",
      "levels ∈ {0, 4}" in low and "seq 2,048" in low)

print()
if fails:
    print("%d FAILURES" % len(fails))
    sys.exit(1)
print("verify_s85: all checks pass")
