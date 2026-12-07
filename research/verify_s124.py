"""Verify that position-local values are admitted at EVERY valid position.

This guards a silent 22 % loss. The store's admission rule used to be
`(local % TILE) >= 15`, which is correct for TILE-SUMMARY values: those reach
into the previous 64-block, so their first fifteen positions are unusable. A
position-local value has no such problem, but it inherited the rule, so exactly
15 of every 64 positions were dropped -- 76.6 % stored. That is the 22 % of
facts which never reached the index and the reason `seen` saturated at 0.781 on
a 1 MiB document.

The check is arithmetic rather than behavioural at the top level: for a chunk of
1,024 positions, exactly 1,009 of them have a real (non-sentinel) key, and all
1,009 must reach the store. Anything less is the bug returning.
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from runwide import ARM_OVERRIDES      # noqa: E402
from v6 import Rebar6, PersistentIndex  # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


T, ORDER = 1024, 16
torch.manual_seed(0)
model = Rebar6(d=64, layers=2, heads=2, tile=1024,
              **ARM_OVERRIDES["lean"]).to("cpu").eval()
model.use_index = True
model.index_val = "byte"
model.key_order = ORDER
model.index_w = 100.0

pi = PersistentIndex(table_bits=12, d=1, device="cpu")
seen_positions = set()
_orig = pi.store


def _hook(keys, snapshots, positions=None):
    _orig(keys, snapshots, positions)
    if positions is not None:
        seen_positions.update(int(p) for p in positions.tolist())


pi.store = _hook

ids = (torch.arange(T, dtype=torch.long) % 40 + 33).reshape(1, T)
with torch.no_grad():
    model(ids, ids_cpu=ids, persistent_index=pi)

valid = T - 1 - (ORDER - 1)      # 1008: p >= 15 and p+1 < T
check(len(seen_positions) == valid,
      "every valid position must reach the store: expected %d, got %d "
      "(a shortfall near 15/64 of the chunk is the old tile-summary rule)"
      % (valid, len(seen_positions)))
check(min(seen_positions) == ORDER - 1,
      "the first admitted position must be %d, got %d"
      % (ORDER - 1, min(seen_positions)))
check(max(seen_positions) == T - 2,
      "the last admitted position must be %d (its next byte is inside the "
      "chunk), got %d" % (T - 2, max(seen_positions)))

# and the sentinel rule itself: no admitted position may carry a -1 key
keys = model.pack_keys(ids)
check(int((keys[0, min(seen_positions):max(seen_positions) + 1] == -1).sum()) == 0,
      "an admitted position must never carry a sentinel key")

# ------------------------------------------------------------- the source rule
v6 = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
branch = v6[v6.index('if mode in ("next", "logit", "byte"):'):]
branch = branch[:branch.index("elif (t1 - t0) % TILE == 0")]
check("sel = torch.arange(t1 - t0, device=dev)" in branch,
      "the position-local branch must enumerate all positions, not keep")
check("keep.nonzero" not in branch,
      "the position-local branch must NOT use the tile-summary admission mask")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
