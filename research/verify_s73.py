"""Assert section 73: the window is the lever and the carried buffer is not.

Recomputes the mask facts and the influence cells the section prints, and reads
the recorded table for the rest. If this fails, the prose is stale.

Run:  REBAR_DEV=cpu python verify_s73.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402
from v2 import RebarBlock  # noqa: E402
from xreachtile import build  # noqa: E402
from xreachwin import JSON_OUT, influence  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAIL.append(name)


# -- the mask facts ---------------------------------------------------------
check("v2.TILE is 64, so a 1024-row block takes the anchored branch",
      v2.TILE == 64, f"v2.TILE={v2.TILE}")

T = 1024
rows = {}
for window in (128, 256, 1024):
    blk = build(window).blocks[0]
    mask = blk._attn_mask(T, 4 + T, torch.device("cpu"))[0, 0]
    vis = mask[1000].nonzero().flatten()
    local = vis[vis >= 4] - 4
    rows[window] = (int(local.numel()), int(local.min()), int(local.max()))
    print(f"     window {window}: {rows[window]}")

check("window 128 leaves row 1000 169 in-tile columns, oldest 832",
      rows[128] == (169, 832, 1000), str(rows[128]))
check("window 256 leaves row 1000 297 columns, oldest 704",
      rows[256] == (297, 704, 1000), str(rows[256]))
check("window 1024 makes the tile causal: 1001 columns from 0",
      rows[1024] == (1001, 0, 1000), str(rows[1024]))

carried = {}
for window in (128, 1024):
    blk = build(window).blocks[0]
    mask = blk._attn_mask(T, 4 + 128 + T, torch.device("cpu"))[0, 0]
    vis = mask[1000].nonzero().flatten()
    carried[window] = int(((vis >= 4) & (vis < 132)).sum())
check("at window 128 no carried key is visible to row 1000",
      carried[128] == 0, f"{carried[128]}/128")
check("at window 1024 64 of the 128 carried keys are visible",
      carried[1024] == 64, f"{carried[1024]}/128")

# -- the recorded influence tables -----------------------------------------
with open(JSON_OUT) as f:
    table = json.load(f)
want = ["untrained_w128", "untrained_w128_buf1024", "untrained_w512", "untrained_w1024",
        "trained_w128", "trained_w128_buf1024"]
check("the table has the six rows the section quotes", list(table) == want, str(list(table)))

FAR = (1280, 1536, 2047, 3000)
for name in want:
    zeros = all(table[name][str(d)] == 0.0 for d in FAR)
    if name.startswith("untrained_w128") or name.startswith("trained"):
        check(f"{name}: exactly zero at every distance past 1,280", zeros)
    else:
        check(f"{name}: reaches past 1,280 (the window is the lever)", not zeros)

check("untrained window 128 at 1,023 reads 4.329e-05",
      abs(table["untrained_w128"]["1023"] - 4.329e-05) < 5e-8,
      f'{table["untrained_w128"]["1023"]:.4e}')
check("untrained window 1,024 at 1,023 is three orders larger",
      table["untrained_w1024"]["1023"] / table["untrained_w128"]["1023"] > 500,
      f'{table["untrained_w1024"]["1023"] / table["untrained_w128"]["1023"]:.0f}x')
check("untrained window 1,024 still reaches 3,000 while window 128 is zero",
      table["untrained_w1024"]["3000"] > 1e-3 and table["untrained_w128"]["3000"] == 0.0,
      f'{table["untrained_w1024"]["3000"]:.3e}')

ratio = table["untrained_w128_buf1024"]["1023"] / table["untrained_w128"]["1023"] \
    if "untrained_w128_buf1024" in table else None
check("eight times the buffer moves the 1,023 cell by under 2%",
      ratio is not None and abs(ratio - 1.0) < 0.02, f"ratio {ratio:.4f}")

# -- the default buffer is 128 and behaves as 128 ---------------------------
torch.manual_seed(11)
m1 = build(128)
m1.win_kv = 128
m1.eval()
torch.manual_seed(11)
m2 = build(128)
m2.eval()
torch.manual_seed(3)
ids = torch.randint(2, 250, (1, 1088))
with torch.no_grad():
    a = m1(ids, ids_cpu=ids, persistent_index=None)[0]
    b = m2(ids, ids_cpu=ids, persistent_index=None)[0]
check("a model with no win_kv is bit-identical to win_kv 128", torch.equal(a, b))

# -- the open contradiction, and the control that localises it --------------
m = build(128)
m.eval()
d256 = influence(m, 4096, 4095, 256)
check("a byte 256 back moves the logits by 0.061 despite being masked out",
      d256 > 1e-2, f"{d256:.4e}")

orig = RebarBlock._attn_mask


def sinks_only(self, T_, K, device):
    msk = torch.zeros(1, 1, T_, K, dtype=torch.bool)
    msk[..., : self.sinks] = True
    return msk


RebarBlock._attn_mask = sinks_only
try:
    m3 = build(128)
    m3.eval()
    blocked = influence(m3, 4096, 4095, 256)
finally:
    RebarBlock._attn_mask = orig
check("with only the sinks visible the same flip moves nothing: attention carries it",
      blocked == 0.0, f"{blocked:.1e}")

print()
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all checks passed")
