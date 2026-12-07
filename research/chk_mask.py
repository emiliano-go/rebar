"""Is one tile's attention a causal triangle, or a sliding window?

xreachtile.py's docstring says "inside a tile the mask is a plain causal triangle
(v2.RebarBlock._attn_mask)". That branch is only taken when T <= v2.TILE. This
prints v2.TILE and how far back row 1000 can actually look, for each window.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402
from xreachtile import build  # noqa: E402

print("v2.TILE", v2.TILE)
T = 1024
for window in (128, 256, 1024):
    m = build(window)
    blk = m.blocks[0]
    K = 4 + T                          # sinks + no carried + local
    mask = blk._attn_mask(T, K, torch.device("cpu"))[0, 0]
    row = 1000
    vis = mask[row].nonzero().flatten()
    local = vis[vis >= 4] - 4          # in-tile positions
    print(f"window {window:4d}: row {row} sees {local.numel()} in-tile positions, "
          f"oldest {int(local.min())} (lookback {row - int(local.min())}), "
          f"newest {int(local.max())}")

# and the same question for a row in the middle of the second tile, with a
# carried buffer of 128 keys on the left
for window in (128, 1024):
    m = build(window)
    blk = m.blocks[0]
    K = 4 + 128 + T
    mask = blk._attn_mask(T, K, torch.device("cpu"))[0, 0]
    row = 1000
    vis = mask[row].nonzero().flatten()
    carried = vis[(vis >= 4) & (vis < 132)]
    print(f"window {window:4d}: row {row} sees {carried.numel()}/128 carried keys")
