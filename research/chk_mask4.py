"""Which mask does the forward actually apply at the row that matters?

``chk_mask3`` left a contradiction: a byte 256 back moves the logits 0.061
while row 1022 of a 1024 tile should only see columns 832..1022, and the
sinks-only control proves attention carries the byte (it goes to exactly 0).
So either the call is not the (T=1024, K=1152) I assumed, or the row that is
read is not the row I computed the bound for.

This records the real call: T, K, the sinks/window in force, how many times
each block runs, and the exact column indices visible to the last row. Then it
prints the distance of the farthest visible content column, which is the only
number the report needed in the first place.

    REBAR_DEV=cpu python chk_mask4.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402
from xreachtile import build  # noqa: E402

T, READ = 4096, 4095
calls = []

orig_mask = v2.RebarBlock._attn_mask


def spy(self, Tm, K, device):
    m = orig_mask(self, Tm, K, device)
    bw = K - self.sinks - Tm
    k = (Tm, K, bw, self.window, int(m.sum()))
    if k not in calls:
        calls.append(k)
    return m


v2.RebarBlock._attn_mask = spy
try:
    model = build(128)
    model.eval()
    torch.manual_seed(1)
    base = torch.randint(2, 256, (1, T))
    with torch.no_grad():
        model(base, ids_cpu=base, persistent_index=None)
    tile = getattr(model, "tile", None)
    print(f"model.tile {tile}  v2.TILE {v2.TILE}  layers {len(model.blocks)}")
    print("calls (T, K, carried, window, visible cells, layer):")
    for c in calls[:6]:
        print("  ", c)
    if len(calls) > 6:
        print("   ... total distinct", len(calls))

    # the row that was read: local index inside its tile
    t0 = ((READ - 1) // tile) * tile
    row = (READ - 1) - t0
    print(f"\nread row global {READ - 1} -> tile start {t0} local row {row}")
    for Tm, K, bw, win, cells in calls:
        if Tm == tile:
            blk = model.blocks[0]
            m = orig_mask(blk, Tm, K, torch.device("cpu"))[0, 0]
            vis = m[row].nonzero().flatten()
            S = blk.sinks
            layer = 0
            content = [int(j) - (S + bw) for j in vis.tolist() if j >= S]
            print(f"  layer {layer}: T {Tm} K {K} carried {bw} window {win}")
            print(f"    visible content q (min..max) "
                  f"{min(content)}..{max(content)}  n {len(content)}")
            print(f"    farthest distance behind row: {row - min(content)}")
            print(f"    is local 767 visible: {767 in content} "
                  f"(distance 256 = {row - 767})")
            break
finally:
    v2.RebarBlock._attn_mask = orig_mask
