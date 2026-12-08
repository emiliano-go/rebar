"""The mask the forward actually uses, for the tile the read sits in.

chk_mask.py built the mask by hand and got a 168-position lookback, yet the model
shows 0.061 influence at distance 256 with every graft gate closed. So either the
hand-built mask is not the one used, or the source column is visible for a reason
I have not found. This records the real masks and asks the question directly:
is the flipped byte in the mask for the read row?
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402
from xreachtile import build  # noqa: E402

T, READ, DIST = 4096, 4095, 256
captured = []
orig = v2.RebarBlock._attn_mask


def spy(self, T_, K, device):
    m = orig(self, T_, K, device)
    captured.append((T_, K, self.window, m))
    return m


v2.RebarBlock._attn_mask = spy
try:
    model = build(128)
    model.eval()
    torch.manual_seed(1)
    base = torch.randint(2, 256, (1, T))
    with torch.no_grad():
        model(base, ids_cpu=base, persistent_index=None)
    shapes = sorted({(t, k) for t, k, _w, _m in captured})
    print("mask shapes used:", shapes, "windows:", sorted({w for *_x, w in [(t, k, w) for t, k, w, _ in captured]}))
    last = [c for c in captured if c[0] == 1024][-1]
    Tt, K, win, mask = last
    carried = K - Tt - 4
    print(f"last tile: T {Tt} K {K} carried {carried} window {win} mask {tuple(mask.shape)}")
    src_local = (READ - DIST) % 1024
    row = 1022
    col = 4 + carried + src_local
    print(f"read row {row} (abs {READ - 1}), src abs {READ - DIST} -> local {src_local}, col {col}")
    print("visible?", bool(mask[0, 0, row, col]))
    vis = mask[0, 0, row].nonzero().flatten()
    local_vis = vis[vis >= 4 + carried] - (4 + carried)
    print(f"row {row} sees {local_vis.numel()} local columns, "
          f"range {int(local_vis.min())}..{int(local_vis.max())}")
finally:
    v2.RebarBlock._attn_mask = orig
