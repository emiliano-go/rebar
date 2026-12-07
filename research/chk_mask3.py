"""With attention fully blocked, is there still influence at distance 256?

The mask blocks a byte 256 back from the read row, yet it moves the logits by
0.061. Either the mask the forward applies is not the one that was captured, or
something outside attention carries the byte. Allowing only the four sinks
removes attention from the question without touching the rest of the graph.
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
DIST = (128, 200, 256, 512, 1023)


def influence(model, d):
    torch.manual_seed(1)
    base = torch.randint(2, 256, (1, T))
    with torch.no_grad():
        a = model(base, ids_cpu=base, persistent_index=None)[0][0, READ - 1].float()
    hurt = base.clone()
    hurt[0, READ - d] = (int(hurt[0, READ - d]) + 97) % 256
    with torch.no_grad():
        b = model(hurt, ids_cpu=hurt, persistent_index=None)[0][0, READ - 1].float()
    return float((a - b).abs().max())


model = build(128)
model.eval()
print("normal mask:")
for d in DIST:
    print(f"  d {d:5d} {influence(model, d):.6e}")

orig = v2.RebarBlock._attn_mask


def sinks_only(self, T_, K, device):
    m = torch.zeros(1, 1, T_, K, dtype=torch.bool)
    m[..., : self.sinks] = True
    return m


v2.RebarBlock._attn_mask = sinks_only
try:
    model2 = build(128)
    model2.eval()
    print("\nsinks only (attention cannot see any input position):")
    for d in DIST:
        print(f"  d {d:5d} {influence(model2, d):.6e}")
finally:
    v2.RebarBlock._attn_mask = orig
