"""Which part of the graph carries a byte 256 back: attention, or an organ?

The mask gives row 1023 a lookback of about 190 at window 128, yet report §65
measured influence 0.061 at distance 256. One of the two has to be wrong, and
the cheap discriminator is Rebar5.close_gates(): with every organ gate closed the
only path left is attention plus the sinks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xreachtile import build  # noqa: E402

T, READ = 4096, 4095
DIST = (128, 200, 256, 512, 1023, 1280)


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


m = build(128)
m.eval()
print("organ names:", m.organ_names)
print("gate values:", {k: round(float(v), 4) for k, v in m.gates.values().items()})

open_rows = {d: influence(m, d) for d in DIST}
print("\n-- gates as initialised --")
for d, v in open_rows.items():
    print(f"  d {d:5d}  max|dlogit| {v:.6e}")

m.close_gates()
m.eval()
print("\n-- every organ gate closed --")
closed_rows = {d: influence(m, d) for d in DIST}
for d, v in closed_rows.items():
    print(f"  d {d:5d}  max|dlogit| {v:.6e}")

print("\nd       open        closed      ratio")
for d in DIST:
    r = (open_rows[d] / closed_rows[d]) if closed_rows[d] else float("inf")
    print(f"{d:<7d}{open_rows[d]:<12.3e}{closed_rows[d]:<12.3e}{r:<.1f}")
