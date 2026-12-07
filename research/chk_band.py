"""Does the new ``anchor_mode="row"`` give the strict band it claims?

§75 measured the default geometry as a staircase: reach sawtooths between
`window` and `window + 64` because the anchor moves every 64 rows. The knob
added to `v2.RebarBlock._attn_mask` is meant to make the band uniform, so the
arm `ctx_band128` can ask whether irregularity or reach is what a trained model
cares about. This checks the geometry before any GPU is spent, and checks the
default is untouched.

    REBAR_DEV=cpu python chk_band.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2  # noqa: E402
from xreachtile import build  # noqa: E402

JSON_OUT = "/data/ornith-byte/runs/band.json"
ROWS = (0, 63, 64, 127, 128, 512, 1000, 1022, 1023)


def reach_by_row(mode, window=128, T=1024, bw=128):
    model = build(window)
    blk = model.blocks[0]
    if mode != "block64":
        blk.anchor_mode = mode
    S = blk.sinks
    K = T + bw + S
    m = v2.RebarBlock._attn_mask(blk, T, K, torch.device("cpu"))[0, 0]
    out = {}
    for r in ROWS:
        vis = m[r].nonzero().flatten().tolist()
        content = [j - (S + bw) for j in vis if j >= S]
        out[r] = {"reach": r - min(content), "carried": sum(1 for q in content if q < 0),
                  "cols": len(content)}
    return out


def main():
    res = {}
    for mode in ("block64", "row"):
        res[mode] = reach_by_row(mode)
        print(f"\nanchor_mode {mode}")
        print(f"{'row':>5} {'reach':>6} {'carried':>8} {'cols':>6}")
        for r, v in res[mode].items():
            print(f"{r:>5} {v['reach']:>6} {v['carried']:>8} {v['cols']:>6}")
    with open(JSON_OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("\nwrote", JSON_OUT)


if __name__ == "__main__":
    main()
