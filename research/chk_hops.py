"""G65: the mask is a staircase, not a band, so depth multiplies reach.

``chk_mask4`` settled what the mask really is. Row 1022 of a 1024 tile sees
columns 832..1022 — 767 is outside by 65 columns. Yet flipping the byte at 767
moves row 1022's logits by 6e-2, and the sinks-only control proves attention
carries it (exactly 0 with attention cut).

The mechanism is that the anchor is per 64-row block, not per tile:
``anchor = 64 * (i // 64)``. So row 767 is visible to rows 768..895, and row 895
is visible to row 1022 at the next layer. The staircase advances the reach by
about ``window + 64`` per layer, so a stack of L layers reaches roughly
``L * (window + 64)`` bytes, with influence decaying at each hop.

Falsifiable prediction: cut the depth and the reach must shrink roughly in
proportion, and no single-hop path may exceed ``window + 64``. Measured here by
truncating ``model.blocks`` and repeating the same intervention, same seed.

    REBAR_DEV=cpu python chk_hops.py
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

T, READ = 4096, 4095
DIST = (190, 192, 256, 320, 384, 512, 768, 1023, 1152, 1280, 1400)
DEPTHS = (1, 2, 4, 8)
JSON_OUT = "/data/ornith-byte/runs/hops.json"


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


def staircase(model):
    """Per-row view of the real mask for the last tile: reach and carried keys."""
    t0 = READ - 1
    row = t0 % 1024
    K = 1024 + 128 + model.blocks[0].sinks
    m = v2.RebarBlock._attn_mask(model.blocks[0], 1024, K, torch.device("cpu"))[0, 0]
    S = model.blocks[0].sinks
    bw = K - S - 1024
    out = []
    for r in (0, 63, 64, 127, 128, 512, 1000, 1022, 1023):
        vis = m[r].nonzero().flatten().tolist()
        content = [j - (S + bw) for j in vis if j >= S]
        carried = sum(1 for q in content if q < 0)
        out.append({"row": r, "reach": r - min(content), "carried": carried,
                    "cols": len(content)})
    return row, out


def main():
    res = {}
    row, table = staircase(build(128))
    print(f"last-tile row read: {row}; carried keys are q in [-128,-1]")
    print(f"{'row':>5} {'reach':>6} {'carried':>8} {'cols':>6}")
    for t in table:
        print(f"{t['row']:>5} {t['reach']:>6} {t['carried']:>8} {t['cols']:>6}")
    res["staircase"] = table

    print("\nmax|dlogit| at the read row, by stack depth")
    header = "depth " + "".join(f"{d:>12d}" for d in DIST)
    print(header)
    for depth in DEPTHS:
        model = build(128)
        model.blocks = model.blocks[:depth]
        model.eval()
        vals = {}
        for d in DIST:
            vals[d] = influence(model, d)
        res[f"depth{depth}"] = vals
        print(f"{depth:>5} " + "".join(f"{vals[d]:>12.3e}" for d in DIST), flush=True)

    Path(JSON_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(JSON_OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("\nwrote", JSON_OUT)


if __name__ == "__main__":
    main()
