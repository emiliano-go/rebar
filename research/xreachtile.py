"""How far back does one byte reach? Measured by intervention, inside and across tiles.

v6.forward loops over tiles of 1024 and calls the block with at most one tile, so
inside a tile the mask is a plain causal triangle (v2.RebarBlock._attn_mask). Across
a tile boundary only the last 128 keys are carried, but those keys are
*contextualised* — every one of them already summarises everything before it — so
the channel is bounded bandwidth, not a cutoff. This prints the decay curve.

Read position is fixed; the source byte moves. A masked source gives exactly 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

TILE = 1024
DIST = (16, 32, 64, 128, 256, 512, 768, 1023, 1024, 1280, 2047, 3000, 4000)


def build(window=128):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    torch.manual_seed(0)
    m = Rebar6(d=256, layers=8, heads=8, window=window, tile=TILE, **kw)
    torch.nn.init.normal_(m.emb.weight, std=0.02)
    return m.eval()


def sweep(model, T, read, dists=DIST, tag=""):
    """Returns {distance: max|dlogit|} so a verifier can assert the numbers."""
    torch.manual_seed(1)
    base = torch.randint(2, 256, (1, T))
    with torch.no_grad():
        a = model(base, ids_cpu=base, persistent_index=None)[0][0, read - 1].float()
    print(f"{tag}T={T} read {read} (tile {read // TILE})")
    out = {}
    for d in dists:
        src = read - d
        if src < 0:
            continue
        hurt = base.clone()
        hurt[0, src] = (int(hurt[0, src]) + 97) % 256
        with torch.no_grad():
            b = model(hurt, ids_cpu=hurt, persistent_index=None)[0][0, read - 1].float()
        out[d] = float((a - b).abs().max())
        cross = "across" if (src // TILE) != (read // TILE) else "inside"
        print(f"  d {d:5d}  {cross:6s}  max|dlogit| {out[d]:.6f}")
    return out


def load_trained(path="/data/ornith-byte/runs/final_ts.pt"):
    """The trained lean model, so the same probe can settle G59."""
    import json  # noqa: PLC0415

    m = build(128)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"loaded {path}: {len(sd)} tensors, missing {len(missing)}, "
          f"unexpected {len(unexpected)}", flush=True)
    if missing or unexpected:
        print("  missing", missing[:6], "unexpected", unexpected[:6], flush=True)
    return m.eval()


def main():
    m = build(128)
    # 768 tokens is one tile: the mask is fully causal, so distance is free
    sweep(m, 768, 767, (16, 64, 128, 300, 512, 700, 766), "one tile  ")
    # 4096 tokens is four tiles: only the last 128 keys cross each join
    sweep(m, 4096, 4095, DIST, "four tiles")
    # same sequence length, read inside tile 1 instead of tile 3
    sweep(m, 4096, 1500, DIST, "four tiles")
    # G59: the trained checkpoint on a single tile, where xneedle saw exact zeros
    sweep(load_trained(), 1024, 1023, (128, 200, 300, 512, 768, 1000), "trained   ")


if __name__ == "__main__":
    main()
