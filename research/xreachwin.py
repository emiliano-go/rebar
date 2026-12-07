"""What actually ends the context: the mask, not the carried buffer.

``xreachtile.py`` found that a byte ~1,280 back has zero influence and read that
as a bounded-bandwidth channel. Two things can produce that number, and the
report never separated them:

  * ``v6.forward`` keeps only the last ``win_kv`` (128) keys across a tile join;
  * ``RebarBlock._attn_mask`` additionally clamps every query to
    ``tile_start - window`` — so even keys that survive the buffer are invisible.

Measured here, same weights and same intervention, by turning each knob alone:
``win_kv`` moves nothing, ``window`` moves the wall. Printing in scientific
notation because the difference between 1e-7 and exact 0 is the whole claim.

    REBAR_DEV=cpu python xreachwin.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xreachtile import build, load_trained  # noqa: E402

TILE = 1024
READ = 4095          # last row of tile 3, so the join is three tiles back
DIST = (1023, 1024, 1100, 1151, 1152, 1280, 1536, 2047, 3000)
JSON_OUT = "/data/ornith-byte/runs/reachwin.json"


def influence(model, T, read, d):
    """max|dlogit| at read when the byte at read-d is flipped."""
    torch.manual_seed(1)
    base = torch.randint(2, 256, (1, T))
    with torch.no_grad():
        a = model(base, ids_cpu=base, persistent_index=None)[0][0, read - 1].float()
    hurt = base.clone()
    hurt[0, read - d] = (int(hurt[0, read - d]) + 97) % 256
    with torch.no_grad():
        b = model(hurt, ids_cpu=hurt, persistent_index=None)[0][0, read - 1].float()
    return float((a - b).abs().max())


def rows():
    # untrained at three windows isolates the mask; the trained row is the one
    # section 65 quoted, and the last row isolates the buffer with everything
    # else held fixed.
    yield "untrained_w128", build(128)
    yield "untrained_w128_buf1024", build(128)
    yield "untrained_w512", build(512)
    yield "untrained_w1024", build(1024)
    trained = load_trained()
    yield "trained_w128", trained
    yield "trained_w128_buf1024", trained


def main():
    out = {}
    buf = {"untrained_w128_buf1024": 1024, "trained_w128_buf1024": 1024}
    for name, model in rows():
        model.eval()
        model.win_kv = buf.get(name, 128)
        out[name] = {}
        print(f"\n===== {name} window {model.blocks[0].window} "
              f"win_kv {model.win_kv} =====", flush=True)
        for d in DIST:
            v = influence(model, 4096, READ, d)
            out[name][d] = v
            src = READ - d
            print(f"  d {d:5d} src {src:4d} tile {src // TILE} "
                  f"max|dlogit| {v:.3e}", flush=True)

    names = list(out)
    print("\n===== read 4095 (tile 3, start 3072), max|dlogit| =====")
    print("d      " + "".join(f"{n:<22s}" for n in names))
    for d in DIST:
        print(f"{d:<7d}" + "".join(f"{out[n][d]:<22.3e}" for n in names))
    with open(JSON_OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote", JSON_OUT)


if __name__ == "__main__":
    main()
