"""Which slow-clock levels actually write, and at what byte scale.

G70 recorded that only level 0 is ever live in this report, and read the reason
off the sequence lengths: "levels 1, 2 and 3 need 4,096, 16,384 and 65,536
bytes". That is the rule for ``tile 1024`` and it hides the real variable.

``SlowPath.level_for`` assigns a tile a level by ``(tile_idx + 1) % 4**lvl == 0``
taken from the highest level down, so level ``l`` writes on every ``4**l``-th
tile -- in *tiles*, not bytes. The byte scale a level operates on is therefore
``4**l * tile``, and the sequence length needed to reach level ``l`` once is
``4**l * tile`` as well. Tile size sets the clock, and a 2,048-byte example at
``tile 256`` exercises exactly as many levels as an 8,192-byte example at
``tile 1024``.

This probe prints that map for a grid of (tile, seq), and confirms it against a
real forward: `norms() > 0` must hold precisely for the levels the rule assigns
a write, and be zero for the rest. The confirmation matters because the rule is
an assertion about the code, and the norms are an observation of it.

No training: this is an activation fact, not a claim about whether a written
level helps. `xclock --train` style claims need the arm comparison this only
sets up.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6 import Rebar6, PersistentIndex  # noqa: E402
from runv4 import ARMS  # noqa: E402

BRANCH = 4  # SlowPath.branch, the multiplier in 4**lvl


def predicted_counts(n_tiles, levels):
    """Tiles assigned to each level, using SlowPath's own rule.

    Copied rule, not copied code: level_for walks the levels high to low and
    the first one whose period divides the tile index wins, so level 0 takes
    everything no higher level claimed.
    """
    counts = [0] * levels
    for i in range(n_tiles):
        for lvl in range(levels - 1, 0, -1):
            if (i + 1) % (BRANCH ** lvl) == 0:
                counts[lvl] += 1
                break
        else:
            counts[0] += 1
    return counts


def real_bytes(n):
    raw = Path("/data/ornith-byte/corpus/train.bin").read_bytes()
    # Start past the head of the file: the first bytes of a byte-level corpus
    # can be a header or a run of one character, which would make the probe's
    # memory writes depend on that accident rather than on text.
    ids = torch.frombuffer(bytearray(raw[100_000:100_000 + n]), dtype=torch.uint8)
    return ids.long()[None]


def probe(tile, seq, levels=4, d=128, layers=2, seed=0):
    torch.manual_seed(seed)
    heads = max(1, d // 32)
    kw = dict(ARMS["full"])
    kw["levels"] = levels
    model = Rebar6(d=d, layers=layers, heads=heads, tile=tile, **kw).to("cuda").eval()
    for name in model.gates.names if hasattr(model, "gates") else []:
        model.gates.open_(name)
    ids = real_bytes(seq).to("cuda")
    pidx = PersistentIndex(table_bits=16, d=d, device="cuda")
    n_tiles = (seq + tile - 1) // tile
    pred = predicted_counts(n_tiles, levels)
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
    norms = [round(float(x), 6) for x in model.slow.norms()]
    wrote = [i for i, v in enumerate(norms) if v > 0.0]
    expected = [i for i, c in enumerate(pred) if c > 0]
    return {"tile": tile, "seq": seq, "n_tiles": n_tiles,
            "writes_per_level": pred, "norms": norms,
            "planned": expected, "wrote": wrote,
            "agrees": wrote == expected,
            # The byte scale each level operates on: it is rewritten only after
            # 4**lvl tiles, so it holds content from up to that far back.
            "reach_bytes": [BRANCH ** i * tile for i in range(levels)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/ornith-byte/runs/xclock.out")
    ap.add_argument("--grid", default="1024:2048,1024:4096,512:2048,256:2048,256:4096")
    a = ap.parse_args()
    rows = []
    for cell in a.grid.split(","):
        tile, seq = (int(x) for x in cell.split(":"))
        row = probe(tile, seq)
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    bad = [r for r in rows if not r["agrees"]]
    print(json.dumps({"cells": len(rows), "agree": len(rows) - len(bad),
                      "disagree": [{"tile": r["tile"], "seq": r["seq"]}
                                   for r in bad]}), flush=True)


if __name__ == "__main__":
    main()
