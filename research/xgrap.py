"""Which graft gates receive a gradient, by how many tiles a sample spans.

Every graft in ``Rebar6.forward`` writes its summary *after* the blocks of the
current tile have run and is read back at the *next* tile of the same call:

* the bank is concatenated from ``z`` at ``v6.py:270`` and handed to the blocks
  as ``bank=``, so it can only be consumed by a later tile;
* the slow read vector is produced by ``self.slow.step`` after the blocks and
  added at the top of the next tile (``v6.py:194``);
* ``z``, gated by ``zp``, is the input to both of those.

At ``seq == tile`` there is exactly one tile, so all three writes land after the
last block pass and nothing inside the sample reads them. The cross-call path
exists but is detached by design (``state_out``, ``v6.py:299``), so it cannot
carry gradient into those gates either.

This measures, per gate: the raw gradient at a fully open gate, or that the
parameter is not in the graph at all. ``probe_gategrad.py`` asks the same
question for the trainer's own recipe with AdamW movement; this one is the
small deterministic version the verifier can afford to run.

Run: python rebar/xgrap.py [--seq 1024,2048] [--batch 2]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from runv4 import ARMS, plant_random_repeats  # noqa: E402
from v6 import Rebar6, PersistentIndex, arch_from_state  # noqa: E402

OUT = "/data/ornith-byte/runs/xgrap.out"
# The reference operating point for the *structure* question.  These weights do
# not model the corpus well -- final_ts scores 13.63 nats on 2,048-byte val
# windows where ab_lean256 scores 0.3436 -- but which gates are in the graph is
# decided by the forward pass, not by how good the weights are, and the
# magnitudes below stay reproducible only if the checkpoint does.  Pass
# --init to measure the same graph on a model that does model the corpus.
INIT = "/data/ornith-byte/runs/final_ts.pt"


def build(dev, ckpt=None, d=None, layers=None, tile=1024):
    ckpt = INIT if ckpt is None else ckpt
    state = torch.load(ckpt, map_location=dev, weights_only=False)["model"]
    # Width and depth come from the tensors unless a caller forces them, so
    # --init accepts a checkpoint of any size in the family instead of only the
    # d=256 ones.
    arch = arch_from_state(state)
    if d is not None:
        arch.update(d=d, heads=max(1, d // 32))
    if layers is not None:
        arch["layers"] = layers
    model = Rebar6(**arch, tile=tile, **ARMS["full"]).to(dev)
    missing, _ = model.load_state_dict(state, strict=False)
    print(f"[xgrap] loaded {ckpt}: d={arch['d']} layers={arch['layers']} "
          f"heads={arch['heads']}, {len(missing)} graft keys at init, "
          f"tile {tile}", flush=True)
    return model


def grads_at(model, dev, seq, batch, seed=3):
    rng = np.random.default_rng(seed)
    base = torch.randint(0, 256, (batch, seq),
                         generator=torch.Generator().manual_seed(seed))
    ids = plant_random_repeats(base, rng, 0.5).to(dev)
    pidx = PersistentIndex(table_bits=18, d=model.d, device=dev)

    model.close_gates()
    for n in model.gates.names:
        model.gates.set_value(n, 1.0)
    model.zero_grad(set_to_none=True)

    # Two passes: the first fills the index, the second reads from it, which is
    # the state a training step after warm-up sees.  Scoring the first pass
    # alone would report the index gate as zero whatever the sequence length,
    # because an empty store returns nothing anyone can differentiate.
    def scorable():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        lg = out[0] if isinstance(out, tuple) else out
        return F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(),
                               ids[:, 1:].reshape(-1))

    scorable().backward()
    model.zero_grad(set_to_none=True)
    loss = scorable()
    loss.backward()

    g = {}
    for n in model.gates.names:
        p = model.gates.get_parameter(n)
        g[n] = None if p.grad is None else float(p.grad)
    return float(loss.detach()), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="1024,2048")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--init", default=INIT)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build(dev, a.init)
    model.eval()

    lines = []
    for seq in [int(s) for s in a.seq.split(",")]:
        loss, g = grads_at(model, dev, seq, a.batch)
        rec = {"event": "gate_grad", "seq": seq, "tiles": seq // model.tile,
               "loss": round(loss, 4),
               "grads": {k: (None if v is None else round(v, 6)) for k, v in g.items()},
               "absent": [k for k, v in g.items() if v is None],
               "zero": [k for k, v in g.items() if v is not None and v == 0.0]}
        lines.append(json.dumps(rec))
        print(lines[-1], flush=True)

    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[xgrap] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
