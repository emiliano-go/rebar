"""Where in the gate range does the organ set actually help?

``xgrap`` says which gates receive a gradient by sample length.  It does not
say whether the organs *help* at the value the optimiser would pick.  This
sweeps a common gate value on real validation windows and reports CE, so the
question G76 asks -- do the organs earn their parameters -- is one curve
instead of an argument.

Two sweeps, because they answer different questions:

* ``all`` sets every gate to ``g``.  If CE is monotone rising, the organ set is
  noise at every value; if it dips below ``g = 0``, the organs carry signal and
  the best value is interior, which is why a saturated gate at 0.0 and one at
  2.73 are both stable in the checkpoint census.
* ``one`` opens a single organ at a time, the rest closed, so a dip can be
  attributed.

The organ weights are whatever the checkpoint carries.  Every checkpoint in
the lineage carries constructor-initialised organ weights, because §100 shows
the gates never opened during training -- that is the finding this curve is
measuring around, not an accident of the script.

Run: python rebar/xgate_sweep.py [--n 8] [--out /data/ornith-byte/runs/xgate_sweep.out]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from byte_agent.shards import TargetDataset  # noqa: E402
from runv4 import ARMS  # noqa: E402
from v6 import Rebar6, PersistentIndex, arch_from_state  # noqa: E402

OUT = "/data/ornith-byte/runs/xgate_sweep.out"
VAL_DIR = "/data/ornith-byte/targets/val-full"
# The organ arm, loaded from a lean checkpoint: the base weights come from the
# checkpoint and the organ tensors keep their constructor initialisation, which
# is the state every checkpoint in the lineage is in (§100).
INIT = "/data/ornith-byte/ab_lean256.pt"
GRID = (0.0, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0)


def val_windows(seq, n):
    """Real validation windows, not planted repeats.

    A synthetic byte stream scores every organ against noise, which hides the
    small effect an untrained organ has on language modelling.  The class is
    chosen from the manifest exactly as ``runwide.open_ds`` does: a shard tree
    that does not announce ``plain-symbols-v1`` carries teacher targets, and
    reading it as plain symbols returns bytes that score near random.
    """
    from textshards import PlainDataset

    fmt = json.loads((Path(VAL_DIR) / "manifest.json").read_text()).get("format", "")
    cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
    ds = cls(VAL_DIR, seq_len=seq)
    return [torch.as_tensor(ds[i % len(ds)][0])[None] for i in range(n)]


def ce_at(model, wins, pidx):
    tot = 0.0
    with torch.no_grad():
        for ids in wins:
            ids = ids.to(next(model.parameters()).device)
            out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
            lg = out[0] if isinstance(out, tuple) else out
            tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(),
                                         ids[:, 1:].reshape(-1)))
    return tot / len(wins)


def set_gates(model, value, only=None):
    model.close_gates()
    for n in model.gates.names:
        if only is None or n == only:
            model.gates.set_value(n, value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="validation windows per point")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--init", default=INIT)
    ap.add_argument("--scramble", action="store_true",
                    help="replace every organ tensor with a fresh constructor "
                         "draw, keeping the base transformer and the gates: "
                         "supplies the control for 'the gain is the organ "
                         "content' against 'the gain is the extra path'")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    state = torch.load(a.init, map_location=dev, weights_only=False)["model"]
    arch = arch_from_state(state)
    model = Rebar6(**arch, tile=a.tile, **ARMS["full"]).to(dev)
    missing, _ = model.load_state_dict(state, strict=False)
    if a.scramble:
        # Same shapes, same constructor distribution, none of the training: if
        # this curve matches the trained one, the gain was the extra residual
        # path and not what the organs learned.
        torch.manual_seed(1234)
        fresh = Rebar6(**arch, tile=a.tile, **ARMS["full"]).state_dict()
        base = ("emb.", "blocks.", "norm.", "pc_head.", "gates.")
        with torch.no_grad():
            own = model.state_dict()
            for k, v in fresh.items():
                if k.startswith(base) or k not in own:
                    continue
                own[k].copy_(v)
    model.eval()
    pidx = PersistentIndex(table_bits=18, d=model.d, device=dev)
    wins = val_windows(a.seq, a.n)
    names = list(model.gates.names)
    lines = []

    def emit(rec):
        lines.append(json.dumps(rec))
        print(lines[-1], flush=True)

    emit({"event": "init", "ckpt": a.init, "missing_keys": len(missing),
          "arch": arch, "scrambled": bool(a.scramble),
          "params": sum(p.numel() for p in model.parameters()),
          "gates": {n: round(float(model.gates.get_parameter(n)), 6) for n in names}})

    closed = None
    all_sweep = []
    for g in GRID:
        set_gates(model, g)
        ce = ce_at(model, wins, pidx)
        if g == 0.0:
            closed = ce
        all_sweep.append({"g": g, "val_ce": round(ce, 6),
                          "delta_vs_closed": None if closed is None else round(ce - closed, 6)})
    emit({"event": "sweep", "mode": "all", "seq": a.seq, "n": a.n,
          "points": all_sweep,
          "closed_ce": round(closed, 6),
          "best": min(all_sweep, key=lambda p: p["val_ce"])})

    for name in names:
        row = []
        for g in (0.1, 0.25, 1.0):
            set_gates(model, g, only=name)
            row.append({"g": g, "val_ce": round(ce_at(model, wins, pidx), 6)})
        best = min(row, key=lambda p: p["val_ce"])
        emit({"event": "sweep_one", "organ": name, "closed_ce": round(closed, 6),
              "points": row,
              "delta_vs_closed": round(best["val_ce"] - closed, 6)})

    set_gates(model, 0.0)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[xgate_sweep] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
