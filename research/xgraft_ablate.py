"""Which switches separate the "full" arm from the "lean" one without a gate?

The graft experiment's claim is that the grafts earn their parameters.  That
comparison is only about grafts if ``full`` and ``lean`` differ *only* in
switches a learned gate multiplies.  ``runv4.ARMS`` says they differ in six:

    levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True

Three of those are gated by name in ``Rebar6`` (``bank``, ``moe``, ``zp``).  The
others change the block stack, so this measures CE with every gate at zero and
one switch at a time flipped, against the lean arm.  A variant that is not
equal to the lean arm with the gates shut is an ungated difference, and any
full-vs-lean comparison inherits it.

Run: python rebar/xgraft_ablate.py [--n 6] [--seq 2048]
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from byte_agent.shards import TargetDataset  # noqa: E402
from runv4 import ARMS  # noqa: E402
from v6 import Rebar6, PersistentIndex  # noqa: E402

OUT = "/data/ornith-byte/runs/xgraft_ablate_ts.out"
INIT = "/data/ornith-byte/runs/final_ts.pt"
VAL_DIR = "/data/ornith-byte/targets/val-full"

LEAN = dict(levels=0, use_index=False, exact_every=0, zp=False, moe=False)
LEAN.update(dict(gdn2=False))
FULL = dict(ARMS["full"])


def variants():
    out = [("lean", dict(LEAN))]
    out.append(("full_gates_closed", dict(FULL)))
    for switch, off in (("levels", 0), ("gdn2", False),
                        ("use_index", False), ("exact_every", 0)):
        v = dict(FULL)
        v[switch] = off
        out.append((f"full_minus_{switch}", v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = TargetDataset(VAL_DIR, seq_len=a.seq)
    wins = [torch.as_tensor(ds[i % len(ds)][0])[None].to(dev) for i in range(a.n)]
    prev = torch.load(INIT, map_location=dev, weights_only=False)["model"]

    lines = []
    for name, kw in variants():
        torch.manual_seed(0)
        model = Rebar6(d=256, layers=8, heads=8, tile=1024, **kw).to(dev)
        missing, unexpected = model.load_state_dict(prev, strict=False)
        if hasattr(model, "gates") and model.gates.names:
            model.close_gates()
        model.eval()
        pidx = PersistentIndex(table_bits=18, d=256, device=dev)
        tot = 0.0
        with torch.no_grad():
            for ids in wins:
                out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
                lg = out[0] if isinstance(out, tuple) else out
                tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(),
                                             ids[:, 1:].reshape(-1)))
        rec = {"event": "variant", "name": name, "switches": kw,
               "params": sum(p.numel() for p in model.parameters()),
               "gates_closed": True,
               "missing_keys": len(missing), "unexpected_keys": len(unexpected),
               "val_ce": round(tot / len(wins), 6)}
        lines.append(json.dumps(rec))
        print(lines[-1], flush=True)
        del model
        torch.cuda.empty_cache()

    base = json.loads(lines[0])["val_ce"]
    for ln in lines[1:]:
        r = json.loads(ln)
        print(json.dumps({"event": "delta", "name": r["name"],
                          "delta_vs_lean": round(r["val_ce"] - base, 6)}), flush=True)

    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[xgraft_ablate] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
