"""The gate at zero is a fixed point: the organ cannot learn while it is shut.

``Rebar6`` multiplies each organ's output by its gate before adding it to the
residual stream, so

    dL/dW_organ = gate * (...) = 0        when gate == 0

exactly, for every organ weight.  The gate itself is not stuck -- it has a
gradient at zero, because the organ output it multiplies is whatever the
initialisation happens to produce -- but moving the gate is the only way out,
and in the other direction an open gate on untrained organs costs loss
(``xgate_sweep``).  Both directions are measured here on one model, so the
claim "the organ set cannot bootstrap itself from initialisation" is one
artefact rather than two runs on two checkpoints.

Run: python rebar/xgate_deadlock.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from runv4 import ARMS, plant_random_repeats  # noqa: E402
from v6 import Rebar6, PersistentIndex  # noqa: E402

OUT = "/data/ornith-byte/runs/xgate_deadlock.out"
INIT = "/data/ornith-byte/ab_lean256.pt"
# Prefixes of the tensors each gate multiplies.  zp gates z, which feeds both
# the bank and the slow read, so it has no downstream tensor of its own.
GATED = {"bank": ("pool",), "index": ("idx_proj", "idx_gate"),
         "slow": ("slow",), "moe": ("pool",), "zp": ()}


def build(dev, ckpt=INIT):
    model = Rebar6(d=256, layers=8, heads=8, tile=1024, **ARMS["full"]).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"],
                          strict=False)
    return model


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build(dev)
    model.eval()

    seq, batch, seed = 2048, 2, 3
    rng = np.random.default_rng(seed)
    base = torch.randint(0, 256, (batch, seq),
                         generator=torch.Generator().manual_seed(seed))
    ids = plant_random_repeats(base, rng, 0.5).to(dev)
    pidx = PersistentIndex(table_bits=18, d=model.d, device=dev)

    def loss_at():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        lg = out[0] if isinstance(out, tuple) else out
        return F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(),
                               ids[:, 1:].reshape(-1))

    lines = []

    def emit(rec):
        lines.append(json.dumps(rec))
        print(lines[-1], flush=True)

    for gv in (0.0, 0.25, 1.0):
        model.close_gates()
        for n in model.gates.names:
            model.gates.set_value(n, gv)
        model.zero_grad(set_to_none=True)
        loss_at().backward()          # fills the index; an empty store has no
        model.zero_grad(set_to_none=True)  # path anyone can differentiate
        loss = loss_at()
        loss.backward()
        grads, organ_total = {}, 0.0
        for n in model.gates.names:
            p = model.gates.get_parameter(n)
            grads[n] = None if p.grad is None else round(float(p.grad), 6)
            acc = 0.0
            for oname, op in model.named_parameters():
                if oname.startswith("gates."):
                    continue
                if oname.split(".")[0] in GATED.get(n, ()) and op.grad is not None:
                    acc += float(op.grad.abs().sum())
            organ_total += acc
        all_organs = sum(float(p.grad.abs().sum()) for oname, p in model.named_parameters()
                         if not oname.startswith("gates.") and p.grad is not None)
        emit({"event": "gate_grad", "gate_value": gv, "seq": seq,
              "loss": round(float(loss.detach()), 4),
              "dL_dgate": grads,
              "organ_grad_l1": round(all_organs, 4),
              "gated_organ_grad_l1": round(organ_total, 4)})

    # Which way descent moves a shut gate, and whether the organ follows.
    model.close_gates()
    for n in model.gates.names:
        model.gates.set_value(n, 0.0)
    traj = []
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    for step in range(20):
        opt.zero_grad(set_to_none=True)
        loss_at().backward()
        opt.step()
        if (step + 1) % 10 == 0:
            traj.append({"step": step + 1,
                         "gates": {n: round(float(model.gates.get_parameter(n)), 8)
                                   for n in model.gates.names},
                         "gated_organ_grad_l1": round(sum(
                             float(p.grad.abs().sum()) for oname, p in model.named_parameters()
                             if p.grad is not None and not oname.startswith("gates.")
                             and oname.split(".")[0] in ("pool", "slow", "idx_proj", "idx_gate")), 4)})
    emit({"event": "descent_from_zero", "lr": 3e-4, "wd": 0.01, "traj": traj})

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[xgate_deadlock] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
