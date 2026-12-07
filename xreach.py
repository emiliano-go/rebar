"""Attention-reach probe by causal intervention.

Replaces the byte at position t-D with a different byte and measures the KL
divergence between the model's next-byte distribution at t before and after.

This asks "does byte t-D influence the prediction at t". It needs no task, no
cue and no ground truth, so unlike a retrieval test it cannot come back zero
for the wrong reason: if the attention band ends at some distance D*, the KL
must fall to noise just past D*.
"""

import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from runtrial import build_model, load_init, open_ds  # noqa: E402
from v6 import PersistentIndex  # noqa: E402

DIST = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 176, 184, 192, 200, 224, 256, 320, 384, 512, 768]


def logits_of(model, ids, pidx):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
    lg = out[0] if isinstance(out, tuple) else out
    return lg.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--t", type=int, default=900)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--val", default="/data/ornith-byte/plain/val-ts")
    a = ap.parse_args()

    torch.manual_seed(0)
    ns = SimpleNamespace(arm="lean", d=256, layers=8, tile=1024)
    model, _, _ = build_model(ns)
    va = open_ds(a.val, a.seq)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    recs = []
    for ck in a.ckpt:
        if not os.path.exists(ck):
            print(f"skip missing {ck}", flush=True)
            continue
        load_init(model, ck, 0)
        model.to(dev).eval()
        model.n_passes = 1
        pidx = PersistentIndex(table_bits=18, d=256, device=str(dev))
        pidx.read_only = True

        rows = [torch.as_tensor(va[j % len(va)][0]).long() for j in range(a.trials)]
        clean = torch.stack(rows).to(dev)
        with torch.no_grad():
            lg0 = logits_of(model, clean, pidx)[:, a.t - 1]
            p0 = F.log_softmax(lg0, -1)
            res = []
            for D in DIST:
                src = a.t - D
                if src <= 0:
                    continue
                pert = clean.clone()
                repl = clean[:, src - 1].clone()
                same = repl == clean[:, src]
                repl[same] = (repl[same] + 1) % 256
                pert[:, src] = repl
                lg1 = logits_of(model, pert, pidx)[:, a.t - 1]
                p1 = F.log_softmax(lg1, -1)
                kl = float((p0.exp() * (p0 - p1)).sum(-1).mean())
                flip = float((lg0.argmax(-1) != lg1.argmax(-1)).float().mean())
                res.append({"D": D, "kl": kl, "top1_flip": flip})
                print(f"{os.path.basename(ck)} D={D:4d} kl={kl:.6f} flip={flip:.3f}", flush=True)
        recs.append({"ckpt": ck, "t": a.t, "trials": a.trials, "rows": res})
        del pidx
        torch.cuda.empty_cache()

    with open(a.out, "a") as f:
        f.write(json.dumps({"records": recs}) + "\n")
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
