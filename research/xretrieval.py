"""Retrieval-versus-distance probe for the lean REBAR arm.

A needle byte sits at position 0. The model must predict that same byte at the
final position, D+7 bytes later, with the filler scrubbed of the needle so there
is no local shortcut.

If the needle's rank collapses at the exact-attention reach (~192 bytes) then
long-range retrieval is absent by architecture, not by under-training.

Attention sinks sit on the first positions, which is exactly where the needle
is, so a curve that stays flat past 192 means the sinks are carrying it: a
real, and different, answer.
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

DISTANCES = [8, 16, 32, 64, 96, 128, 160, 176, 184, 192, 224, 320, 512, 768]


def rank_of(logits, target):
    """1-based rank of the target byte in the model's next-byte distribution."""
    gt = logits.gather(1, target[:, None])
    return (logits > gt).sum(1) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=32)
    a = ap.parse_args()

    torch.manual_seed(0)
    ns = SimpleNamespace(arm="lean", d=256, layers=8, tile=1024)
    model, _, _ = build_model(ns)
    va = open_ds("/data/ornith-byte/plain/val-ts", 1024)
    nwin = len(va)
    device = next(model.parameters()).device
    print(f"windows={nwin} device={device}", flush=True)

    records = []
    for ck in a.ckpt:
        if not os.path.exists(ck):
            print(f"SKIP missing {ck}", flush=True)
            continue
        load_init(model, ck, 0)
        model.eval()
        model.n_passes = 1
        pidx = PersistentIndex(table_bits=18, d=256, device=str(device))
        pidx.read_only = True
        g = torch.Generator().manual_seed(1234)
        rows = []
        with torch.no_grad():
            for D in DISTANCES:
                L = D + 8
                src = [torch.as_tensor(va[j % nwin][0]).long()[:L]
                       for j in range(a.trials)]
                if any(s.numel() < L for s in src):
                    print(f"SKIP D={D} window too short", flush=True)
                    continue
                seqs = torch.stack(src)
                needles = torch.randint(32, 127, (a.trials,), generator=g)
                repl = 33 + ((needles + 7) % 94)
                # scrubbed before the needle is placed, so position 0 keeps it
                seqs = torch.where(seqs == needles[:, None], repl[:, None], seqs)
                seqs[:, 0] = needles

                inp = seqs.to(device)
                out = model(inp, ids_cpu=inp.cpu(), persistent_index=pidx)
                logits = (out[0] if isinstance(out, tuple) else out)[:, -1].float()
                tgt = needles.to(device)
                r = rank_of(logits, tgt)
                ce = F.cross_entropy(logits, tgt, reduction="none")
                rec = {
                    "D": D,
                    "mean_rank": round(float(r.float().mean()), 3),
                    "median_rank": float(r.float().median()),
                    "frac_rank1": round(float((r == 1).float().mean()), 4),
                    "frac_rank_le10": round(float((r <= 10).float().mean()), 4),
                    "mean_ce": round(float(ce.mean()), 4),
                }
                rows.append(rec)
                print(rec, flush=True)
        records.append({"ckpt": ck, "rows": rows})
        del pidx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(a.out, "a") as f:
        f.write(json.dumps({"records": records}) + "\n")
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
