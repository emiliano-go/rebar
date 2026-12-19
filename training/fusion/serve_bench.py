"""Serving cost of each context pathway on one RTX 3070.

Measures, for a fixed organ payload length: prefill (memory encode + decoder
pass) and per-byte decode, plus peak allocated memory and trainable
parameters. All torch runs use the GPU venv; there is deliberately no CPU
torch path here.

    ~/.venvs/rebar-gpu/bin/python training/fusion/serve_bench.py --init ...
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, HERE)

import data as D  # noqa: E402
from adapter import FusionAdapter, count_params  # noqa: E402
from loader import load_arm  # noqa: E402

ARM = "/data/ornith-byte/reason_arm8w2048.pt"


def payload(nbytes, seed=0):
    """An organ payload of roughly nbytes: facts until the budget is spent."""
    import random
    rng = random.Random(seed)
    facts = []
    while len(D.render_context({"facts": facts})) < nbytes:
        facts.append({"key": D._word(rng, D.NOUNS_TRAIN),
                      "value": D._value(rng)})
    return D.render_context({"facts": facts})[:nbytes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="cross")
    ap.add_argument("--init", default="")
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--enc-layers", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lengths", default="128,512,1024,2048")
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device(a.device)
    base, _ = load_arm(ARM)
    base = base.to(dev)
    for p in base.parameters():
        p.requires_grad_(False)
    ad = FusionAdapter(base, mode=a.mode, m=a.m, enc_layers=a.enc_layers,
                       lora_r=a.lora_r).to(dev)
    if a.init:
        ad.load_state_dict(torch.load(a.init, map_location=dev), strict=False)
    ad.eval()
    rows = []
    for L in [int(v) for v in a.lengths.split(",")]:
        ctx = payload(L)
        cids = torch.tensor([D.encode(ctx)], dtype=torch.long, device=dev)
        cmask = torch.ones_like(cids, dtype=torch.bool)
        q = "what is the first recorded value?"
        if a.mode == "prompt":
            ids = torch.tensor([D.encode(ctx + "\nq: " + q + "\na: ")],
                               dtype=torch.long, device=dev)
            cids_in, cmask_in = None, None
        else:
            ids = torch.tensor([D.encode("q: " + q + "\na: ")],
                               dtype=torch.long, device=dev)
            cids_in, cmask_in = cids, cmask
        with torch.no_grad():
            for _ in range(2):
                ad(ids, ctx_ids=cids_in, ctx_mask=cmask_in)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(5):
                ad(ids, ctx_ids=cids_in, ctx_mask=cmask_in)
            torch.cuda.synchronize()
            prefill = (time.perf_counter() - t0) / 5 * 1000
            # decode: append one byte at a time, full re-forward (no cache here)
            cur = ids
            t0 = time.perf_counter()
            for _ in range(a.decode):
                lg = ad(cur, ctx_ids=cids_in, ctx_mask=cmask_in)
                nxt = lg[:, -1].argmax(-1, keepdim=True)
                cur = torch.cat([cur, nxt], 1)
            torch.cuda.synchronize()
            dec = (time.perf_counter() - t0) / a.decode * 1000
            peak = torch.cuda.max_memory_allocated() / 2**20
        rows.append({"ctx_bytes": L, "prefill_ms": round(prefill, 2),
                     "decode_ms_per_byte": round(dec, 2),
                     "peak_mib": round(peak, 1)})
        print(rows[-1], flush=True)
    res = {"mode": a.mode, "params": count_params(ad), "rows": rows}
    print(json.dumps({"mode": a.mode, "params": res["params"]}))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
