"""Forward-cost bench for the trained checkpoint, same shape as the untrained
BlockDiffuse test: one B-position block pass versus B one-byte decode calls,
both through organ/kvcache.SlowStepper from the same 128-byte prefix.

    TMPDIR=/data/agent-work/tmp .venv/bin/python speed_bench.py \
        --ckpt /data/agent-work/tmp/blockdiffuse-train/cont_step180.pt

The block side reuses the untrained prototype's refine loop; only the forward
count (R passes + one state advance per B bytes) matters for cost.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

import common as C

PRIOR = os.path.join(C.WORKTREE, "research", "testing", "super-transformers",
                     "blockdiffuse")
sys.path.insert(0, PRIOR)
from blockdiff import BlockRefine, snapshot, restore, median  # noqa: E402


def bench(model, data, prefix=128, reps=3):
    from blockdiff import byte_ids
    raw = np.asarray(data[:prefix + 64], dtype=np.uint8).tobytes()
    ids = byte_ids(raw)
    prompt, cont = ids[:, :prefix], ids[0, prefix:prefix + 64]
    rows = []
    for B in (8, 16):
        for R in (2, 4, 8):
            ar, blk = [], []
            for _ in range(reps):
                s = BlockRefine(model)
                s.chunk(prompt)
                t0 = time.perf_counter()
                for i in range(64):
                    s.byte(cont[i].reshape(1, 1))
                ar.append(time.perf_counter() - t0)
                s = BlockRefine(model)
                s.chunk(prompt)
                snap = snapshot(s)
                t0 = time.perf_counter()
                first = int(cont[0])
                done = 0
                while done < 64:
                    res = s.refine(B, R, first, init_id=C.MASK_ID)
                    first = res["next_input"]
                    done += B
                blk.append(time.perf_counter() - t0)
                restore(s, snap)
            a, b = median(ar) / 64, median(blk) / 64
            rows.append({"B": B, "R": R, "ar_ms_per_byte": a * 1e3,
                         "block_ms_per_byte": b * 1e3, "speedup": a / b})
            print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="speed.json")
    args = ap.parse_args()
    C.set_threads(args.threads)
    model, _ = C.load_trained(args.ckpt)
    data = C.load_bytes("val")
    rows = bench(model, data)
    C.save_json(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "results", args.out), rows)


if __name__ == "__main__":
    main()
