#!/usr/bin/env python3
"""Speed and footprint of the memory on CPU.

Three separate costs, measured in one process on the same host:

  1. table lookup   us/byte to hash + gather every order, per table size,
                    warm cache (the decode-time cost the finding worries about)
  2. table write    bytes/s of the one-off corpus write, per table size
  3. model forward  ms/byte of the 3.08M arm, alone and with the residual
                    reads attached at bits 20 (paired, same process)

Everything is one thread. The host runs sibling agents, so absolute times move
with load; the paired ratio is the number that survives it.
"""
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import SEQ, load_model
from ngram_memory import NgramMemory, fresh_root

DATA = "/data/agent-work/tmp/memfirst-data"
ROOT = "/data/agent-work/tmp/memfirst-tables-speed"
ORDERS = (2, 3, 4, 5, 6)
BITS = (16, 18, 20, 22, 24)


def stream():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    ids = np.load(os.path.join(DATA, "stream.npy")).astype(np.int64)
    b = meta["split_bounds"]
    return ids[b["write"][0]:b["write"][1]], ids[b["test"][0]:b["test"][1]]


def med(fn, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


@torch.no_grad()
def forward_bytes(model, ids, batch=1):
    total, n = 0.0, 0
    for i in range(0, len(ids) - 1, SEQ):
        seg = torch.from_numpy(ids[i:i + SEQ + 1])
        if len(seg) < 2:
            break
        x, y = seg[:-1].unsqueeze(0), seg[1:].unsqueeze(0)
        out = model(x)
        lg = (out[0] if isinstance(out, tuple) else out).float()
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        n += y.numel()
    return n


def main():
    torch.set_num_threads(1)
    write_ids, test_ids = stream()
    out = {"orders": list(ORDERS), "bits": list(BITS), "seq": SEQ,
           "threads": 1, "lookup": [], "write": [], "forward": {}}

    model, _ = load_model()
    probe = test_ids[:2048]
    t_fwd = med(lambda: forward_bytes(model, probe), n=5)
    out["forward"]["model_ms_per_byte"] = round(
        t_fwd / len(probe) * 1e3, 4)
    out["forward"]["model_bytes_per_s"] = round(len(probe) / t_fwd, 1)

    fresh_root(ROOT)
    for bits in BITS:
        mem = NgramMemory(orders=ORDERS, bits=bits, root=ROOT)
        mem.write(write_ids)
        t_look = med(lambda: mem.lookup(probe), n=7)
        out["lookup"].append({"bits": bits, "table_bytes": mem.bytes(),
                              "us_per_byte": round(t_look / len(probe) * 1e6, 3),
                              "rows_per_s": round(len(probe) * len(ORDERS) / t_look, 1)})
        t_write = med(lambda: mem.write(write_ids), n=3)
        out["write"].append({"bits": bits, "table_bytes": mem.bytes(),
                             "bytes_per_s": round(len(write_ids) / t_write, 1)})
        if bits == 20:
            # paired: the same forward with the residual reads attached
            from residual_experiment import MemReader
            reader = MemReader(mem, model, list(range(8)))
            ids_t = torch.from_numpy(probe[:-1]).unsqueeze(0)

            def fwd_read():
                for i in range(0, ids_t.shape[1], SEQ):
                    x = ids_t[:, i:i + SEQ]
                    reader.begin(x)
                    model(x)
            t_read = med(fwd_read, n=5)
            reader.close()
            out["forward"]["residual8_ms_per_byte"] = round(
                t_read / len(probe) * 1e3, 4)
            out["forward"]["residual8_ratio"] = round(t_read / t_fwd, 4)
        del mem
    with open("results/speed.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
