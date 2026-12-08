"""Verify the speed path: batching must not change the answer.

The 8,335 tok/s result is only meaningful if a batched decode returns exactly what a per-row
decode returns. Rows are independent, so any difference is a bug in the batching or the padding.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import bench_qa as Q
from rebarloop_fast import load_model

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


dev = "cuda"
T, W, NB = 1024, 16, 6
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None

doc, planted = Q.document(1 << 20, 8, 1, digits=6)
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]


def decode(rows):
    ctx = [bytearray(r) for r in rows]
    ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows],
                       dtype=torch.long, device=dev)
    st, outs = {}, [[] for _ in rows]
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        for _ in range(NB):
            fb = torch.tensor([table.get(bytes(c[-W:]), -1) for c in ctx],
                              dtype=torch.long, device=dev)
            step = torch.zeros(len(rows), 1, dtype=torch.long, device=dev)
            out = model(step, state=st, state_out=st, force_byte=fb)
            lg = out[0] if isinstance(out, tuple) else out
            nxt = lg[:, -1, :].argmax(-1)
            nl = nxt.cpu().tolist()
            for i in range(len(rows)):
                outs[i].append(nl[i]); ctx[i].append(nl[i])
            st = {}
            with torch.no_grad():
                model(torch.tensor([[x] for x in nl], dtype=torch.long, device=dev),
                      state=st, state_out=st)
    return [bytes(o) for o in outs]


rows = [bytes(b" " * (T - len(p["prefix"])) + p["prefix"]) for p in planted[:8]]
batched = decode(rows)
check(len(batched) == 8, "batched decode must return one answer per row")

single = []
for r in rows:
    single.extend(decode([r]))
check(single == batched, "batched decode must equal per-row decode")
hits = sum(b == p["code"] for b, p in zip(batched, planted[:8]))
if hits != 8:
    for b, p in zip(batched, planted[:8]):
        print("   got %r want %r" % (b, p["code"]))
check(hits == 8, "all eight batched answers must be exact, got %d/8" % hits)

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
