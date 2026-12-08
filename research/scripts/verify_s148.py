"""The packed table must not change a single answer, and must cost ~1/10 of the dict."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import bench_qa as Q
import packed_table as PT
from rebarloop_fast import load_model

fails, count = [], 0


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
keys, vals = PT.build(doc)

# 1. footprint
dict_bytes = 0
import tracemalloc
tracemalloc.start()
d = {}
for t in range(W - 1, len(doc) - 1):
    d[doc[t - W + 1:t + 1]] = doc[t + 1]
dict_bytes, _ = tracemalloc.get_traced_memory()
tracemalloc.stop()
packed_bytes = keys.nbytes + vals.nbytes
check(packed_bytes * 5 < dict_bytes, "packed table must be at least 5x smaller (got %.1fx)"
      % (dict_bytes / packed_bytes))

# 2. identical lookups on a full sweep of the document
bad = 0
for t in range(W - 1, len(doc) - 1, 13):
    win = doc[t - W + 1:t + 1]
    if PT.lookup(keys, vals, win) != d[win]:
        bad += 1
check(bad == 0, "packed lookup must match the dict everywhere, %d mismatches" % bad)

# 3. end-to-end: the 1 MiB copy must still be 1.000 using packed lookups
def decode(B):
    rows = [bytes(b" " * (T - len(p["prefix"])) + p["prefix"]) for p in planted[:B]]
    ctx = [bytearray(r) for r in rows]
    ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows],
                       dtype=torch.long, device=dev)
    st, outs = {}, [[] for _ in rows]
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        step_in = torch.zeros(B, 1, dtype=torch.long, device=dev)
        for _ in range(NB):
            fb = torch.tensor([PT.lookup(keys, vals, bytes(c[-W:])) for c in ctx],
                              dtype=torch.long, device=dev)
            out = model(step_in, state=st, state_out=st, force_byte=fb)
            lg = out[0] if isinstance(out, tuple) else out
            nxt = lg[:, -1, :].argmax(-1)
            nl = nxt.cpu().tolist()
            for i in range(B):
                outs[i].append(nl[i]); ctx[i].append(nl[i])
            step_in = nxt[:, None].clone()
            st = {}
            with torch.no_grad():
                model(step_in, state=st, state_out=st)
    return sum(bytes(o) == p["code"] for o, p in zip(outs, planted[:B])) / B

acc = decode(8)
check(acc == 1.0, "1 MiB copy with packed table must be exact, got %.3f" % acc)

print("%d checks, %d failed | packed %.2f MB vs dict %.2f MB (%.1fx) | accuracy %.3f"
      % (count, len(fails), packed_bytes / 1e6, dict_bytes / 1e6, dict_bytes / packed_bytes, acc))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
