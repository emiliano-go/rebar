"""Audit + speed for the 1 MiB copy result.

Three arms, so the number cannot be an accident:
  graft     the table built over the whole document (the claim)
  empty     the same model, same rows, NO prefilled table (must be ~0)
  short     a table built only from the last 4 KiB of the document (must be ~0 if the
            1 MiB really is being used rather than the query row)

Also times the prefill and the decode, which is the other half of the question.
"""
import os
import sys
import time

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, bench_qa as Q, fwm
from rebarloop_fast import load_model

dev = "cuda"
T, W = 1024, 16
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=W,
                copy_strength=60.0)
for m in mem:
    m.deactivate()
mem[-1].activate()

doc, planted = Q.document(1 << 20, 100, 1, digits=6)
print("document: %d bytes, %d facts, %d-digit answers" % (len(doc), len(planted), 6))

def build_table(lo, hi):
    t0 = time.perf_counter()
    tbl = {}
    for t in range(max(W - 1, lo), min(hi, len(doc) - 1)):
        tbl[doc[t - W + 1: t + 1]] = doc[t + 1]
    return tbl, time.perf_counter() - t0

def run(tbl, limit=None):
    ok, steps, t_start = 0, 0, time.perf_counter()
    for p in (planted[:limit] if limit else planted):
        pre = p["prefix"]
        row = bytes(b" " * (T - len(pre)) + pre)
        ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
        got = bytearray()
        for _ in range(6):
            st = {"mem": [None] * (len(model.blocks) - 1) + [tbl]}
            with torch.no_grad():
                out = model(ids, ids_cpu=ids.cpu(), state=st)
            lg = out[0] if isinstance(out, tuple) else out
            nxt = int(lg[0, -1].argmax())
            got.append(nxt); steps += 1
            row = row[-T + 1:] + bytes([nxt])
            ids = torch.tensor([[b if b < 260 else 32 for b in row]], dtype=torch.long, device=dev)
        ok += (bytes(got) == p["code"])
    dt = time.perf_counter() - t_start
    n = (limit or len(planted))
    return ok / n, dt, steps

full, t_build = build_table(0, len(doc))
print("prefill: %d windows in %.2f s (%.2f MB/s, %.0f windows/s)"
      % (len(full), t_build, len(doc) / t_build / 1e6, len(full) / t_build))

acc, dt, steps = run(full)
print("graft: exact %.3f | %.1f s for %d queries | %.0f ms/query | %.1f tokens/s"
      % (acc, dt, len(planted), 1000 * dt / len(planted), steps / dt))

acc0, dt0, _ = run({}, limit=25)
print("empty table: exact %.3f (must be ~0)" % acc0)

short, _ = build_table(len(doc) - 4096, len(doc))
accs, dts, _ = run(short, limit=25)
print("last-4KiB table: exact %.3f (must be ~0 if 1 MiB is really used)" % accs)
