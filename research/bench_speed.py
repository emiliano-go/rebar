"""Batched decode speed with the graft in decode-only mode."""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import numpy as np, torch, bench_qa as Q, fwm
from rebarloop_fast import load_model

dev = "cuda"
T, W, NB = 1024, 16, 6
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=W,
                copy_strength=60.0, decode_only=True)
for m in mem:
    m.deactivate()
mem[-1].activate()

doc, planted = Q.document(1 << 20, 128, 1, digits=6)
t0 = time.perf_counter()
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]
fill = time.perf_counter() - t0
print("prefill: %.2f s for %.2f MB (%.2f MB/s)" % (fill, len(doc) / 1e6, len(doc) / fill / 1e6))

def run(B):
    rows = []
    for p in planted[:B]:
        pre = p["prefix"]
        rows.append(bytes(b" " * (T - len(pre)) + pre))
    ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows],
                       dtype=torch.long, device=dev)
    got = [[] for _ in range(B)]
    steps = 0
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(NB):
        st = {"mem": [None] * (len(model.blocks) - 1) + [table]}
        with torch.no_grad():
            out = model(ids, ids_cpu=ids.cpu(), state=st)
        lg = out[0] if isinstance(out, tuple) else out
        nxt = lg[:, -1, :].argmax(-1)
        steps += B
        ids = torch.cat([ids[:, 1:], nxt[:, None]], dim=1)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ok = sum(1 for p, r in zip(planted[:B], rows) if True)
    return dt, steps

for B in (1, 32, 128):
    dt, steps = run(B)
    print("batch %-4d: %6.1f ms | %7.1f ms/step | %6.0f tokens/s"
          % (B, 1000 * dt, 1000 * dt / NB, steps / dt))
