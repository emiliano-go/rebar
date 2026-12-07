"""Batched decode with a host-side table: one dict probe per row per step, no tensor copy."""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, bench_qa as Q
from rebarloop_fast import load_model

dev = "cuda"
T, NB, W = 1024, 6, 16
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False

doc, planted = Q.document(1 << 20, 128, 1, digits=6)
t0 = time.perf_counter()
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]
print("prefill %.2f s for %.2f MB (%.2f MB/s)"
      % (time.perf_counter() - t0, len(doc) / 1e6, len(doc) / 1e6 / (time.perf_counter() - t0)))

def run(B, check=False):
    ctx = [bytearray(b" " * (T - len(p["prefix"])) + p["prefix"]) for p in planted[:B]]
    ids = torch.tensor([[b if b < 260 else 32 for b in c] for c in ctx],
                       dtype=torch.long, device=dev)
    outs = [[] for _ in range(B)]
    # PINNED host buffer: creating a CUDA tensor from a Python list each step forces a
    # host->device copy and a sync -- that alone was 53 ms of the 69 ms measured per step.
    fb_host = torch.empty(B, dtype=torch.long, pin_memory=True)
    fb_dev = torch.empty(B, dtype=torch.long, device=dev)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(NB):
        for i, c in enumerate(ctx):
            fb_host[i] = table.get(bytes(c[-W:]), -1)
        fb_dev.copy_(fb_host, non_blocking=True)
        fb = fb_dev
        with torch.no_grad():
            out = model(ids, ids_cpu=ids.cpu(), force_byte=fb)
        lg = out[0] if isinstance(out, tuple) else out
        nxt = lg[:, -1, :].argmax(-1)
        nl = nxt.cpu().tolist()      # one sync per step, unavoidable for the context update
        for i in range(B):
            outs[i].append(nl[i]); ctx[i].append(nl[i])
        ids = torch.cat([ids[:, 1:], nxt[:, None]], dim=1)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    acc = None
    if check:
        acc = sum(bytes(o) == p["code"] for o, p in zip(outs, planted[:B])) / B
    return dt, B * NB, acc

for B in (1, 32, 128):
    dt, tok, _ = run(B)
    print("batch %-4d: %6.1f ms | %6.1f ms/step | %6.0f tokens/s" % (B, 1000*dt, 1000*dt/NB, tok/dt))
dt, tok, acc = run(128, check=True)
print("batch 128 accuracy: %.3f" % acc)
