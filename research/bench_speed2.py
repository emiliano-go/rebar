"""Batched decode with the GPU-resident copy table."""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch, bench_qa as Q, fwm
from rebarloop_fast import load_model

dev = "cuda"
T, NB = 1024, 6
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="gpu_copy", byte_key_width=16,
                copy_strength=60.0)
for m in mem:
    m.deactivate()
mem[-1].activate()
org = mem[-1]

doc, planted = Q.document(1 << 20, 128, 1, digits=6)
torch.cuda.synchronize(); t0 = time.perf_counter()
org.fill(doc)
torch.cuda.synchronize()
print("prefill (GPU fill): %.2f s for %.2f MB (%.2f MB/s)"
      % (time.perf_counter() - t0, len(doc) / 1e6, len(doc) / 1e6 / (time.perf_counter() - t0)))

def run(B, check=False):
    rows = [bytes(b" " * (T - len(p["prefix"])) + p["prefix"]) for p in planted[:B]]
    ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows],
                       dtype=torch.long, device=dev)
    outs = [[] for _ in range(B)]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(NB):
        st = {"mem": [None] * (len(model.blocks) - 1) + [None]}
        with torch.no_grad():
            out = model(ids, ids_cpu=ids.cpu(), state=st)
        lg = out[0] if isinstance(out, tuple) else out
        nxt = lg[:, -1, :].argmax(-1)
        for i in range(B):
            outs[i].append(int(nxt[i]))
        ids = torch.cat([ids[:, 1:], nxt[:, None]], dim=1)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    acc = None
    if check:
        acc = sum(bytes(o) == p["code"] for o, p in zip(outs, planted[:B])) / B
    return dt, B * NB, acc

for B in (1, 32, 128):
    dt, tok, _ = run(B)
    print("batch %-4d: %6.1f ms | %6.1f ms/step | %6.0f tokens/s"
          % (B, 1000 * dt, 1000 * dt / NB, tok / dt))
dt, tok, acc = run(128, check=True)
print("batch 128 accuracy: %.3f" % acc)
