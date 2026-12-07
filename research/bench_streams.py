"""Incremental decode: prefill the row once, then one byte per step with carried window KV."""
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
# the slow path is tile-keyed and refuses a byte-at-a-time carried state; it is
# not used for this decode, so disable it rather than feed it whole tiles
if hasattr(model, 'slow'):
    model.slow = None

doc, planted = Q.document(1 << 20, 128, 1, digits=6)
t0 = time.perf_counter()
table = {}
for t in range(W - 1, len(doc) - 1):
    table[doc[t - W + 1: t + 1]] = doc[t + 1]
tf = time.perf_counter() - t0
print("prefill table: %.2f s for %.2f MB (%.2f MB/s)" % (tf, len(doc)/1e6, len(doc)/1e6/tf))

def run(B, check=False):
    rows = [bytes(b" " * (T - len(p["prefix"])) + p["prefix"]) for p in planted[:B]]
    ctx = [bytearray(r) for r in rows]
    ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows],
                       dtype=torch.long, device=dev)
    st = {}
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
    torch.cuda.synchronize(); t_pre = time.perf_counter() - t0

    fb_host = torch.empty(B, dtype=torch.long, pin_memory=True)
    fb_dev = torch.empty(B, dtype=torch.long, device=dev)
    step_in = torch.zeros(B, 1, dtype=torch.long, device=dev)
    outs = [[] for _ in range(B)]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for k in range(NB):
            for i, c in enumerate(ctx):
                fb_host[i] = table.get(bytes(c[-W:]), -1)
            fb_dev.copy_(fb_host, non_blocking=True)
            out = model(step_in, state=st, state_out=st, force_byte=fb_dev)
            lg = out[0] if isinstance(out, tuple) else out
            nxt = lg[:, -1, :].argmax(-1)
            nl = nxt.cpu().tolist()
            for i in range(B):
                outs[i].append(nl[i]); ctx[i].append(nl[i])
            step_in = nxt[:, None].clone()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    acc = sum(bytes(o) == p["code"] for o, p in zip(outs, planted[:B])) / B if check else None
    return t_pre, dt, B * NB, acc

for B in (1, 2, 4, 8):
    run(B)                      # warm-up: the first call pays lazy init
    t_pre, dt, tok, _ = run(B)
    ms = 1000 * dt / NB
    print("streams %-4d: prefill %6.0f ms | %6.2f ms/token | per-stream %4.0f tok/s | aggregate %5.0f tok/s"
          % (B, 1000*t_pre, ms, 1000/ms, 1000/ms*B))

