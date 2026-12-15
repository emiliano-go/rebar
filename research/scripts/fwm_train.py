"""Does a fast-weight state memory recover what a small attention window lost?

Held-out throughout, because the engram's apparent rescue of a small window turned out to be
memorisation once the eval split was honest.

    baseline   window W, no memory
    memory     window W, + 1 FastWeightMemory per block, trunk frozen, memory trained
"""
import argparse
import json
import sys
import time
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
import fwm
from rebarloop_fast import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w2048.pt")
ap.add_argument("--window", type=int, default=64)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--delta", type=int, default=0,
                help="delta-rule update instead of additive outer products; the "
                     "additive form is over capacity once T exceeds rank")
ap.add_argument("--chunk", type=int, default=64)
ap.add_argument("--out", default=None,
                help="save the trained memory so the task benches can load it")
ap.add_argument("--steps", type=int, default=800)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--seq", type=int, default=512)
ap.add_argument("--lr", type=float, default=3e-4)
a = ap.parse_args()

dev = torch.device("cuda")
torch.manual_seed(0)
model = load_model(a.ckpt)
for blk in model.blocks:
    blk.window = a.window
model.to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)

corpus = Q.corpus(1 << 20)
HALF = len(corpus) // 2


def batch(n, T, lo, hi):
    outs = []
    for _ in range(n):
        p0 = lo + int(torch.randint(0, max(1, hi - lo - T - 2), (1,)))
        seg = corpus[p0:p0 + T + 1]
        outs.append([b if b < 260 else 32 for b in seg])
    t = torch.tensor(outs, dtype=torch.long, device=dev)
    return t[:, :-1], t[:, 1:]


torch.manual_seed(4242)
FIXED = [batch(1, a.seq, HALF, len(corpus)) for _ in range(16)]


def measure():
    tot = 0.0
    for ids, tgt in FIXED:
        st = {}
        with torch.no_grad():
            lg, _ = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
            tot += float(torch.nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1)))
    return round(tot / len(FIXED), 4)


base = measure()
print(json.dumps({"stage": "baseline", "window": a.window, "ce": base}), flush=True)

mem = fwm.build(model, rank=a.rank, chunk=a.chunk, delta=bool(a.delta))
for m in mem:
    m.activate()
opt = torch.optim.Adam([p for m in mem for p in m.parameters()], lr=a.lr)
t0 = time.perf_counter()
for step in range(a.steps):
    ids, tgt = batch(a.batch, a.seq, 0, HALF)
    st = {}
    lg, _ = model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
    loss = torch.nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for m in mem for p in m.parameters()], 1.0)
    opt.step()
    if (step + 1) % 200 == 0:
        print(json.dumps({"step": step + 1, "loss": round(float(loss), 4),
                          "held": measure(), "s": round(time.perf_counter() - t0, 1)}),
              flush=True)

after = measure()
if a.out:
    torch.save({"mem": [m.state_dict() for m in mem], "window": a.window,
                "rank": a.rank, "chunk": a.chunk, "delta": bool(a.delta)}, a.out)
    print(json.dumps({"stage": "saved", "out": a.out}), flush=True)
print(json.dumps({"stage": "after", "window": a.window, "ce": after,
                  "gain": round(base - after, 4),
                  "params": sum(m.count()["total"] for m in mem)}), flush=True)
