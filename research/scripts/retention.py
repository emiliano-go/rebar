"""How many bytes of a SPECIFIC document can an engram hold?

The engram is a memory graft, so the right question is capacity-for-content, not held-out
CE. A document D is written into the table (count-init is already a write: each row becomes
the mean continuation embedding of its bucket), optionally sharpened by gradient steps, and
then measured on D and on an untouched document D' of the same size.

    retention  CE on D after the write, against CE on D with no engram
    damage     CE on D' after the write, against CE on D' with no engram (must stay ~flat)
    rate       retrieved/damage per kB of table, which is what a dream sink costs
"""
import argparse
import json
import sys
import time
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
import engram as E
from rebarloop_fast import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w2048.pt")
ap.add_argument("--window", type=int, default=2048)
ap.add_argument("--doc_bytes", type=int, default=65536)
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--gate_init", type=float, default=0.05,
                help="tanh(gate) at write time; a fresh memory must start as a "
                     "small perturbation, like a freshly activated expert")
ap.add_argument("--bits", default="12,14,16,18")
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
D = corpus[:a.doc_bytes]
D2 = corpus[len(corpus) // 2: len(corpus) // 2 + a.doc_bytes]
T = 512


def windows(text, n=8):
    out = []
    for i in range(n):
        p0 = (i * 7919) % max(1, len(text) - T - 1)
        seg = text[p0:p0 + T + 1]
        out.append(torch.tensor([[b if b < 260 else 32 for b in seg]],
                                dtype=torch.long, device=dev))
    return out


def ce(text, n=8):
    tot = 0.0
    for ids in windows(text, n):
        with torch.no_grad():
            lg, _ = model(ids[:, :-1], ids_cpu=ids[:, :-1].cpu())
            tot += float(torch.nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(),
                ids[:, 1:].reshape(-1)))
    return round(tot / n, 4)


base_D, base_D2 = ce(D), ce(D2)
print(json.dumps({"stage": "baseline", "ce_D": base_D, "ce_D2": base_D2,
                  "doc_bytes": a.doc_bytes}), flush=True)

for bits in [int(x) for x in a.bits.split(",")]:
    eng = E.build(model, bits=bits)
    eng.activate()
    eng.to(dev)
    E.count_initialise(eng, [w[0] for w in windows(D, 8)], model.emb)
    with torch.no_grad():
        eng.gate.fill_(a.gate_init if hasattr(a, "gate_init") else 0.05)
    if a.steps > 0:
        # tables only: isolates the FUNCTIONAL FORM from a projection that can
        # run away. If this stores and the full version does not, the bias
        # form is fine and the optimiser was the problem.
        opt = torch.optim.Adam(eng.tables.parameters(), lr=a.lr)
        with torch.no_grad():
            eng.gate.fill_(a.gate_init)
        t0 = time.perf_counter()
        for step in range(a.steps):
            ids = windows(D, 1)[0]
            lg, _ = model(ids[:, :-1], ids_cpu=ids[:, :-1].cpu())
            loss = torch.nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(), ids[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        loss_s = round(time.perf_counter() - t0, 1)
    else:
        loss_s = 0.0
    got_D, got_D2 = ce(D), ce(D2)
    params = eng.count()["total"]
    print(json.dumps({"mode": "tables_only", "bits": bits, "steps": a.steps,
                      "ce_D": got_D, "ce_D2": got_D2,
                      "retention": round(base_D - got_D, 4),
                      "damage": round(got_D2 - base_D2, 4),
                      "params": params,
                      "table_kb": round(params * 2 / 1024, 1),
                      "bytes_retained_per_kb":
                          round((base_D - got_D) / max(params * 2 / 1024, 1e-9), 3),
                      "s": loss_s}), flush=True)
    del eng
    model.engram = None
    torch.cuda.empty_cache()
