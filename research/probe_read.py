"""Is the answer IN the read, or only missing from the output?

Every training run so far ends at loss ~2.5 with 0/32 exact. That is ambiguous between
"the memory never stored the code" and "the memory stored it but the frozen trunk cannot
decode it". This separates the two: capture the read at the query position and fit a
linear probe to the code. High probe accuracy => the information is present and the
consumer is the problem. Chance => the association was never written.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q          # noqa: E402
import fwm                    # noqa: E402
import recall_ep              # noqa: E402
from rebarloop_fast import load_model   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w2048.pt")
ap.add_argument("--mem_ckpt", default="/data/ornith-byte/runs/mem_full8.pt")
ap.add_argument("--n", type=int, default=1200)
ap.add_argument("--digits", type=int, default=2)
ap.add_argument("--span", type=int, default=1024)
a = ap.parse_args()

dev = "cuda"
model = load_model(a.ckpt)
for b in model.blocks:
    b.window = 8
meta = torch.load(a.mem_ckpt, map_location="cpu", weights_only=False)
mem = fwm.build(model, rank=meta["rank"], chunk=meta["chunk"],
                heads=meta.get("heads", 4), delta=bool(meta.get("delta", 0)),
                whiten=bool(meta.get("whiten", 0)), kind=meta.get("kind", "linear"),
                read_norm=bool(meta.get("read_norm", 0)), gate=bool(meta.get("gate", 0)),
                lookahead=int(meta.get("lookahead", 1)),
                byte_key_width=int(meta.get("byte_key_width", 0)))
for m_, sd in zip(mem, meta["mem"]):
    m_.load_state_dict(sd)
    m_.activate()
if meta.get("trunk"):
    model.load_state_dict(meta["trunk"], strict=False)

corpus = Q.corpus(1 << 20)
reads, labels = [], []
captured = {}


def hook(idx):
    orig = mem[idx].apply

    def wrapped(x, state=None, pos=None, ids=None):
        r, st = orig(x, state, pos=pos, ids=ids)
        captured[idx] = r
        return r, st
    mem[idx].apply = wrapped


hook(len(mem) - 1)   # the last block's read is the one nearest the output

rng = np.random.default_rng(0)
for k in range(a.n):
    i = int(rng.integers(0, 900))
    code = recall_ep.random_code(rng, a.digits)
    body, first = recall_ep.build(corpus, i, a.span, code=code)
    ids = torch.tensor([[b if b < 260 else 32 for b in body]],
                       dtype=torch.long, device=dev)
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu())
    # read at the position just before the answer
    reads.append(captured[len(mem) - 1][0, first - 1].detach().float().cpu())
    labels.append(int(code))

X = torch.stack(reads)
y = torch.tensor(labels)
# HELD-OUT SPLIT. A linear layer with 128*100 = 12,800 parameters fitted on 240 examples
# reaches 1.000 by memorisation; that number says nothing about whether the read carries
# the code. Train and test must be disjoint.
n = X.shape[0]
perm = torch.randperm(n)
ntr = int(0.7 * n)
tr, te = perm[:ntr], perm[ntr:]
mu, sd_ = X[tr].mean(0, keepdim=True), X[tr].std(0, keepdim=True) + 1e-6
Xs = (X - mu) / sd_

probe = torch.nn.Linear(X.shape[1], 10 ** a.digits)
opt = torch.optim.Adam(probe.parameters(), lr=3e-3)
for step in range(1500):
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(probe(Xs[tr]), y[tr])
    loss.backward()
    opt.step()
with torch.no_grad():
    tr_acc = float((probe(Xs[tr]).argmax(-1) == y[tr]).float().mean())
    te_acc = float((probe(Xs[te]).argmax(-1) == y[te]).float().mean())
print("n=%d read norm %.3f | TRAIN acc %.3f | HELD-OUT acc %.3f (chance %.3f)"
      % (n, float(X.norm(dim=-1).mean()), tr_acc, te_acc, 1.0 / 10 ** a.digits))
