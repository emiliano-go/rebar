"""Phase 3.2: does a trainable n-gram table reduce the digit deficit?

The claim to test is narrow and falsifiable: REBAR's digit weakness (probability mass
9.07e-3 on digits) is a FREQUENCY problem, so a table that sees every 2-4-gram in the
corpus many times should fix it even with the trunk frozen. If it cannot, the deficit is
not frequency and the engram is the wrong graft.

Trunk frozen. Only the engram trains. Reported: overall CE, CE on digit targets only, and
the fraction of digit positions whose argmax is a digit.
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
ap.add_argument("--steps", type=int, default=1200)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--seq", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--gate_init", type=float, default=0.05,
                help="tanh(gate) at write time; a fresh memory must start as a "
                     "small perturbation, like a freshly activated expert")
ap.add_argument("--bits", type=int, default=16)
ap.add_argument("--count_init", type=int, default=1)
ap.add_argument("--init_seqs", type=int, default=256)
ap.add_argument("--holdout", type=int, default=1,
                help="train on the first half of the corpus and evaluate on the "
                     "second, or the table can simply memorise what it is scored on")
ap.add_argument("--orders", default="2,3,4",
                help="byte-level cardinality: order 3 is 16.8M and order 4 is 4.4B, "
                     "so a 2^16 table averages thousands of distinct n-grams per slot")
a = ap.parse_args()

dev = torch.device("cuda")
torch.manual_seed(0)
model = load_model(a.ckpt)
for blk in model.blocks:
    blk.window = a.window
model.to(dev).eval()
corpus = Q.corpus(1 << 20)
for p in model.parameters():
    p.requires_grad_(False)
eng = E.build(model, bits=a.bits, orders=tuple(int(x) for x in a.orders.split(",")))
eng.activate()
eng.to(dev)
if a.count_init:
    # the reference's first step: each row becomes the mean embedding of what
    # followed that n-gram, so the table starts as a real prior, not noise
    seqs = []
    for _ in range(a.init_seqs):
        p0 = int(torch.randint(0, (len(corpus) // 2 if a.holdout else len(corpus)) - 1024, (1,)))
        seg = corpus[p0:p0 + 1024]
        seqs.append(torch.tensor([b if b < 260 else 32 for b in seg],
                                 dtype=torch.long, device=dev))
    E.count_initialise(eng, seqs, model.emb)
    # and open the gate, since count-init is meant to be used immediately
    with torch.no_grad():
        eng.gate.fill_(a.gate_init if hasattr(a, "gate_init") else 0.05)
    print(json.dumps({"stage": "count_init", "seqs": len(seqs),
                      "gate": round(float(torch.tanh(eng.gate)), 4)}), flush=True)


HALF = len(corpus) // 2
TRAIN_HI = HALF if a.holdout else len(corpus)
EVAL_LO, EVAL_HI = (HALF, len(corpus)) if a.holdout else (0, len(corpus))


def batch(n, T, lo=0, hi=None):
    hi = TRAIN_HI if hi is None else hi
    outs = []
    for _ in range(n):
        p0 = lo + int(torch.randint(0, max(1, hi - lo - T - 2), (1,)))
        seg = corpus[p0:p0 + T + 1]
        outs.append([b if b < 260 else 32 for b in seg])
    t = torch.tensor(outs, dtype=torch.long, device=dev)
    return t[:, :-1], t[:, 1:]

# ONE fixed eval set, built once. Drawing fresh batches before and after makes the
# two numbers incomparable, the first run of this script did that and reported a
# CE change that was mostly a change of sample.
torch.manual_seed(4242)
FIXED = [batch(1, a.seq, EVAL_LO, EVAL_HI) for _ in range(16)]
torch.manual_seed(0)


def measure():
    tot = 0.0
    nd = 0
    dce = 0.0
    dok = 0
    for ids, tgt in FIXED:
        with torch.no_grad():
            lg, _ = model(ids, ids_cpu=ids.cpu())
            lp = torch.log_softmax(lg.float(), -1)
            ce = -lp.gather(-1, tgt[..., None]).squeeze(-1)
            tot += float(ce.mean())
            dm = (tgt >= 48) & (tgt <= 57)
            if dm.any():
                dce += float(ce[dm].sum())
                nd += int(dm.sum())
                dok += int((lg.argmax(-1)[dm] == tgt[dm]).sum())
    return {"ce": round(tot / len(FIXED), 4),
            "digit_ce": round(dce / max(nd, 1), 4),
            "digit_argmax_frac": round(dok / max(nd, 1), 4),
            "digit_positions": nd}

before = measure()
print(json.dumps({"stage": "before", **before}), flush=True)

opt = torch.optim.Adam(eng.parameters(), lr=a.lr)
t0 = time.perf_counter()
for step in range(1, a.steps + 1):
    ids, tgt = batch(a.batch, a.seq)
    lg, _ = model(ids, ids_cpu=ids.cpu())
    loss = torch.nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(json.dumps({"step": step, "loss": round(float(loss), 4),
                          "s": round(time.perf_counter() - t0, 1)}), flush=True)

after = measure()
print(json.dumps({"stage": "after", **after,
                  "params": eng.count()["total"],
                  "gate": round(float(torch.tanh(eng.gate)), 4)}), flush=True)
