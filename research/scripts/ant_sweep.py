"""Anticipation-head sweep: horizons x multiple seeds, per the second review.

First probe (single seed): t+8 gave 2.707 vs baseline 2.731 (-0.023 BPB). The review asks for
t+2 / t+4 / t+8 / t+16 and multiple seeds. On "remove the aux head at inference": AntNet's
main logits are a pure read-out of the hidden state; the aux head feeds nothing forward, so
the representation gain survives head removal by construction (verified by the BPB metric,
which always reads the main head only).
"""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
import torch.nn as nn
from arch_rope import Net

T, B, LR, STEPS = 256, 8, 6e-4, int(os.environ.get("STEPS", "600"))
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:2_000_000]
    t = torch.tensor([b if b < 260 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

class AntNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = Net(vocab=260, d=128, k_blocks=2, passes=4)
        self.ant = nn.Linear(128, 260)
    def forward(self, ids):
        h = self.base(ids, hidden=True)
        return torch.nn.functional.linear(h, self.base.emb.weight), self.ant(h)

def run(kind, H, seed, W=0.5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = corpus()
    net = AntNet() if kind == "ant" else Net(vocab=260, d=128, k_blocks=2, passes=4)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    for step in range(1, STEPS + 1):
        net.train()
        ids = tr[rng.integers(0, tr.shape[0], B)]
        if kind == "baseline":
            lg = net(ids)
            loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                                     ids[:, 1:].reshape(-1))
        else:
            main, aux = net(ids)
            lm = torch.nn.functional.cross_entropy(main[:, :-1].reshape(-1, 260),
                                                   ids[:, 1:].reshape(-1))
            la = torch.nn.functional.cross_entropy(aux[:, :-H].reshape(-1, 260),
                                                  ids[:, H:].reshape(-1))
            loss = lm + W * la
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    tot = n_ = 0
    with torch.no_grad():
        for i in range(0, min(te.shape[0], 32), 8):
            ids = te[i:i + 8]
            out = net(ids)
            lg = out[0] if kind == "ant" else out
            tot += float(torch.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1), reduction="sum"))
            n_ += ids[:, 1:].numel()
    return tot / 0.6931471805599453 / n_

if __name__ == "__main__":
    results = {}
    t0 = time.perf_counter()
    for seed in (0, 1, 2):
        bpb = run("baseline", 0, seed)
        results.setdefault("baseline", []).append(bpb)
        print("baseline seed %d | BPB %.3f | %.0fs" % (seed, bpb, time.perf_counter() - t0), flush=True)
        for H in (2, 4, 8, 16):
            bpb = run("ant", H, seed)
            results.setdefault("t+%d" % H, []).append(bpb)
            print("anticipate t+%d seed %d | BPB %.3f | %.0fs"
                  % (H, seed, bpb, time.perf_counter() - t0), flush=True)
    import statistics
    print("\n%-12s %-14s %-14s %s" % ("config", "mean BPB", "stdev", "delta vs baseline"), flush=True)
    base_m = statistics.mean(results["baseline"])
    for k in ["baseline", "t+2", "t+4", "t+8", "t+16"]:
        v = results[k]
        print("%-12s %-14.3f %-14.3f %+.3f" %
              (k, statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0,
               statistics.mean(v) - base_m), flush=True)
    print("ANT-SWEEP-DONE", flush=True)
