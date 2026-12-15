"""Is the 2x6 result a real efficiency win, or a degenerate loop?

The review asked three questions before the weight-shared design is taken as settled:

  pass identity        can the same block tell its 1st application from its 8th?
  representation collapse  do repeated transformations become indistinguishable?
  useful depth         which applications actually contribute to the prediction?

Compared against an unshared control with the SAME compute: 2 blocks x 4 passes vs 8 blocks x 1 pass,
both 8 block-applications per token, same width.
"""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
from arch_rope import Net

DEV = "cpu"
T, B, STEPS, LR = 256, 8, int(os.environ.get("STEPS", 1500)), 6e-4
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:2_000_000]
    t = torch.tensor([b if b < 260 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

class Traced(Net):
    """Same forward, but records the residual stream after every block application."""
    def forward(self, ids, hidden=False, trace=False):
        x = self.emb(ids)
        marks = []
        for p in range(self.passes):
            for b in self.blocks:
                x = b(x)
                marks.append(x.detach())
        x = self.norm(x)
        self.last_trace = [self.norm(m) for m in marks]
        return x if hidden else torch.nn.functional.linear(x, self.emb.weight)

def train(m, tr, te, tag):
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        m.train()
        ids = tr[rng.integers(0, tr.shape[0], B)]
        lg = m(ids)
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        tot = n = 0
        for i in range(0, min(te.shape[0], 32), 8):
            ids = te[i:i + 8]
            lg = m(ids)
            tot += float(torch.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1), reduction="sum"))
            n += ids[:, 1:].numel()
    bpb = tot / 0.6931471805599453 / n
    print("  %-22s params %7d | held-out BPB %.3f | %.0fs"
          % (tag, sum(p.numel() for p in m.parameters()), bpb, time.perf_counter() - t0), flush=True)
    return bpb

def diagnostics(m, te):
    m.eval()
    ids = te[:8]
    with torch.no_grad():
        m(ids, trace=True)
        tr_list = m.last_trace                       # after each of the 8 applications
    print("\n  pass-identity and collapse:", flush=True)
    prev = m.emb(ids)
    for i, h in enumerate(tr_list):
        c = torch.nn.functional.cosine_similarity(h.reshape(-1, h.shape[-1]),
                                                  prev.reshape(-1, prev.shape[-1]), dim=-1).mean()
        print("    application %d | mean cosine to previous %.3f" % (i + 1, float(c)), flush=True)
        prev = h
    # effective rank across applications: how many independent directions do the 8 states span?
    stacked = torch.cat([h.reshape(-1, h.shape[-1]) for h in tr_list], 0).float()
    stacked = stacked - stacked.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(stacked[:4096])
    p = (sv ** 2) / (sv ** 2).sum()
    eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    print("    effective rank of the 8 states: %.1f of %d dims" % (eff_rank, stacked.shape[-1]), flush=True)
    # useful depth: linear probe head per application
    print("\n  useful depth (BPB from a linear probe on each application):", flush=True)
    for i, h in enumerate(tr_list):
        hh = h[:, :-1].reshape(-1, h.shape[-1])
        tgt = ids[:, 1:].reshape(-1)
        head = torch.nn.Linear(h.shape[-1], 260)
        opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        for _ in range(60):
            loss = torch.nn.functional.cross_entropy(head(hh), tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(torch.nn.functional.cross_entropy(head(hh), tgt)) / 0.6931471805599453
        print("    after %d applications: %.3f bpb" % (i + 1, v), flush=True)

if __name__ == "__main__":
    tr, te = corpus()
    print("shared: 2 blocks x 4 passes | unshared: 8 blocks x 1 pass | same 8 applications/token", flush=True)
    print("corpus %d windows, %d steps" % (tr.shape[0], STEPS), flush=True)
    torch.manual_seed(0)
    shared = Traced(vocab=260, d=128, k_blocks=2, passes=4)
    bpb_shared = train(shared, tr, te, "shared 2x4")
    torch.manual_seed(0)
    unshared = Traced(vocab=260, d=128, k_blocks=8, passes=1)
    bpb_unshared = train(unshared, tr, te, "unshared 8x1")
    print("\n  delta: shared %+.3f BPB vs unshared" % (bpb_shared - bpb_unshared), flush=True)
    diagnostics(shared, te)
    print("\nSHARING-DONE", flush=True)
