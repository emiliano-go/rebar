"""How many block applications actually help?

The internals analysis found the linear probe is best after application 4 and degrades through 8, at
d=128. That makes n_passes a quality question, not just a parameter-count choice - and it was never
swept. This trains one model per pass count under identical conditions and reports held-out BPB.

Fixed: d=128, 2 distinct blocks, same 1,200 steps, same seed, same batches.
Variable: how many times the two blocks are applied.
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
T, B, STEPS, LR = 256, 8, int(os.environ.get("STEPS", 1200)), 6e-4
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:2_000_000]
    t = torch.tensor([b if b < 260 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

def run(passes, tr, te):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=passes)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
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
    apps = 2 * passes
    print("  passes %-2d (%2d applications) | params %7d | BPB %.3f | %.0fs"
          % (passes, apps, sum(p.numel() for p in m.parameters()), bpb, time.perf_counter() - t0),
          flush=True)
    return bpb

if __name__ == "__main__":
    tr, te = corpus()
    print("d=128, 2 distinct blocks, %d steps, held-out KJV" % STEPS, flush=True)
    out = {}
    for passes in (1, 2, 3, 4, 6, 8):
        out[passes] = run(passes, tr, te)
    best = min(out, key=out.get)
    print("\n  best: %d passes (%.0f%% of the 8-pass budget) at BPB %.3f"
          % (best, 100 * best / 8, out[best]), flush=True)
    print("  cost of 8 vs best: %+.3f BPB" % (out[8] - out[best]), flush=True)
    import json
    json.dump({str(k): v for k, v in out.items()}, open("pass_sweep.json", "w"), indent=1)
    print("PASS-SWEEP-DONE", flush=True)
