"""Decide the window question at a budget where training is no longer the bottleneck.

The 800-step sweep showed smaller windows scoring better (32: 2.505 vs full: 2.559). That is the shape
of an undertrained model - restricting attention regularises when there is little data fitted - and it
says nothing about whether 128 bytes is enough context. This compares only the two extremes at 5,000
steps, where a larger window has room to show its advantage if the advantage is real.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np, torch
from arch_window import Net

DEV, T, B, STEPS, LR = "cpu", 256, 8, 5000, 6e-4
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:4_000_000]          # more data so a big window has something to use
    t = torch.tensor([b if b < 260 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

def run(window, tr, te):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=4, window=window)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        m.train()
        ids = tr[rng.integers(0, tr.shape[0], B)]
        lg = m(ids)
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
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
    print("window %-5s BPB %.3f  (%.0fs)" % ("full" if window is None else window, bpb,
          time.perf_counter() - t0), flush=True)
    return bpb

if __name__ == "__main__":
    tr, te = corpus()
    print("decisive test: 32 vs full at %d steps, 4 MB corpus, d=128" % STEPS, flush=True)
    a = run(32, tr, te)
    b = run(None, tr, te)
    print("\nfull - small = %+.3f BPB" % (b - a), flush=True)
    print("smaller window still better at 5000 steps" if b > a else "larger window wins once trained",
          flush=True)
    print("WINDOW-DECIDE-DONE", flush=True)
