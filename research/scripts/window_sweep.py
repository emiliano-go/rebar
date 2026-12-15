"""Fast-clock sweep: how large does the local attention window need to be?

The review's point: 128 bytes is roughly 20-30 English words, small for a byte-level model, and
paragraph consistency then rests entirely on the slow clock. Same model, same steps, only the window
differs.
"""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
from arch_window import Net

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

def run(window, tr, te):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=4, window=window)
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
    label = "full" if window is None else str(window)
    print("  window %-6s | BPB %.3f | %.0fs" % (label, bpb, time.perf_counter() - t0), flush=True)
    return bpb

if __name__ == "__main__":
    tr, te = corpus()
    print("d=128, 2 blocks x 4 passes, sequence length %d, %d steps" % (T, STEPS), flush=True)
    out = {}
    for w in (32, 64, 128, 256, None):
        out["full" if w is None else str(w)] = run(w, tr, te)
    import json
    json.dump(out, open("window_sweep.json", "w"), indent=1)
    best = min(out, key=out.get)
    print("\n  best window: %s at BPB %.3f | full attention %.3f | cost of 128: %+.3f"
          % (best, out[best], out["full"], out["128"] - out["full"]), flush=True)
    print("WINDOW-SWEEP-DONE", flush=True)
