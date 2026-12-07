"""Window sweep at T=1024 on GPU: does the small-window advantage survive longer sequences?

At T=256 the ordering was 32 (2.505) < 64 (2.533) < 128 (2.545) < full (2.559). The second review
says: test at longer sequence lengths before adopting that universally. This is the same design
at T=1024, where a 32-byte window hides most of a verse and any long-range benefit of full
attention has room to appear.
Environment: T (1024), STEPS (600), B (8), WINDOWS ("32,64,128,256,full").
"""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np, torch
from arch_window import Net

DEV = "cuda" if torch.cuda.is_available() else "cpu"
T = int(os.environ.get("T", "1024"))
B = int(os.environ.get("B", "8"))
STEPS = int(os.environ.get("STEPS", "600"))
LR = 6e-4
KJV = os.path.join(HERE, "_paper/kjv.txt")
WINDOWS = [w.strip() for w in os.environ.get("WINDOWS", "32,64,128,256,full").split(",")]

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
    w = None if window == "full" else int(window)
    m = Net(vocab=260, d=128, k_blocks=2, passes=4, window=w).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        m.train()
        ids = tr[rng.integers(0, tr.shape[0], B)].to(DEV)
        lg = m(ids)
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        tot = n = 0
        for i in range(0, min(te.shape[0], 16), 4):
            ids = te[i:i + 4].to(DEV)
            lg = m(ids)
            tot += float(torch.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1), reduction="sum"))
            n += ids[:, 1:].numel()
    bpb = tot / 0.6931471805599453 / n
    print("  window %-6s | BPB %.3f | %.0fs" % (window, bpb, time.perf_counter() - t0), flush=True)
    return bpb

if __name__ == "__main__":
    tr, te = corpus()
    print("T=%d d=128 2x4 passes | %s | %d steps" % (T, DEV, STEPS), flush=True)
    print("windows: %s" % WINDOWS, flush=True)
    out = {}
    for w in WINDOWS:
        out[w] = run(w, tr, te)
    json.dump(out, open("window_sweep_t%d.json" % T, "w"), indent=1)
    best = min(out, key=out.get)
    print("best: %s at %.3f | full %.3f | small-vs-full %+.3f"
          % (best, out[best], out["full"], out[best] - out["full"]), flush=True)
    print("WINDOW-GPU-DONE", flush=True)
