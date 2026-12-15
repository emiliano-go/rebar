"""Thinking while reading: do inserted compute-only tokens improve a byte LM?

A pause token injected between chunks carries NO information about the text - it is pure extra
computation (block applications) that later predictions can draw on. Any BPB gain is therefore
attributable to compute at ingestion time, not to more context or more data. This is the
cheapest possible test of "make the model think while reading". Baseline: same model, steps,
seed, no pause tokens.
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

T, B, LR = 256, 8, 6e-4
STEPS = int(os.environ.get("STEPS", "1000"))
PAUSE = 258
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:2_000_000]
    t = torch.tensor([b if b < 256 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

def make_pair(ids, every):
    rows, labs = [], []
    for r in ids:
        if every is None:
            rows.append(r)
            labs.append(r.clone())
        else:
            parts = []
            for i in range(0, r.numel(), every):
                parts.append(r[i:i + every])
                if i + every < r.numel():
                    parts.append(torch.tensor([PAUSE]))
            row = torch.cat(parts)
            lab = row.clone()
            lab[row == PAUSE] = -100
            rows.append(row)
            labs.append(lab)
    L = max(len(x) for x in rows)
    I_ = torch.full((len(rows), L), 32, dtype=torch.long)
    La = torch.full((len(rows), L), -100, dtype=torch.long)
    for j, (x, y) in enumerate(zip(rows, labs)):
        I_[j, :len(x)] = x
        La[j, :len(y)] = y
    return I_, La

def run(every, tr, te):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=4)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        ids = tr[rng.integers(0, tr.shape[0], B)]
        I_, La = make_pair(ids, every)
        lg = m(I_)
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                                 La[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        tot = n = 0
        for i in range(0, min(te.shape[0], 32), 8):
            I_, La = make_pair(te[i:i + 8], every)
            lg = m(I_)
            lt = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                                    La[:, 1:].reshape(-1), reduction="none")
            mask = La[:, 1:].reshape(-1) != -100
            tot += float(lt[mask].sum())
            n += int(mask.sum())
    bpb = tot / 0.6931471805599453 / n
    label = "no pause" if every is None else "every %d" % every
    print("  %-12s | BPB %.3f | %.0fs" % (label, bpb, time.perf_counter() - t0), flush=True)
    return bpb

if __name__ == "__main__":
    tr, te = corpus()
    print("thinking-while-reading: pause tokens carry zero information, pure compute", flush=True)
    print("d=128, 2 blocks x 4 passes, T=%d, %d steps, PAUSE id %d" % (T, STEPS, PAUSE), flush=True)
    out = {}
    for every in (None, 64, 32):
        out["no pause" if every is None else str(every)] = run(every, tr, te)
    import json
    json.dump(out, open("pause_sweep.json", "w"), indent=1)
    print("PAUSE-SWEEP-DONE", flush=True)
