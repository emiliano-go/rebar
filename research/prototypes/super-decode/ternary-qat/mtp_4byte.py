#!/usr/bin/env python3
"""Substantive multi-seed campaign: dense vs looped vs ternary vs ternary+looped vs MTP.

Doc-level held-out corpus from repo docs, 5 seeds, 2,400 steps.
Pre-registered: an arm is KEPT if its held-out BPB is >=0.05 better than dense;
KILLED if >0.1 worse; else UNRESOLVED. Writes campaign-results.json incrementally.
"""
import json, math, os, sys, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
BASE = "/home/eclipse/Documents/GitHub/rebar"
FDIR = "/data/agent-work/wt-super-decode/research/findings/2026-12/super-decode"
files = [BASE + "/docs/architecture/decoder.md", BASE + "/README.md",
         BASE + "/docs/architecture/training.md", FDIR + "/18-unified-row-stream-serving.md",
         FDIR + "/01-row-packed-band-sweeps.md", FDIR + "/13-outcome-credited-prefix-eviction.md"]
docs = []
for f in files:
    try: docs.append(open(f, errors="replace").read()[:8000])
    except Exception: pass
train_text = "\n".join(docs[:-1]); val_text = docs[-1]
TEXT = train_text + val_text; cut = len(train_text)
vocab = sorted(set(TEXT)); v = len(vocab); stoi = {c: i for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in TEXT]); W = 8
xs = torch.stack([data[i:i + W] for i in range(len(data) - W - 3)])
y1 = data[W:W + len(xs)]; y2 = data[W + 1:W + 1 + len(xs)]; y3 = data[W + 2:W + 2 + len(xs)]; y4 = data[W + 3:W + 3 + len(xs)]
tr = torch.arange(len(xs)) < cut - W
tr_x, tr_y1, tr_y2, tr_y3, tr_y4 = xs[tr], y1[tr], y2[tr], y3[tr], y4[tr]
va_x, va_y1, va_y2, va_y3, va_y4 = xs[~tr], y1[~tr], y2[~tr], y3[~tr], y4[~tr]
print(f"corpus {len(TEXT)} bytes, train {len(tr_x)}, val {len(va_x)}, vocab {v}", flush=True)

class Tiny(nn.Module):
    def __init__(self, mtp=False, mtp3=False, mtp4=False):
        super().__init__(); self.emb = nn.Embedding(v, 24)
        self.fc1 = nn.Linear(W * 24, 96); self.fc2 = nn.Linear(96, v)
        self.head2 = nn.Linear(96, v) if mtp else None
        self.head3 = nn.Linear(96, v) if mtp3 else None
        self.head4 = nn.Linear(96, v) if mtp4 else None
    def hidden(self, x):
        return F.relu(self.fc1(self.emb(x).flatten(1)))
    def forward(self, x, loop=False):
        h = self.hidden(x)
        if loop:
            w = getattr(self.fc1, "weight", None)
            if w is None: w = self.fc1.lin.weight
            h = h + F.relu(h @ w[:, :96].T)
        out = self.fc2(h)
        if self.head3 is not None:
            o2 = self.head2(h) + out
            o3 = self.head3(h) + o2
            if self.head4 is not None: return (out, o2, o3, self.head4(h) + o3)
            return (out, o2, o3)
        return (out, self.head2(h)) if self.head2 is not None else out

def tern(w):
    s = w.abs().mean().clamp_min(1e-8)
    return torch.clamp(torch.round(w / s), -1, 1) * s

class TLin(nn.Module):
    def __init__(self, lin): super().__init__(); self.lin = lin
    def forward(self, x):
        w = self.lin.weight; wq = w + (tern(w) - w).detach()
        return F.linear(x, wq, self.lin.bias)

def make(arm, seed):
    torch.manual_seed(seed)
    m = Tiny(mtp=arm.startswith("mtp"), mtp3=arm.endswith("hier3") or arm.endswith("hier4"), mtp4=arm.endswith("hier4"))
    if "ternary" in arm:
        m.fc1 = TLin(m.fc1); m.fc2 = TLin(m.fc2)
        if m.head2 is not None: m.head2 = TLin(m.head2)
    return m

def run(arm, seed, steps=2400):
    m = make(arm, seed); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(tr_x), (128,), generator=g)
        out = m(tr_x[idx], loop="loop" in arm)
        if isinstance(out, tuple):
            loss = F.cross_entropy(out[0], tr_y1[idx]) + F.cross_entropy(out[1], tr_y2[idx])
            if len(out) >= 3: loss = loss + F.cross_entropy(out[2], tr_y3[idx])
            if len(out) == 4: loss = loss + F.cross_entropy(out[3], tr_y4[idx])
        else:
            loss = F.cross_entropy(out, tr_y1[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        out = m(va_x, loop="loop" in arm)
        l1 = F.cross_entropy(out[0] if isinstance(out, tuple) else out, va_y1).item()
        l2 = F.cross_entropy(out[1], va_y2).item() if isinstance(out, tuple) else None
    return l1 / math.log(2), (None if l2 is None else l2 / math.log(2))

arms = ["dense", "mtp_hier3", "mtp_hier4"]
res = {}
for arm in arms:
    res[arm] = []
    for seed in range(7):
        bpb, bpb2 = run(arm, seed)
        res[arm].append({"seed": seed, "bpb": round(bpb, 4), "bpb2": None if bpb2 is None else round(bpb2, 4)})
        json.dump(res, open("mtp-4byte.json", "w"), indent=1)
        print(arm, seed, round(bpb, 4), None if bpb2 is None else round(bpb2, 4), flush=True)
base = sum(r["bpb"] for r in res["dense"]) / 7
summary = {}
for arm in arms:
    mean = sum(r["bpb"] for r in res[arm]) / 7
    spread = max(r["bpb"] for r in res[arm]) - min(r["bpb"] for r in res[arm])
    d = mean - base
    summary[arm] = {"mean": round(mean, 4), "spread": round(spread, 4), "delta_vs_dense": round(d, 4),
                    "verdict": "KEEP" if d <= -0.05 else ("KILL" if d > 0.1 else "UNRESOLVED")}
json.dump({"arms": res, "summary": summary}, open("mtp-4byte.json", "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)
