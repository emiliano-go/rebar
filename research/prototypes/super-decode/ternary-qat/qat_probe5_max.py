#!/usr/bin/env python3
"""From-scratch ternary QAT vs dense baseline, CPU, tiny MLP, no external data.

Pre-registered: ternary QAT is within 0.1 BPB of dense after the same budget;
KILL if it is >0.3 BPB worse. 2 seeds, same init and batch order per pair.
Not LME/BFCL training; not product code.
"""
import json, math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)

TEXT = ("the decoder reads bytes and proposes one canonical request at a time. "
        "a small model must keep the rules it can and ask when it cannot. "
        "memory that is written once and read often should be cheap to restore. "
        "the worker pool hands out batches and each worker acknowledges its own line. "
        "a band is a chunk of positions and the ring keeps the recent ones. "
        "quantization trades bytes for accuracy and the trade must be measured. "
        "speculation drafts several bytes and verifies them in one pass. "
        "the prefix cache stores pages by tenant and by model fingerprint. "
        "prefill is compute bound while decode is bound by the weights. "
        "a proof of a bound is only as good as its assumptions. ") * 8
vocab = sorted(set(TEXT)); v = len(vocab)
stoi = {c: i for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in TEXT])
W = 8
xs = torch.stack([data[i:i + W] for i in range(len(data) - W)])
ys = data[W:]
cut = int(0.8 * len(xs))
tr_x, tr_y, va_x, va_y = xs[:cut], ys[:cut], xs[cut:], ys[cut:]

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(v, 24)
        self.fc1 = nn.Linear(W * 24, 96)
        self.fc2 = nn.Linear(96, v)
    def forward(self, x):
        return self.fc2(F.relu(self.fc1(self.emb(x).flatten(1))))

def tern(w):
    s = (w.abs().max() / 2).clamp_min(1e-8)
    return torch.clamp(torch.round(w / s), -1, 1) * s

class TLin(nn.Module):
    def __init__(self, lin): super().__init__(); self.lin = lin
    def forward(self, x):
        w = self.lin.weight
        wq = w + (tern(w) - w).detach()
        return F.linear(x, wq, self.lin.bias)

def run(seed, ternary, steps=600):
    torch.manual_seed(seed)
    m = Tiny()
    if ternary:
        m.fc1 = TLin(m.fc1); m.fc2 = TLin(m.fc2)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(tr_x), (128,), generator=g)
        loss = F.cross_entropy(m(tr_x[idx]), tr_y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        va = F.cross_entropy(m(va_x), va_y).item()
    return va / math.log(2)

res = {"dense": [], "ternary": []}
for seed in range(5):
    res["dense"].append(round(run(seed, False), 4))
    res["ternary"].append(round(run(seed, True), 4))
res["dense_mean"] = round(sum(res["dense"]) / 5, 4)
res["ternary_mean"] = round(sum(res["ternary"]) / 5, 4)
res["gap_bpb"] = round(res["ternary_mean"] - res["dense_mean"], 4)
res["verdict"] = "keep" if res["gap_bpb"] <= 0.1 else ("kill" if res["gap_bpb"] > 0.3 else "borderline")
print(json.dumps(res, indent=1))
