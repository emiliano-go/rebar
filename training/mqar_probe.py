"""MQAR-byte capacity probe: can this architecture learn associative recall at all,
and at what pair count does it break? (Zoology-style, byte-level.)

Layout: [EOT] (key value)* (query-key value)* with 2-byte keys and 2-byte values drawn
from printable bytes. Loss on query value bytes only. The 600-step attempts that sat at
chance were orders below the induction phase-change scale, so this runs an order of
magnitude longer with a cosine schedule and reports byte accuracy and exact-value
accuracy on fresh draws.

Usage: python mqar_probe.py PAIRS STEPS D BATCH LR
"""
import sys, random, math
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/model")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
import torch, torch.nn.functional as F
from model.v6 import Rebar6

PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 64
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
D = int(sys.argv[3]) if len(sys.argv) > 3 else 128
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 64
LR = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
WB = int(sys.argv[6]) if len(sys.argv) > 6 else 2  # key bytes == value bytes

dev = "cuda"
torch.manual_seed(0); rng = random.Random(0)
m = Rebar6(d=D, layers=8, levels=4).to(dev)
m.window = 8192; m.win_kv = 8192; m.carry = 8192; m.tile = 512
for b in m.blocks: b.window = 8192
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR*0.1)
UNIT = WB*2

def make(n):
    seqs, labs = [], []
    for _ in range(n):
        pairs = [([rng.randrange(32,127) for _ in range(WB)],
                  [rng.randrange(32,127) for _ in range(WB)]) for _ in range(PAIRS)]
        s = [256]
        for k,v in pairs: s += k+v
        full = [-100]*(PAIRS*UNIT + 4*UNIT)
        base = 1 + PAIRS*UNIT
        for qi in range(4):
            k, v = pairs[rng.randrange(PAIRS)]
            s += k+v
            for j in range(WB):
                full[base + qi*UNIT + WB - 1 + j] = v[j]
        seqs.append(s); labs.append(full)
    L = len(seqs[0])
    ids = torch.tensor(seqs, dtype=torch.long)
    lab = torch.full((n, L-1), -100, dtype=torch.long)
    for i in range(n): lab[i] = torch.tensor(labs[i])
    return ids.to(dev), lab.to(dev)

def evaluate(n=64):
    ids, lab = make(n)
    m.eval()
    with torch.no_grad():
        out = m(ids); logits = out[0] if isinstance(out, tuple) else out
    m.train()
    pred = logits[:, :-1].argmax(-1)
    mask = lab >= 0
    acc = float((pred[mask] == lab[mask]).float().mean())
    base = 1 + PAIRS*UNIT + WB - 1
    ok = 0
    for qi in range(4):
        ok += int((pred[:, base+qi*UNIT:base+qi*UNIT+WB]
                   == lab[:, base+qi*UNIT:base+qi*UNIT+WB]).all(-1).sum())
    return acc, ok/(n*4)

for step in range(1, STEPS+1):
    ids, lab = make(BATCH)
    out = m(ids); logits = out[0] if isinstance(out, tuple) else out
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                           lab.reshape(-1), ignore_index=-100)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 500 == 0 or step == 1:
        a, e = evaluate()
        print("pairs=%d d=%d step %5d loss %.3f byte-acc %.3f exact-value %.3f"
              % (PAIRS, D, step, float(loss.detach()), a, e), flush=True)
print("MQAR-DONE pairs=%d d=%d final byte-acc/exact above" % (PAIRS, D))
