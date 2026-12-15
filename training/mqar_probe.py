"""MQAR-byte capacity probe: can this architecture learn associative recall at all,
and at what pair count does it break? (Zoology-style, byte-level.)

Layout: [EOT] (key value)* (query-key value)* with 2-byte keys and 2-byte values drawn
from printable bytes. Loss on query value bytes only. The 600-step attempts that sat at
chance were orders below the induction phase-change scale, so this runs an order of
magnitude longer with a cosine schedule and reports byte accuracy and exact-value
accuracy on fresh draws.

Usage: python mqar_probe.py PAIRS STEPS D BATCH LR
"""
import sys
import random
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from model.v6 import Rebar6

PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 64
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
D = int(sys.argv[3]) if len(sys.argv) > 3 else 128
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 64
LR = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
WB = int(sys.argv[6]) if len(sys.argv) > 6 else 2  # key bytes == value bytes

dev = "cuda"
torch.manual_seed(0)
rng = random.Random(0)
import os
m = Rebar6(d=D, layers=8, levels=4,
           copy_ngram=int(os.environ.get("COPY", "0") or 0), pointer_head=int(os.environ.get("PTR", "0") or 0)).to(dev)
m.window = 8192
m.win_kv = 8192
m.carry = 8192
m.tile = 512
for b in m.blocks:
    b.window = 8192
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR*0.1)
UNIT = WB*2

def make(n):
    seqs, labs = [], []
    qa = os.environ.get("QA") == "1"
    for _ in range(n):
        pairs = [([rng.randrange(97,123) for _ in range(WB)],
                  [rng.randrange(97,123) for _ in range(WB)]) for _ in range(PAIRS)]
        s = [256]
        if not qa:
            for k,v in pairs:
                s += k+v
            full = [-100]*(len(s)-1)
            base = 1 + PAIRS*UNIT
            for qi in range(4):
                k, v = pairs[rng.randrange(PAIRS)]
                s += k+v
                for j in range(WB):
                    full[base + qi*UNIT + WB - 1 + j] = v[j]
        else:
            # doc sentences "the KEYL is VALW. " then queries "what is the KEYL? VALW"
            # loss only on value bytes. The query never repeats the doc phrasing.
            spans = []
            for k,v in pairs:
                s += [ord(c) for c in "the "] + k + [ord(c) for c in " is "] + v + [46, 32]
            full = [-100]*100000
            for qi in range(4):
                k, v = pairs[rng.randrange(PAIRS)]
                q = [ord(c) for c in "what is the "] + k + [63, 32]
                start = len(s) + len(q)
                s += q + v
                spans.append((start, v))
                for j in range(WB):
                    full[start + j - 1] = v[j]
            full = full[:len(s)-1]
        seqs.append(s)
        labs.append(full)
    L = len(seqs[0])
    ids = torch.tensor(seqs, dtype=torch.long)
    lab = torch.full((n, L-1), -100, dtype=torch.long)
    for i in range(n):
        lab[i] = torch.tensor(labs[i])
    return ids.to(dev), lab.to(dev)

def evaluate(n=64):
    ids, lab = make(n)
    m.eval()
    with torch.no_grad():
        out = m(ids)
        logits = out[0] if isinstance(out, tuple) else out
    m.train()
    pred = logits[:, :-1].argmax(-1)
    mask = lab >= 0
    acc = float((pred[mask] == lab[mask]).float().mean())
    ok = tot = 0
    pl, ll = pred.cpu(), lab.cpu()
    for i in range(n):
        cols = [j for j in range(ll.shape[1]) if int(ll[i, j]) >= 0]
        groups, cur = [], []
        for j in cols:
            if cur and j != cur[-1] + 1:
                groups.append(cur)
                cur = []
            cur.append(j)
        if cur:
            groups.append(cur)
        for g in groups:
            tot += 1
            if all(int(pl[i, j]) == int(ll[i, j]) for j in g):
                ok += 1
    return acc, ok/max(tot, 1)

CHUNK = int(os.environ.get("CHUNK", "0") or 0)
for step in range(1, STEPS+1):
    ids, lab = make(BATCH)
    if CHUNK:
        state = {}
        loss = 0
        for at in range(0, ids.shape[1] - 1, CHUNK):
            to = min(at + CHUNK, ids.shape[1] - 1)
            if to <= at:
                break
            piece = ids[:, at:to]
            out = m(piece, state=state, state_out=state)
            lg = out[0] if isinstance(out, tuple) else out
            part = F.cross_entropy(
                lg[:, :to-at-1].reshape(-1, lg.size(-1)) if to-at-1 > 0 else lg.reshape(-1, lg.size(-1)),
                lab[:, at:to-1].reshape(-1), ignore_index=-100,
                reduction="sum")
            loss = loss + part
        loss = loss / max(1, int((lab >= 0).sum()))
    else:
        out = m(ids)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               lab.reshape(-1), ignore_index=-100)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 500 == 0 or step == 1:
        a, e = evaluate()
        print("pairs=%d d=%d step %5d loss %.3f byte-acc %.3f exact-value %.3f"
              % (PAIRS, D, step, float(loss.detach()), a, e), flush=True)
print("MQAR-DONE pairs=%d d=%d final byte-acc/exact above" % (PAIRS, D))
