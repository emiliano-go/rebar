"""RZO (zeroth-order, forward-only) vs Adam on rebar's last block.

Claim under test (RZO / "Backpropagation-free" line of work, DeepSeek-R1 use):
forward-only updates reach comparable loss with less memory and no backward.

We freeze everything but the last block's params and give each arm the same
number of *steps*; report val CE on held-out intent streams plus peak VRAM.
This is a smoke test at 3.1M scale, not a convergence claim.
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import train_intent as ti

dev = "cuda"
CK = "/data/ornith-byte/rebar8_intent_v3d.pt"
DATA = "/data/ornith-byte/intent_v3e"
SEQ = 192
STEPS = 120
N_SAMPLES = 4
SIGMA = 0.05
LR = 3e-4

rows = [json.loads(l_) for l_ in open(DATA + "/train.jsonl")]
val = [json.loads(l_) for l_ in open(DATA + "/val.jsonl")]


def streams(rs, seq=SEQ):
    out, cur = [], [ti.EOT]
    for r in rs:
        ex = ti.enc(r)
        if len(cur) + len(ex) > seq:
            out.append(cur + [ti.EOT] * (seq - len(cur)))
            cur = [ti.EOT]
        cur = cur + ex
    if len(cur) > 1:
        out.append(cur + [ti.EOT] * (seq - len(cur)))
    return [s[:seq] for s in out]


tr = streams(rows)
va = streams(val)
print("train streams %d  val streams %d" % (len(tr), len(va)), flush=True)

m, ck, kw, pidx = ti.load_model(CK, dev)
block = m.blocks[-1]
for p in m.parameters():
    p.requires_grad_(False)
params = [p for p in block.parameters()]
for p in params:
    p.requires_grad_(True)
sizes = [p.numel() for p in params]
total = sum(sizes)
print("last-block params %d" % total, flush=True)


def batch(ss, i, bs=2):
    b = torch.tensor([ss[(i * bs + j) % len(ss)] for j in range(bs)],
                     device=dev, dtype=torch.long)
    return b


@torch.no_grad()
def ce(ss, n=6):
    m.eval()
    tot, cnt = 0.0, 0
    for i in range(min(n, len(ss))):
        b = torch.tensor([ss[i]], device=dev, dtype=torch.long)
        lg, _ = m(b, ids_cpu=b.cpu())
        tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, 260), b[:, 1:].reshape(-1)))
        cnt += 1
    m.train()
    return tot / max(1, cnt)


def get_vec():
    return torch.cat([p.data.reshape(-1) for p in params]).clone()


def set_vec(v):
    o = 0
    for p, s in zip(params, sizes):
        p.data.copy_(v[o:o + s].view(p.shape))
        o += s


base = ce(va)
print("val CE baseline %.4f" % base, flush=True)

# --- arm 1: Adam (backward) -------------------------------------------------
theta0 = get_vec()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
opt = torch.optim.AdamW(params, lr=LR)
t0 = time.time()
for i in range(STEPS):
    b = batch(tr, i)
    lg, _ = m(b, ids_cpu=b.cpu())
    loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260), b[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    if (i + 1) % 60 == 0:
        print("  adam %d/%d loss %.4f (%.0fs)"
              % (i + 1, STEPS, float(loss), time.time() - t0), flush=True)
adam_ce = ce(va)
adam_vram = torch.cuda.max_memory_allocated() / 2**20
print("ADAM  val CE %.4f  peak %.0f MiB  %.0fs"
      % (adam_ce, adam_vram, time.time() - t0), flush=True)

# --- arm 2: RZO (forward only) ---------------------------------------------
set_vec(theta0)
for p in params:
    p.requires_grad_(False)
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
theta = theta0.clone()


@torch.no_grad()
def loss_at(v, i):
    set_vec(v)
    b = batch(tr, i)
    lg, _ = m(b, ids_cpu=b.cpu())
    return float(F.cross_entropy(lg[:, :-1].reshape(-1, 260), b[:, 1:].reshape(-1)))


for i in range(STEPS):
    z = torch.randn_like(theta)
    grad = torch.zeros_like(theta)
    tot = 0.0
    for _ in range(N_SAMPLES):
        l_ = loss_at(theta + SIGMA * z, i)
        tot += l_
        grad += l_ * z
    theta -= (LR / (N_SAMPLES * SIGMA)) * grad
    if (i + 1) % 60 == 0:
        print("  rzo  %d/%d loss %.4f (%.0fs)"
              % (i + 1, STEPS, tot / N_SAMPLES, time.time() - t0), flush=True)

set_vec(theta)
rzo_ce = ce(va)
rzo_vram = torch.cuda.max_memory_allocated() / 2**20
print("RZO   val CE %.4f  peak %.0f MiB  %.0fs"
      % (rzo_ce, rzo_vram, time.time() - t0), flush=True)

print("RESULT | base %.4f | adam %.4f (%.0f MiB) | rzo %.4f (%.0f MiB)"
      % (base, adam_ce, adam_vram, rzo_ce, rzo_vram), flush=True)
