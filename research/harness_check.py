"""Before trusting the recall comparison, prove the harness can learn ANYTHING.

Two keys, one-digit values, 2000 steps. If a softmax-attention model cannot solve this, the harness
is broken and the recall experiment's null result means nothing.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np, torch
from arch_rope import Net

DEV = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = "ab"

def mk(rng):
    return {"a": str(rng.integers(0, 10)), "b": str(rng.integers(0, 10))}

def build(kv, q, repeat):
    body = " ".join("%s=%s" % (k, kv[k]) for k in KEYS)
    if repeat: body = body + " " + body
    p = "%s q=%s? " % (body, q)
    return p, p + kv[q]

def batch(rng, n=32):
    I, L = [], []
    for _ in range(n):
        kv = mk(rng); q = KEYS[rng.integers(0, len(KEYS))]
        p, full = build(kv, q, False)
        t = [min(259, b) for b in full.encode()]
        lab = [-100] * len(p) + [min(259, b) for b in kv[q].encode()]
        I.append(t); L.append(lab)
    mx = max(len(x) for x in I)
    Ti = torch.full((n, mx), 32, dtype=torch.long); Tl = torch.full((n, mx), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(I, L)):
        Ti[i, :len(x)] = torch.tensor(x); Tl[i, :len(y)] = torch.tensor(y)
    return Ti.to(DEV), Tl.to(DEV)

def evaluate(m, n=100):
    rng = np.random.default_rng(1234); hit = 0
    m.eval()
    with torch.no_grad():
        for _ in range(n):
            kv = mk(rng); q = KEYS[rng.integers(0, len(KEYS))]
            p, _ = build(kv, q, False)
            cur = torch.tensor([[min(259, b) for b in p.encode()]], device=DEV)
            nx = int(m(cur)[0, -1].argmax())
            hit += (chr(nx) == kv[q])
    return hit / n

torch.manual_seed(0); rng = np.random.default_rng(0)
m = Net(vocab=260, d=128, k_blocks=2, passes=2).to(DEV)
opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
for step in range(1, 2001):
    I, L = batch(rng)
    lg = m(I)
    lt = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), L[:, 1:].reshape(-1),
                                           ignore_index=-100, reduction="none")
    mask = (L[:, 1:].reshape(-1) != -100)
    loss = lt[mask].mean()
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 500 == 0:
        print("step %4d loss %.3f acc %.2f" % (step, float(loss), evaluate(m)), flush=True)
print("HARNESS-CHECK-DONE", flush=True)
