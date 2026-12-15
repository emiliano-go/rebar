"""Clean 2x2 for the recall-training claim.

The earlier comparison changed TWO things at once - in-context repetition AND answer-only supervision -
so its result (plain CE 0.98 vs 0.84) described the combination and neither factor alone. This separates
them:

                  all tokens supervised   answer-only supervised
  no repeat              cell A                  cell B
  repeat twice           cell C                  cell D

Same model, same task (4 keys, 1-digit values), same steps, same seed.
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

DEV = "cpu"
KEYS = "abcd"
STEPS, B, LR = int(os.environ.get("STEPS", 3000)), 32, 3e-3

def mk(rng):
    vals = rng.choice(np.arange(10), size=len(KEYS), replace=False)
    return {k: str(v) for k, v in zip(KEYS, vals)}

def build(kv, q, repeat):
    body = " ".join("%s=%s" % (k, kv[k]) for k in KEYS)
    if repeat:
        body = body + " " + body
    p = "%s q=%s? " % (body, q)
    return p, p + kv[q]

def batch(rng, repeat, mask, n):
    I_, L = [], []
    for _ in range(n):
        kv = mk(rng)
        q = KEYS[rng.integers(0, len(KEYS))]
        p, full = build(kv, q, repeat)
        t = [min(259, b) for b in full.encode()]
        lab = list(t)
        if mask:
            for i in range(len(p)):
                lab[i] = -100
        I_.append(t)
        L.append(lab)
    mx = max(len(x) for x in I_)
    Ti = torch.full((n, mx), 32, dtype=torch.long)
    Tl = torch.full((n, mx), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(I_, L)):
        Ti[i, :len(x)] = torch.tensor(x)
        Tl[i, :len(y)] = torch.tensor(y)
    return Ti, Tl

def evaluate(m, repeat, n=64):
    rng = np.random.default_rng(999)
    hit = 0
    m.eval()
    with torch.no_grad():
        for _ in range(n):
            kv = mk(rng)
            q = KEYS[rng.integers(0, len(KEYS))]
            p, _ = build(kv, q, repeat)
            cur = torch.tensor([[min(259, b) for b in p.encode()]])
            nx = int(m(cur)[0, -1].argmax())
            hit += (chr(nx) == kv[q])
    return hit / n

def cell(repeat, mask):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=2)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        I_, L = batch(rng, repeat, mask, B)
        lg = m(I_)
        lt = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), L[:, 1:].reshape(-1),
                                               ignore_index=-100, reduction="none")
        mk_ = (L[:, 1:].reshape(-1) != -100)
        loss = lt[mk_].mean() if mk_.any() else lt.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return evaluate(m, repeat), time.perf_counter() - t0

if __name__ == "__main__":
    print("2x2: repeat x answer-only supervision | 4 keys, 1 digit, %d steps" % STEPS, flush=True)
    out = {}
    for repeat in (False, True):
        for mask in (False, True):
            acc, dt = cell(repeat, mask)
            tag = "%s%s" % ("repeat" if repeat else "no-repeat", " | answer-only" if mask else " | all tokens")
            out[tag] = acc
            print("  %-30s accuracy %.2f  (%.0fs)" % (tag, acc, dt), flush=True)
    import json
    json.dump(out, open("recall_2x2.json", "w"), indent=1)
    print("\n  repetition effect   (all-token)  : %+.2f" % (out["repeat | all tokens"] - out["no-repeat | all tokens"]), flush=True)
    print("  masking effect      (no repeat)  : %+.2f" % (out["no-repeat | answer-only"] - out["no-repeat | all tokens"]), flush=True)
    print("  both combined                    : %+.2f" % (out["repeat | answer-only"] - out["no-repeat | all tokens"]), flush=True)
    print("RECALL-2X2-DONE", flush=True)
