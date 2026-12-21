#!/usr/bin/env python3
"""Real-weight 7-bit quantization quality probe (weight-only).

Per output row symmetric 7-bit: s = max|w|/63, w' = clamp(round(w/s), -63, 63) * s.
Variants: all weights 7-bit; embedding/head kept f32. Reports final-logit KL and
top-1 vs the unmodified arm on short texts. CPU only, 1 thread.
"""
import os, sys, json, statistics
import torch
REPO = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(REPO, "model"))
from loader import load_arm
CKPT = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
TEXTS = ["add milk to my shopping list", "remind me to call the dentist on friday at 3pm",
         "list the files in the current directory and show their sizes",
         "the quick brown fox jumps over the lazy dog while the sun sets slowly",
         "def f(x):\n    return x * 2 + 1\n",
         "SELECT name, size FROM files WHERE size > 1024 ORDER BY size DESC;"]
def ids_of(t): return torch.tensor([[b for b in t.encode()]])
def logits(model, t):
    with torch.no_grad():
        o = model(ids_of(t))
    lg = o[0] if isinstance(o, tuple) else o
    return lg[0].float()
def kl(p, q):
    lp, lq = torch.log_softmax(p, -1), torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())
def top1(p, q): return float((p.argmax(-1) == q.argmax(-1)).float().mean())
def q7_(p, bits=7):
    with torch.no_grad():
        m = p.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s = m / (2 ** (bits - 1) - 1)
        p.copy_(torch.clamp(torch.round(p / s), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s)
def main():
    torch.set_num_threads(1)
    model, ck = load_arm(CKPT); model.eval()
    base = {t: logits(model, t) for t in TEXTS}
    params = [(n, p) for n, p in model.named_parameters() if p.numel() > 1]
    saved = {n: p.detach().clone() for n, p in params}
    out = {}
    for name, keep_emb in (("all7", False), ("emb_f32_7", True)):
        for n, p in params:
            p.copy_(saved[n])
            if keep_emb and ("emb" in n or "head" in n): continue
            if p.ndim >= 1: q7_(p)
        got = {t: logits(model, t) for t in TEXTS}
        kls = [kl(base[t], got[t]) for t in TEXTS]; t1 = [top1(base[t], got[t]) for t in TEXTS]
        out[name] = {"kl_mean": round(statistics.mean(kls), 5), "kl_max": round(max(kls), 5), "top1": round(statistics.mean(t1), 4)}
    for n, p in params: p.copy_(saved[n])
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "q7-results.json"), "w"), indent=1)
if __name__ == "__main__": main()
