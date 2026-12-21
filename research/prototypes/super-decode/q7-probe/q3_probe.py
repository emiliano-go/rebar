#!/usr/bin/env python3
"""Ternary (1.58-bit) post-training probe: precursor for a ternary training arm.

Per output row: s = mean(|w|) (clamped), q = clamp(round(w/s), -1, 1), w' = q*s.
Embedding/head kept f32. Reports final-logit KL and top-1 vs the unmodified arm.
CPU only, 1 thread. This is not training; it measures how far ternary weights are
from the current arm, which decides whether the arm needs retraining.
"""
import os, sys, json, statistics, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q7_probe as b
def q3_(p):
    with torch.no_grad():
        s = p.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        p.copy_(torch.clamp(torch.round(p / s), -1, 1) * s)
def main():
    torch.set_num_threads(1)
    model, ck = b.load_arm(b.CKPT); model.eval()
    base = {t: b.logits(model, t) for t in b.TEXTS}
    params = [(n, p) for n, p in model.named_parameters() if p.numel() > 1]
    saved = {n: p.detach().clone() for n, p in params}
    out = {}
    for keep_emb in (True, False):
        for n, p in params:
            p.copy_(saved[n])
            if keep_emb and ("emb" in n or "head" in n): continue
            q3_(p)
        got = {t: b.logits(model, t) for t in b.TEXTS}
        kls = [b.kl(base[t], got[t]) for t in b.TEXTS]; t1 = [b.top1(base[t], got[t]) for t in b.TEXTS]
        out["emb_f32" if keep_emb else "all3"] = {"kl_mean": round(statistics.mean(kls), 5), "kl_max": round(max(kls), 5), "top1": round(statistics.mean(t1), 4)}
    for n, p in params: p.copy_(saved[n])
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "q3-results.json"), "w"), indent=1)
if __name__ == "__main__": main()
