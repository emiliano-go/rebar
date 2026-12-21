#!/usr/bin/env python3
"""Key/query second-moment spectra of the shipped arm on real byte streams.

Hooks scaled_dot_product_attention, records q,k,v per layer/head, and reports
the covariance eigenvalue spectrum of the post-RoPE keys and queries:
condition number, participation ratio, and the anisotropy factor
A = d * sum(l^2) / (sum l)^2  (1 = isotropic, d = rank one).  A is exactly the
factor by which the expected squared degree-2 interference exceeds the
isotropic Welch floor, so it upper-bounds the capacity whitening can restore.
"""
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
FILES = ["README.md", "model/v6.py", "AGENTS.md", "research/findings/2026-12/super-transformers/INDEX.md"]
REC = []


def sdpa_probe(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, enable_gqa=False):
    REC.append((q.detach(), k.detach(), v.detach()))
    s = q @ k.transpose(-2, -1) * (scale if scale is not None else 1.0 / math.sqrt(q.size(-1)))
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else s + attn_mask
    a = torch.softmax(s, dim=-1)
    return a @ v


def spectrum(x):
    # x: (N, d) rows
    x = x - x.mean(0, keepdim=True)
    C = x.T @ x / max(1, x.shape[0])
    lam = torch.linalg.eigvalsh(C).clamp_min(0)
    tr = float(lam.sum())
    d = lam.numel()
    return {"cond": float(lam[-1] / lam[0].clamp_min(1e-12)),
            "pr": float(tr ** 2 / float((lam ** 2).sum())),
            "aniso": float(d * float((lam ** 2).sum()) / max(tr ** 2, 1e-12)),
            "lam": [round(float(v), 5) for v in lam]}


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    torch.nn.functional.scaled_dot_product_attention = sdpa_probe
    base = WT
    texts = []
    for rel in FILES:
        p = os.path.join(base, rel)
        if os.path.exists(p):
            raw = open(p, "rb").read()[:400]
            texts.append(raw)
    if not texts:
        texts = [b"the quick brown fox jumps over the lazy dog " * 10]
    acc = {}
    for raw in texts:
        ids = torch.tensor([[b for b in raw]])
        REC.clear()
        with torch.no_grad():
            model(ids)
        for li, (q, k, v) in enumerate(REC):
            # (1, H, K, hd) for k; q may be (1,H,T,hd)
            for h in range(k.shape[1]):
                kh = k[0, h].reshape(-1, k.shape[-1])
                qh = q[0, h].reshape(-1, q.shape[-1])
                for nm, sp in (("k", spectrum(kh)), ("q", spectrum(qh))):
                    key = (li, h, nm)
                    a = acc.setdefault(key, {"cond": 0.0, "pr": 0.0, "aniso": 0.0, "n": 0})
                    for f in ("cond", "pr", "aniso"):
                        a[f] += sp[f]
                    a["n"] += 1
    for key in acc:
        for f in ("cond", "pr", "aniso"):
            acc[key][f] /= acc[key]["n"]
    out = {f"L{li}.h{h}.{nm}": {f: acc[(li, h, nm)][f] for f in ("cond", "pr", "aniso")}
           for (li, h, nm) in acc}
    with open(os.path.join(RESULTS, "arm_key_spectrum.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("layer |  k-cond  k-aniso  k-pr  |  q-cond  q-aniso  q-pr")
    for li in range(8):
        ks = [acc[(li, h, "k")] for h in range(4) if (li, h, "k") in acc]
        qs = [acc[(li, h, "q")] for h in range(4) if (li, h, "q") in acc]
        if not ks:
            continue
        m = lambda xs, f: sum(x[f] for x in xs) / len(xs)
        print(f"{li:5d} | {m(ks,'cond'):7.2f} {m(ks,'aniso'):7.2f} {m(ks,'pr'):5.2f} | "
              f"{m(qs,'cond'):7.2f} {m(qs,'aniso'):7.2f} {m(qs,'pr'):5.2f}")


if __name__ == "__main__":
    main()
