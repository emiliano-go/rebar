#!/usr/bin/env python3
"""Calibration decomposition of the zero-shot CE ablation (finding 2026-12-21).

Same probe as probe_ce_ablation.py, plus maha@T variants: whitening followed
by a global temperature T, to separate the whitening direction from the
score-scale recalibration.

Every variant replaces only the score/read map inside scaled_dot_product_attention
of the shipped arm; no weight changes, no training.  Variants:

  base      q k^T / sqrt(hd)
  maha      Mahalanobis scores q^T Sigma^-1 k with Sigma = key covariance
  maha_t    maha, rescaled to match the base score standard deviation
  qwhite    whiten only the query
  kwhite    whiten only the key
  rowstd    per-row standardisation of the base scores (learned bandwidth)
  entmax    entmax-1.5 (sparse softmax) on the base scores

Reports mean CE over the evaluation byte stream and the delta to base.
"""
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
VARIANT = ["base"]
FILES = [
    "research/findings/2026-12/super-transformers/synthesis.md",
    "research/findings/2026-12/super-decode/papers-read.md",
    "tool_system/README.md",
    "docs/architecture.md",
]


def whitener(k, ridge=1e-3):
    # k: (..., K, hd)
    x = k.reshape(-1, k.shape[-1])
    x = x - x.mean(0, keepdim=True)
    C = x.T @ x / x.shape[0]
    d = C.shape[0]
    C = C + ridge * (C.diagonal().mean() + 1e-12) * torch.eye(d)
    evals, evecs = torch.linalg.eigh(C)
    W = evecs @ torch.diag(evals.clamp_min(1e-12).rsqrt()) @ evecs.T
    return W


def entmax15(s, dim=-1):
    # entmax-1.5 via the threshold form: p_i = max(s_i - tau, 0)^2, sum p = 1
    lo = s.max(dim=dim, keepdim=True).values - 2.0
    hi = s.max(dim=dim, keepdim=True).values
    for _ in range(40):
        tau = (lo + hi) / 2
        p = (s - tau).clamp_min(0) ** 2
        z = p.sum(dim=dim, keepdim=True)
        lo = torch.where(z > 1, tau, lo)
        hi = torch.where(z > 1, hi, tau)
    tau = (lo + hi) / 2
    p = (s - tau).clamp_min(0) ** 2
    return p / p.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def sdpa_probe(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, enable_gqa=False):
    scale = scale if scale is not None else 1.0 / math.sqrt(q.size(-1))
    var = VARIANT[0]
    temp = None
    if "@" in var:
        var, t = var.split("@")
        temp = float(t)
    qq, kk = q, k
    if var in ("maha", "maha_t", "qwhite", "kwhite"):
        W = whitener(k)
        if var in ("maha", "maha_t", "qwhite"):
            qq = q @ W
        if var in ("maha", "maha_t", "kwhite"):
            kk = k @ W
    s = qq @ kk.transpose(-2, -1) * scale
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf"))
    if var in ("maha_t", "maha_t_fixed"):
        sb = q @ k.transpose(-2, -1) * scale
        if attn_mask is not None:
            sb = sb.masked_fill(~attn_mask, float("-inf"))
        if var == "maha_t_fixed" and attn_mask is not None:
            m = attn_mask
            def astd(x):
                xx = torch.where(m, x, torch.zeros_like(x))
                cnt = m.sum(-1, keepdim=True).clamp_min(1)
                mu = xx.sum(-1, keepdim=True) / cnt
                var_ = (torch.where(m, (x - mu) ** 2, torch.zeros_like(x))).sum(-1, keepdim=True) / cnt
                return var_.clamp_min(1e-12).sqrt()
            s = s * (astd(sb) / astd(s).clamp_min(1e-6))
        else:
            def std(x):
                x = torch.nan_to_num(x, neginf=0.0)
                return x.std(dim=-1, keepdim=True)
            s = s * (std(sb) / std(s).clamp_min(1e-6))
    if var == "temp":
        sd = torch.nan_to_num(s, neginf=0.0).std(dim=-1, keepdim=True).clamp_min(1e-6)
        s = s / sd
    if var.startswith("tempg"):
        s = s * float(var[5:])
    if temp is not None:
        s = s * temp
    if var == "rowstd":
        mu = s.mean(dim=-1, keepdim=True)
        sd = torch.nan_to_num(s, neginf=0.0).std(dim=-1, keepdim=True).clamp_min(1e-6)
        s = (s - mu) / sd
    a = entmax15(s) if var == "entmax" else torch.softmax(s, dim=-1)
    a = torch.nan_to_num(a, nan=0.0)
    return a @ v


def ce_variant(model, texts, variant):
    VARIANT[0] = variant
    tot, n = 0.0, 0
    with torch.no_grad():
        for ids in texts:
            out = model(ids)
            logits = (out[0] if isinstance(out, tuple) else out).float()
            lp = torch.log_softmax(logits[:, :-1], -1)
            tgt = ids[:, 1:]
            tot += float(-lp.gather(-1, tgt[..., None]).sum())
            n += tgt.numel()
    return tot / n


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
            raw = open(p, "rb").read()[:600]
            texts.append(torch.tensor([[b for b in raw]]))
    variants = ["base", "maha", "maha_t", "qwhite", "kwhite",
                "tempg1.5", "tempg2.5", "tempg3.5", "tempg5.0",
                "maha@1.5", "maha@2.5", "maha@3.5"]
    res = {}
    for v in variants:
        res[v] = ce_variant(model, texts, v)
        print(f"{v:8s} CE={res[v]:.4f}  d={res[v]-res['base']:+.4f}")
    with open(os.path.join(RESULTS, "ce_ablation.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
