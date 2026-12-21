#!/usr/bin/env python3
"""Which associative-memory read fits the shipped arm's own KV geometry?

Hooks scaled_dot_product_attention, keeps the post-RoPE keys and values of a
long byte stream per layer/head, and for sampled stored positions j asks each
read to reconstruct v_j from the bank using q = k_j:

  hebb     y = sum_i (k_j.k_i) v_i                     state d*dv
  psd      y = sum_i (k_j.k_i)^2 v_i                   state d*d*dv
  mp       y[b] = max_i (max_a (k_j[a]+k_i[a]) + v_i[b])   state d*dv
  lse_b    y[b] = logsumexp_i(b*(k_j.k_i) + b*v_i[b])/b    state is the bank
  softmax  y = sum_i softmax(b k_j.k_i) v_i

For every read the best scalar rescaling is fitted before measuring MSE, so
the comparison is about direction, not scale.  Also reports the margin
statistics of the max-plus read and the exactness-condition satisfaction rate.
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
FILES = ["model/v6.py", "research/findings/2026-12/super-transformers/INDEX.md", "AGENTS.md",
         "README.md", "tool_system/README.md", "model/carry.py", "training/intent_data.py",
         "research/findings/2026-12/super-transformers/synthesis.md"]
REC = []


def sdpa_probe(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, enable_gqa=False):
    REC.append((q.detach(), k.detach(), v.detach()))
    s = q @ k.transpose(-2, -1) * (scale if scale is not None else 1.0 / math.sqrt(q.size(-1)))
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else s + attn_mask
    a = torch.softmax(s, dim=-1)
    return a @ v


def lse_read(scores, V, beta):
    # scores: (N,), V: (N, dv) -> (dv,)
    z = beta * (scores[:, None] + V)
    m = z.max(0)
    return (m + np.log(np.exp(z - m).sum(0))) / beta


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    torch.nn.functional.scaled_dot_product_attention = sdpa_probe
    texts = []
    for rel in FILES:
        p = os.path.join(WT, rel)
        if os.path.exists(p):
            texts.append(open(p, "rb").read()[:500])
    acc = {}
    for raw in texts:
        ids = torch.tensor([[b for b in raw]])
        REC.clear()
        with torch.no_grad():
            model(ids)
        for li, (q, k, v) in enumerate(REC):
            for h in range(k.shape[1]):
                K = k[0, h].numpy().astype(np.float64)
                V = v[0, h].numpy().astype(np.float64)
                Q = q[0, h].numpy().astype(np.float64)
                N = K.shape[0]
                # restrict to the causal within-tile part: use stored j >= 64
                js = np.linspace(64, N - 1, min(48, N - 64), dtype=int)
                for j in js:
                    kj, vj = K[j], V[j]
                    sc = K[:j + 1] @ kj
                    Vp = V[:j + 1]
                    reads = {"hebb": sc @ Vp,
                             "psd": (sc ** 2) @ Vp}
                    # max-plus-score memory, exact read over stored pairs
                    mp = (K[:j + 1] + kj[None, :]).max(1)          # max_a score
                    mpv = mp[:, None] + Vp
                    reads["mp"] = mpv.max(0)
                    for beta in (1.0, 2.0, 4.0, 8.0):
                        reads[f"lse{beta:g}"] = lse_read(sc, Vp, beta)
                    # softmax attention at the arm's own scale
                    p = np.exp(sc - sc.max())
                    p /= p.sum()
                    reads["softmax"] = p @ Vp
                    Vw = Vp - Vp.mean(0, keepdims=True)
                    Cv = Vw.T @ Vw / Vw.shape[0] + 1e-3 * np.eye(Vp.shape[1])
                    ev, evec = np.linalg.eigh(Cv)
                    Wv = evec @ np.diag(ev.clip(1e-12) ** -0.5) @ evec.T
                    Vpw = Vp @ Wv
                    reads["hebb_wv"] = sc @ Vpw
                    reads["psd_wv"] = (sc ** 2) @ Vpw
                    tgt_w = Vpw[j]
                    for name, y in reads.items():
                        denom = float(y @ y) or 1e-12
                        target = tgt_w if name.endswith("_wv") else vj
                        alpha = float(y @ target) / denom
                        mse = float(np.sum((alpha * y - target) ** 2) / target.size)
                        cos = float(y @ target) / (np.linalg.norm(y) * np.linalg.norm(target) + 1e-12)
                        rec = acc.setdefault(name, {"mse": 0.0, "cos": 0.0,
                                                    "margin_ok": 0.0, "n": 0,
                                                    "cos2": 0.0})
                        rec["cos2"] += cos * cos
                        rec["mse"] += mse
                        rec["cos"] += cos
                        rec["n"] += 1
                        # exactness margin for mp: best other score + max_b dv
                        if name == "mp":
                            s_other = np.delete(mp, j if j < len(mp) else -1) if j < len(mp) else mp
                            gap = float(mp[j] - (s_other.max() if s_other.size else -np.inf))
                            vgap = float(np.max(np.abs(Vp - vj[None, :])) * 2)
                            rec["margin_ok"] += float(gap > vgap)
    out = {name: {f: rec[f] / rec["n"] for f in ("mse", "cos", "margin_ok")}
           for name, rec in acc.items()}
    for name, rec in acc.items():
        n = rec["n"]
        out[name]["cos_se"] = float((max(0.0, rec["cos2"] / n - (rec["cos"] / n) ** 2) / n) ** 0.5)
    with open(os.path.join(RESULTS, "arm_read_geometry.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{'read':8s} {'mse':>8s} {'cos':>7s} {'margin_ok':>9s}")
    for name in ["hebb", "psd", "hebb_wv", "psd_wv", "mp", "lse1", "lse2", "lse4", "lse8", "softmax"]:
        if name in out:
            r = out[name]
            print(f"{name:8s} {r['mse']:8.4f} {r['cos']:7.4f}+-{r['cos_se']:.4f} {r['margin_ok']:9.3f} n={acc[name]['n']}")


if __name__ == "__main__":
    main()
