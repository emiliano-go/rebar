#!/usr/bin/env python3
"""Structure of the shipped arm's attention operators.

For every layer/head, over real text, measure:
  - row entropy / normalised entropy
  - mass on sinks, carried bank, local window
  - self / previous-token / band mass
  - effective rank (participation ratio) and top singular share of A
  - doubly-stochastic defect  mean_j |sum_i A_ij - 1|
  - symmetry defect of the pre-RoPE bilinear form M_h = Wq_h^T Wk_h
Writes results/attention_structure.json and prints a compact table.
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402
from arms import SHIPPED_INTENT_CKPT  # noqa: E402

RESULTS = os.path.join(HERE, "results")
TEXTS = [
    "add milk to my shopping list and remind me to call the dentist on friday at 3pm",
    "list the files in the current directory and show their sizes in human readable form",
    "def parse(x):\n    return [int(v) for v in x.split(',') if v.strip()]\n",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly behind the hill",
    "please translate this sentence into spanish and send it to maria before noon",
    "aaabbbaaabbbaaabbbaaabbb aaabbbaaabbb aaabbb aaabbb",
    "0101010101010101010101010101010101010101010101010101",
]
RECORD = []


def sdpa_probe(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, enable_gqa=False):
    s = q @ k.transpose(-2, -1)
    s = s * (scale if scale is not None else 1.0 / math.sqrt(q.size(-1)))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            s = s.masked_fill(~attn_mask, float("-inf"))
        else:
            s = s + attn_mask
    a = torch.softmax(s, dim=-1)
    a = torch.nan_to_num(a, nan=0.0)
    RECORD.append(a.detach())
    return a @ v


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, ck = load_arm("/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt")
    model.eval()
    torch.nn.functional.scaled_dot_product_attention = sdpa_probe
    cfg = {"d": 128, "heads": 4, "hd": 32, "layers": 8, "window": 128, "sinks": 4}
    acc = {}
    ntext = 0
    for text in TEXTS:
        ids = torch.tensor([[b for b in text.encode()]])
        RECORD.clear()
        with torch.no_grad():
            model(ids)
        ntext += 1
        for li, a in enumerate(RECORD):
            # a: (1, H, Tq, K)
            H = a.shape[1]
            T = a.shape[2]
            K = a.shape[3]
            S = cfg["sinks"]
            carried = K - T - S
            idx = torch.arange(T)
            j = torch.arange(K)
            qpos = j[None, :] - carried            # carried keys are at -carried..-1
            for h in range(H):
                ah = a[0, h]                       # (T, K)
                ent = -(ah.clamp_min(1e-12).log() * ah).sum(-1)
                norm_ent = ent / math.log(K)
                rowsum = ah.sum(-1)
                colsum = ah.sum(0)
                ds_def = float((colsum - 1.0).abs().mean())
                # singular spectrum
                sv = torch.linalg.svdvals(ah)
                pr = float(sv.sum() ** 2 / (sv ** 2).sum())
                top = float(sv[0] / sv.sum())
                sinks = float(ah[:, :S].sum(-1).mean())
                if carried > 0:
                    carry = float(ah[:, S:S + carried].sum(-1).mean())
                else:
                    carry = 0.0
                win = 1.0 - sinks - carry
                band = float(((qpos[None, :] <= idx[:, None])
                              & (qpos[None, :] >= idx[:, None] - 63)).float().mul(ah).sum(-1).mean())
                prev = float(ah.gather(1, (qpos == idx[:, None] - 1).float().argmax(-1, keepdim=True)).mean()) if carried + T > 1 else 0.0
                key = f"L{li}.h{h}"
                rec = acc.setdefault(key, {})
                for name, val in [("norm_ent", norm_ent.mean()), ("ds_def", ds_def),
                                  ("pr", pr), ("top", top), ("sinks", sinks),
                                  ("carry", carry), ("win", win), ("band64", band),
                                  ("prev", prev)]:
                    rec[name] = rec.get(name, 0.0) + float(val)
    # average over texts
    for key in acc:
        for name in acc[key]:
            acc[key][name] /= ntext
    # static bilinear-form symmetry per head
    Wq, Wk = model.blocks[0].qkv.weight.chunk(3, 0)[:2] if hasattr(model, "blocks") else (None, None)
    static = {}
    if Wq is not None:
        h, hd = cfg["heads"], cfg["hd"]
        for h in range(h):
            M = Wq[h * hd:(h + 1) * hd].T @ Wk[h * hd:(h + 1) * hd]
            M = M / M.norm()
            static[h] = {"sym_def": float((M - M.T).norm()),
                         "rank_pr": float(torch.linalg.matrix_rank(M).item()),
                         "skew_frac": float((M - M.T).norm() / (2 * M.norm()))}
    out = {"per_head": acc, "static_L0": static, "config": cfg, "texts": ntext}
    with open(os.path.join(RESULTS, "attention_structure.json"), "w") as f:
        json.dump(out, f, indent=1)
    # compact table: per layer averaged over heads
    print("layer  ent   dsdef  pr    top   sink  carry band64 prev")
    for li in range(cfg["layers"]):
        keys = [f"L{li}.h{h}" for h in range(cfg["heads"])]
        m = {n: sum(acc[k][n] for k in keys) / len(keys)
             for n in ["norm_ent", "ds_def", "pr", "top", "sinks", "carry", "band64", "prev"]}
        print(f"{li:5d} {m['norm_ent']:.3f} {m['ds_def']:.3f} {m['pr']:5.2f} {m['top']:.3f} "
              f"{m['sinks']:.3f} {m['carry']:.3f} {m['band64']:.3f} {m['prev']:.3f}")
    if static:
        print("static L0 head bilinear forms:", {h: {k: round(v, 3) for k, v in s.items()} for h, s in static.items()})


if __name__ == "__main__":
    main()
