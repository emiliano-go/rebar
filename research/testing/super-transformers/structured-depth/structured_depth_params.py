#!/usr/bin/env python3
"""Candidate 13 StructuredDepth: exact parameter/compute accounting.

For each Monarch-style FFN design (block size, stages) on the shipped Rebar
arm, count:
  - FFN parameters and per-token MACs (against the dense 512-wide SwiGLU),
  - the parameters freed across the 8 blocks,
  - how many extra blocks that buys at equal total parameters (each extra
    block = its attention + structured FFN + one MoE router),
  - the full-arm parameters and per-token MACs of the resulting arm,
  - the dense FFN width that would absorb the same freed parameters at 8
    layers (the candidate's "structured with wider d" arm, width variant).

CPU-only, no model server, no training. Run from the worktree root:

    TMPDIR=/data/agent-work/tmp .venv/bin/python \
        research/testing/super-transformers/structured-depth/structured_depth_params.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/agent-work/wt-test-supertrans-structured"
sys.path.insert(0, os.path.join(ROOT, "research", "prototypes", "super-transformers"))

from monarch_ffn import DenseSwiGLU, StructuredSwiGLU  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
D, FFN, LAYERS = 128, 512, 8

DESIGNS = [("dense", None, None)] + [
    ("monarch", b, s) for b, s in [
        (2, 2), (2, 3), (4, 2), (8, 2), (8, 3), (16, 2),
        (16, 3), (32, 2), (32, 3), (64, 2), (64, 3), (128, 2),
    ]
]


def arm_accounting():
    """Per-block non-FFN parameters, pool parameters, and the rest of the arm,
    straight from the checkpoint's state dict (no model build needed)."""
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    sd = ck["model"]
    ffn_keys = ("mlp.w1.weight", "mlp.w3.weight", "mlp.w2.weight")
    per_block, ffn = {}, 0
    for k, v in sd.items():
        if k.endswith("rope.inv"):
            continue                      # buffer, not a parameter
        if not k.startswith("blocks."):
            continue
        li = int(k.split(".")[1])
        if k.endswith(ffn_keys):
            ffn += v.numel()
        else:
            per_block[li] = per_block.get(li, 0) + v.numel()
    pool = sum(v.numel() for k, v in sd.items() if k.startswith("pool."))
    routers = sum(v.numel() for k, v in sd.items()
                  if k.startswith("pool.routers."))
    other = sum(v.numel() for k, v in sd.items()
                if not k.startswith("blocks.") and not k.startswith("pool."))
    total = sum(v.numel() for k, v in sd.items() if not k.endswith("rope.inv"))
    return {
        "per_block_non_ffn": per_block,          # includes exact-block extras
        "per_block_ffn": ffn // LAYERS,
        "pool_total": pool,
        "pool_router_per_layer": routers // LAYERS,
        "pool_shared": pool - routers,
        "other": other,
        "total": total,
    }


def pool_macs(sd):
    """Per-token MACs of the shared MoE pool (top-2 of 4 experts), from shapes."""
    w1 = sd["pool.w1"].shape      # (experts, d, hidden)
    w2 = sd["pool.w2"].shape      # (experts, hidden, d)
    top = 2
    return top * (w1[1] * w1[2] + w2[1] * w2[2])


def main():
    acc = arm_accounting()
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    sd = ck["model"]
    pool_mac = pool_macs(sd)

    # attention MACs per token at the trained window: qkv + out + scores + AV
    heads, hd, window, sinks = 4, 32, 128, 4
    keys = sinks + window
    attn_mac = D * 3 * D + D * D + 2 * heads * keys * hd
    # slow path / head / pool are per-layer or shared; the pool is recomputed
    # every layer, so it enters the per-layer cost.
    per_layer_mac = attn_mac + pool_mac
    base_block_mac = attn_mac + pool_mac + DenseSwiGLU(D, FFN).macs

    rows = []
    for name, b, s in DESIGNS:
        if name == "dense":
            ffn = DenseSwiGLU(D, FFN)
            label = "dense 512"
        else:
            ffn = StructuredSwiGLU(D, FFN, block=b, stages=s)
            label = "b=%d s=%d" % (b, s)
        p_ffn, m_ffn = ffn.n_params, ffn.macs
        freed = LAYERS * (acc["per_block_ffn"] - p_ffn)
        per_extra = acc["per_block_non_ffn"][0] + p_ffn + acc["pool_router_per_layer"]
        extra = max(0, freed // per_extra) if freed > 0 else 0
        arm_params = (acc["total"] - LAYERS * (acc["per_block_ffn"] - p_ffn)
                      + extra * per_extra)
        arm_layers = LAYERS + extra
        arm_mac = (arm_layers * (per_layer_mac + m_ffn)
                   + acc["pool_shared"] * 0  # pool weights shared, MACs counted
                   + acc["other"] * 0)
        # dense-width arm that absorbs the same freed parameters at 8 layers
        d_h = round(freed / (LAYERS * 3 * D) / 16) * 16 if freed > 0 else 0
        rows.append({
            "design": label, "block": b, "stages": s,
            "ffn_params": p_ffn, "ffn_params_vs_dense": round(p_ffn / acc["per_block_ffn"], 4),
            "ffn_macs": m_ffn, "ffn_macs_vs_dense": round(m_ffn / DenseSwiGLU(D, FFN).macs, 4),
            "freed_params": freed,
            "per_extra_block": per_extra,
            "extra_blocks": extra,
            "arm_layers": arm_layers,
            "arm_params": arm_params,
            "arm_params_vs_base": round(arm_params / acc["total"], 4),
            "arm_macs_per_token": arm_mac,
            "arm_macs_vs_base": round(arm_mac / (LAYERS * base_block_mac), 4),
            "equal_param_dense_width_delta": d_h,
        })

    out = {"checkpoint": CKPT, "accounting": acc,
           "attn_macs_per_token": attn_mac,
           "pool_macs_per_token": pool_mac,
           "dense_ffn_macs_per_token": DenseSwiGLU(D, FFN).macs,
           "rows": rows}
    path = os.path.join(HERE, "params.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("%-10s %9s %7s %9s %6s %6s %10s %9s %9s"
          % ("design", "ffn_par", "par%", "ffn_mac", "free_M", "extra", "layers",
             "arm_par", "arm_mac"))
    for r in rows:
        print("%-10s %9d %7.3f %9d %6.3f %6d %10d %9d %9.3f"
              % (r["design"], r["ffn_params"], r["ffn_params_vs_dense"],
                 r["ffn_macs"], r["freed_params"] / 1e6, r["extra_blocks"],
                 r["arm_layers"], r["arm_params"], r["arm_macs_vs_base"]))
    print("wrote", path)


if __name__ == "__main__":
    main()
