"""Half-precision behaviour of the Ark branch math.

Whole-model f16 overflows the naive linear branch (the feature dot products are
exponentiated).  This compares:

  fp32                     the reference
  fp16                     everything half
  bf16                     everything bfloat16
  fp16 + linear state fp32 the recurrent branch (scores, denominator, merge)
                           computed in fp32 and cast back

The last row is the mitigation an adoption would use (the paper stores the
recurrent state in fp32 by default).

Usage: python f16_check.py
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ark_proto import ArkLM, Cfg  # noqa: E402


def compare(model: ArkLM, ids: torch.Tensor, ref: torch.Tensor, dtype, state_fp32: bool):
    cfg = model.cfg
    old = getattr(cfg, "linear_state_fp32", False)
    cfg.linear_state_fp32 = state_fp32
    model.to(dtype)
    with torch.no_grad():
        out = model(ids).float()
    model.float()
    cfg.linear_state_fp32 = old
    diff = (ref - out).abs()
    return {"max_abs_diff": float(diff.nan_to_num(nan=float("inf")).max()),
            "nan_frac": float(torch.isnan(out).float().mean()),
            "top1_agree": float((ref.argmax(-1) == out.argmax(-1)).float().mean()),
            "mean_abs_logit": float(ref.abs().mean())}


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Cfg(vocab=256, d=128, layers=8, heads=4, kv_heads=2, head_dim=32,
              mlp_hidden=256, seq=128, mode="ark", target_linear=0.9,
              alignment_weight=0.01, num_aux_queries=1, lora_rank=4)
    model = ArkLM(cfg).to(dev).eval()
    ids = torch.randint(0, 256, (16, 128), device=dev)
    with torch.no_grad():
        ref = model(ids).float()
    rows = {"fp32": {"max_abs_diff": 0.0, "nan_frac": 0.0, "top1_agree": 1.0,
                     "mean_abs_logit": float(ref.abs().mean())}}
    if dev == "cuda":
        rows["fp16"] = compare(model, ids, ref, torch.float16, False)
        rows["bf16"] = compare(model, ids, ref, torch.bfloat16, False)
        rows["fp16_state_fp32"] = compare(model, ids, ref, torch.float16, True)
    print(json.dumps(rows, indent=1))
    with open(os.path.join(HERE, "f16_check.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
