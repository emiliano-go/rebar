#!/usr/bin/env python3
"""Export a LoopedT5Composer checkpoint to candle/rust T5 safetensors + loop.json."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from training.looped_composer import load_looped  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--default-loops", type=int, default=2)
    args = ap.parse_args()
    model, _ = load_looped(args.ckpt, device="cpu")
    cfg = model.cfg
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for k, v in model.state_dict().items():
        if k.startswith(("input_blocks.", "recurrent_blocks.", "output_blocks.")):
            continue  # aliases of base.decoder.block.*
        if k.startswith("base."):
            name = k[5:]
            if name.startswith(("lm_head.", "encoder.embed_tokens.", "decoder.embed_tokens.")):
                continue  # tied to shared.weight; rust uses shared for embed/lm_head
        else:
            if not k.startswith(("cond_mlp.", "r_scale.", "r_shift.", "o_scale.",
                                 "o_shift.", "r_gate.")):
                continue  # aliases of base.* modules; rust loads base names
            name = "looped." + k
        tensors[name] = v.detach().to(torch.float16).contiguous()
    save_file(tensors, str(out / "model.safetensors"))
    loop_json = {
        "input_layers": cfg.input_layers,
        "recurrent_layers": cfg.recurrent_layers,
        "output_layers": cfg.output_layers,
        "max_loops": cfg.max_loops,
        "default_loops": args.default_loops,
        "conditioning": bool(cfg.use_conditioning),
    }
    (out / "loop.json").write_text(json.dumps(loop_json, indent=2))
    print("exported", len(tensors), "tensors ->", out, loop_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
