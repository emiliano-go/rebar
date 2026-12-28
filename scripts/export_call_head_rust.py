#!/usr/bin/env python3
"""The call head (training/understand/train_call.py) in the folder layout the Rust encoder reads.

    python3 scripts/export_call_head_rust.py WEIGHTS.pt OUT_DIR
"""
import shutil
import sys
from pathlib import Path

import torch
from safetensors.numpy import save_file

source, out = Path(sys.argv[1]), Path(sys.argv[2])
like = Path(__file__).resolve().parents[1] / "models" / "rust" / "embedder"   # same base encoder
out.mkdir(parents=True, exist_ok=True)
encoder, head = {}, {}
for key, value in torch.load(source, map_location="cpu", weights_only=True).items():
    value = value.contiguous().numpy()
    if key.startswith("encoder."):
        encoder[key.removeprefix("encoder.")] = value
    elif key.startswith(("match.", "span.")):
        head[key] = value
    else:   # gate, step and the per-pass adapters
        encoder["loop." + key] = value
save_file(encoder, str(out / "model.safetensors"))
save_file(head, str(out / "head.safetensors"))
for name in ("config.json", "tokenizer.json"):
    shutil.copyfile(like / name, out / name)
print("call head ->", out)
