"""Write the assistant intent model (fine-tuned e5-small + linear head) for the Rust encoder.

  python -m scripts.export_assistant_intent_rust [path/to/intent.pt]   (needs torch once)

Reads models/assistant_intent/intent.pt and writes models_rust_new/assistant_intent/:
model.safetensors (the fine-tuned encoder), head.safetensors (keys intent.weight and
intent.bias), config.json and tokenizer.json. The config and tokenizer are the e5-small-v2
ones already exported for the embedder.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch
from safetensors.numpy import save_file

from model.rust_encoder import MODELS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "assistant_intent" / "intent.pt"
OUT = ROOT / "models_rust_new" / "assistant_intent"


def main() -> None:
    saved = torch.load(SOURCE, map_location="cpu", weights_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    encoder = {k: v.detach().contiguous().float().numpy() for k, v in saved["encoder"].items()}
    head = {f"intent.{k}": v.detach().contiguous().float().numpy() for k, v in saved["head"].items()}
    save_file(encoder, str(OUT / "model.safetensors"))
    save_file(head, str(OUT / "head.safetensors"))
    shutil.copyfile(MODELS / "embedder" / "config.json", OUT / "config.json")
    shutil.copyfile(MODELS / "embedder" / "tokenizer.json", OUT / "tokenizer.json")
    print("assistant intent ->", OUT, sorted(head))


if __name__ == "__main__":
    main()
