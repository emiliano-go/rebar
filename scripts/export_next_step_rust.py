"""Write the next-step ranker (fine-tuned e5-small, three linear heads) for the Rust encoder.

  python -m scripts.export_next_step_rust [path/to/ranker.pt]   (needs torch once; serving does not)

Reads models/next_step/ranker.pt and writes models_rust_new/next_step/: model.safetensors (the
encoder, keys as in transformers' AutoModel), head.safetensors (keys tool.weight, tool.bias,
value.*, asks.*), config.json and tokenizer.json from the cached intfloat/e5-small-v2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "next_step" / "ranker.pt"
OUT = ROOT / "models_rust_new" / "next_step"
ENCODER = "intfloat/e5-small-v2"


def main() -> None:
    saved = torch.load(SOURCE, map_location="cpu", weights_only=True)
    encoder = {k.removeprefix("encoder."): v.detach().contiguous().float().numpy()
               for k, v in saved.items() if k.startswith("encoder.")}
    head = {k.removeprefix("heads."): v.detach().contiguous().float().numpy()
            for k, v in saved.items() if k.startswith("heads.")}
    assert sorted(head) == sorted(f"{h}.{p}" for h in ("tool", "value", "asks")
                                  for p in ("weight", "bias")), sorted(head)
    OUT.mkdir(parents=True, exist_ok=True)
    save_file(encoder, str(OUT / "model.safetensors"))
    save_file(head, str(OUT / "head.safetensors"))
    import shutil
    shutil.copyfile(hf_hub_download(ENCODER, "config.json", local_files_only=True),
                    OUT / "config.json")
    AutoTokenizer.from_pretrained(ENCODER, local_files_only=True).backend_tokenizer.save(
        str(OUT / "tokenizer.json"))
    print("next step ->", OUT, len(encoder), "encoder tensors")


if __name__ == "__main__":
    main()
