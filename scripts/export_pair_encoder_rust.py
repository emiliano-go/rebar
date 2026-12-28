"""Write the MiniLM pair encoder (a one-output BERT cross-encoder) for the Rust encoder.

  python -m scripts.export_pair_encoder_rust [path/to/pair_encoder]   (no torch needed)

Reads a Hugging Face folder (model.safetensors, config.json, tokenizer.json) and writes
models_rust_new/pair_encoder/: model.safetensors (copied), head.safetensors (pooler.* and
classifier.* taken from bert.pooler.dense and classifier), config.json and tokenizer.json.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (Path(sys.argv[1]) if len(sys.argv) > 1 else
          ROOT / "models" / "actionability_head" / "pair_encoder")
OUT = ROOT / "models_rust_new" / "pair_encoder"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE / "model.safetensors", OUT / "model.safetensors")
    shutil.copyfile(SOURCE / "config.json", OUT / "config.json")
    shutil.copyfile(SOURCE / "tokenizer.json", OUT / "tokenizer.json")
    with safe_open(str(SOURCE / "model.safetensors"), framework="np") as f:
        head = {k.replace("bert.pooler.dense", "pooler"): f.get_tensor(k) for k in f.keys()
                if k.startswith(("bert.pooler.dense.", "classifier."))}
    assert sorted(head) == ["classifier.bias", "classifier.weight", "pooler.bias",
                            "pooler.weight"], sorted(head)
    save_file(head, str(OUT / "head.safetensors"))
    print("pair encoder ->", OUT)


if __name__ == "__main__":
    main()
