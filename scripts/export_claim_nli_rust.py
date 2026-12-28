"""Write the claim NLI judge (DeBERTa-v2, fp16 on the Hub) for the Rust encoder, in f32.

  python -m scripts.export_claim_nli_rust [owner/name]   (reads the local Hugging Face cache)

Writes models_rust_new/claim_nli/: model.safetensors (every tensor upcast to float32, names as
in the checkpoint), config.json and tokenizer.json. No torch or transformers is needed.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
REPO = sys.argv[1] if len(sys.argv) > 1 else "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
OUT = ROOT / "models_rust_new" / "claim_nli"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source = hf_hub_download(REPO, "model.safetensors", local_files_only=True)
    with safe_open(source, framework="np") as f:
        tensors = {k: f.get_tensor(k).astype("float32") for k in f.keys()}
    save_file(tensors, str(OUT / "model.safetensors"))
    shutil.copyfile(hf_hub_download(REPO, "config.json", local_files_only=True), OUT / "config.json")
    shutil.copyfile(hf_hub_download(REPO, "tokenizer.json", local_files_only=True),
                    OUT / "tokenizer.json")
    print("claim nli ->", OUT, len(tensors), "tensors from", REPO)


if __name__ == "__main__":
    main()
