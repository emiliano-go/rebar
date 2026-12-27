"""Write model directories for the Rust encoder from the local Hugging Face cache.

  python -m scripts.export_rust_models   (needs torch and transformers, once)
"""
from __future__ import annotations

import shutil

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoTokenizer

from model.rust_encoder import MODELS

SOURCES = {
    "reader": ("deepset/roberta-base-squad2", ("qa_outputs.",)),
    "reader-small": ("deepset/minilm-uncased-squad2", ("qa_outputs.",)),
    "ranker": ("cross-encoder/ms-marco-MiniLM-L-6-v2", ("classifier.", "bert.pooler.dense.")),
    "embedder": ("intfloat/e5-small-v2", ()),
}


def main() -> None:
    for name, (repo, heads) in SOURCES.items():
        def cached(file):
            return hf_hub_download(repo, file, local_files_only=True)
        out = MODELS / name
        out.mkdir(parents=True, exist_ok=True)
        for file in ("model.safetensors", "config.json"):
            shutil.copyfile(cached(file), out / file)
        AutoTokenizer.from_pretrained(repo, local_files_only=True).backend_tokenizer.save(str(out / "tokenizer.json"))
        if heads:
            with safe_open(cached("model.safetensors"), framework="np") as f:
                save_file({k.replace("bert.pooler.dense", "pooler"): f.get_tensor(k)
                           for k in f.keys() if k.startswith(heads)},
                          str(out / "head.safetensors"))
        print(name, "->", out)


if __name__ == "__main__":
    main()
