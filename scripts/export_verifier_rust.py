#!/usr/bin/env python3
"""Put cross-encoder/qnli-distilroberta-base (Apache-2.0, QNLI: "does this sentence answer this
question?") in the folder layout the Rust encoder reads.

    python3 scripts/export_verifier_rust.py SOURCE_DIR OUT_DIR
"""
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.numpy import save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ("model.safetensors", "config.json", "tokenizer.json"):
    shutil.copyfile(src / name, out / name)
with safe_open(src / "model.safetensors", framework="np") as f:
    # RoBERTa's classification head is dense, tanh, out_proj: the ranker's pooler and classifier
    head = {k.replace("classifier.dense", "pooler").replace("classifier.out_proj", "classifier"): f.get_tensor(k)
            for k in f.keys() if k.startswith("classifier.")}
save_file(head, str(out / "head.safetensors"))
print("verifier ->", out, sorted(head))
