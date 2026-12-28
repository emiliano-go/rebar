"""Write model directories for the Rust encoder from the local Hugging Face cache.

  python -m scripts.export_rust_models   (needs torch and transformers, once)
"""
from __future__ import annotations

import json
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


def reasoner() -> None:
    """The reasoner's joint encoder and its two heads, if they have been trained."""
    import torch

    source = MODELS.parent / "reasoner_heads" / "joint"
    out = MODELS / "reasoner"
    out.mkdir(parents=True, exist_ok=True)

    def read(name):
        return torch.load(source / name, map_location="cpu", weights_only=False)

    save_file({k: v.contiguous().numpy() for k, v in read("encoder.pt")["state_dict"].items()},
              str(out / "model.safetensors"))
    shutil.copyfile(MODELS / "embedder" / "config.json", out / "config.json")
    shutil.copyfile(MODELS / "embedder" / "tokenizer.json", out / "tokenizer.json")
    weights, meta = {}, {}
    for name, key in (("extractor", "extract"), ("planner", "plan")):
        head = read(f"{name}_head.pt")
        weights.update({f"{name}.{k}": v.numpy() for k, v in head["state_dict"].items()})
        layers = json.loads((out / "config.json").read_text())["num_hidden_layers"]
        meta["layers"] = [layers + 1 + at for at in head["layers"]]
        meta[f"{key}_threshold"] = json.loads(
            (source / f"{name}_calibration.json").read_text())["threshold"]
    save_file(weights, str(out / "head.safetensors"))
    (out / "reasoner.json").write_text(json.dumps(meta))
    print("reasoner ->", out, meta)


def input_head(source: Path, name: str) -> None:
    """The input head: the encoder, the loop if it has one, and the two output layers."""
    import torch

    out = MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(source, map_location="cpu", weights_only=True)
    encoder, head = {}, {}
    for key, value in state.items():
        value = value.contiguous().numpy()
        if key.startswith("encoder."):
            encoder[key.removeprefix("encoder.")] = value
        elif key.startswith(("match.", "span.")):
            head[key] = value
        else:  # gate, step and the per-pass adapters
            encoder["loop." + key] = value
    save_file(encoder, str(out / "model.safetensors"))
    save_file(head, str(out / "head.safetensors"))
    shutil.copyfile(MODELS / "embedder" / "config.json", out / "config.json")
    shutil.copyfile(MODELS / "embedder" / "tokenizer.json", out / "tokenizer.json")
    print("input head ->", out, "from", source.name)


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
    reasoner()
    # two heads: one trained for records alone, one for operations (joint training cost the
    # first eleven points on unseen tools)
    input_head(MODELS.parent / "understand" / "input_loop3.pt", "input")
    input_head(MODELS.parent / "understand" / "ops_loop3.pt", "operations")


if __name__ == "__main__":
    main()
