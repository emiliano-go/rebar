"""What every encoder trainer shares: starting weights, tokens, the Rust trainer, saving.

The trainers in this folder make batches; `train-rs` does the gradients; nothing here imports
torch. A batch is a list of parts (see train-rs/src/input.rs); a row is one tokenized text.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer

from model import rust_encoder
from scripts.onnx_weights import patch
from training import guard

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "train-rs" / "target" / "release" / "rebar-train"
ENCODER = "intfloat/e5-small-v2"
LOOP = ("gate.weight", "gate.bias", "step", "down", "up")


def base_weights(repo: str = ENCODER) -> dict:
    """The released encoder's weights, under `encoder.` names."""
    state = load_file(hf_hub_download(repo, "model.safetensors"))
    return {"encoder." + k.removeprefix("bert."): v for k, v in state.items() if v.dtype == np.float32}


def new_head(name: str, inputs: int, outputs: int, rng: np.random.Generator) -> dict:
    """A fresh linear layer, initialised the way torch.nn.Linear does."""
    bound = 1.0 / np.sqrt(inputs)
    return {name + ".weight": rng.uniform(-bound, bound, (outputs, inputs)).astype(np.float32),
            name + ".bias": rng.uniform(-bound, bound, (outputs,)).astype(np.float32)}


class Tokens:
    def __init__(self, max_length: int, repo: str = ENCODER, truncation: str = "longest_first"):
        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length, strategy=truncation)

    def row(self, text: str, pair: str | None = None) -> dict:
        enc = self.tokenizer.encode(text) if pair is None else self.tokenizer.encode(text, pair)
        return {"i": enc.ids, "t": enc.type_ids}

    def offsets(self, text: str) -> list:
        return self.tokenizer.encode(text).offsets


def _run(*args) -> None:
    subprocess.run([str(BINARY), *map(str, args)], check=True)


def fit(state: dict, batches, *, encoder_lr: float, head_lr: float, steps: int,
        warm: float = 0.1, clip: float = 0.0, divide: float = 1.0, weights: tuple = (1.0,)) -> dict:
    """Train `state` for `steps` batches (an iterable of lists of parts) with one-cycle AdamW.

    With REBAR_TRAIN_KEEP=DIR the run lives in DIR: started again after being cut off, it goes on
    from its last save, on the same batches. Without it nothing outlives the process."""
    guard.need()
    keep = os.environ.get("REBAR_TRAIN_KEEP")
    if keep:
        folder, plan = Path(keep), {"weights": list(weights), "divide": divide, "clip": clip, "encoder_lr": encoder_lr,
                                    "head_lr": head_lr, "steps": steps, "warm": warm}
        if not (folder / "ready").exists():
            folder.mkdir(parents=True, exist_ok=True)
            save_file(state, folder / "in.safetensors")
            (folder / "plan.json").write_text(json.dumps(plan))
            with open(folder / "batches.jsonl", "w") as handle:
                for parts in batches:
                    handle.write(json.dumps(parts) + "\n")
            (folder / "ready").touch()
        elif json.loads((folder / "plan.json").read_text()) != plan:
            raise RuntimeError("%s holds a run with another plan" % folder)
        if not (folder / "out.safetensors").exists():
            _run("input-train", folder / "in.safetensors", folder / "plan.json", folder / "batches.jsonl", folder / "out.safetensors")
        return load_file(folder / "out.safetensors")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        save_file(state, tmp / "in.safetensors")
        (tmp / "plan.json").write_text(json.dumps({
            "weights": list(weights), "divide": divide, "clip": clip, "encoder_lr": encoder_lr,
            "head_lr": head_lr, "steps": steps, "warm": warm}))
        with open(tmp / "batches.jsonl", "w") as handle:
            for parts in batches:
                handle.write(json.dumps(parts) + "\n")
        _run("input-train", tmp / "in.safetensors", tmp / "plan.json", tmp / "batches.jsonl",
             tmp / "out.safetensors")
        return load_file(tmp / "out.safetensors")


def net(tensors: dict, *, lr: float, batch: int, decay: float = 0.0) -> dict:
    """A small net over feature vectors, trained by train-rs; see train-rs/src/nets.rs."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, tmp / "data.safetensors")
        _run("net-train", tmp / "data.safetensors", tmp / "out.safetensors", lr, batch, decay)
        return load_file(tmp / "out.safetensors")


def predict(state: dict, rows: list, head: str, *, first: bool = False, tokens: bool = False) -> np.ndarray:
    """Logits of linear layer `head`: (rows, outputs), or (rows, length, outputs) per token."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        save_file(state, tmp / "in.safetensors")
        (tmp / "ask.json").write_text(json.dumps({"rows": rows, "head": head, "first": first, "tokens": tokens}))
        _run("predict", tmp / "in.safetensors", tmp / "ask.json", tmp / "out.safetensors")
        return load_file(tmp / "out.safetensors")["logits"]


def from_serving(folder: Path) -> dict:
    """The weights of a saved model folder, as `fit` takes them."""
    encoder = load_file(folder / "model.safetensors")
    return {**{k.removeprefix("loop.") if k.startswith("loop.") else "encoder." + k: v
               for k, v in encoder.items() if v.dtype == np.float32},
            **load_file(folder / "head.safetensors")}


def save_serving(state: dict, folder: Path, onnx: Path | None = None, head_names: dict | None = None,
                 like: Path | None = None) -> None:
    """Write `state` as a model folder the Rust encoder reads, and into its ONNX export.

    `head_names` maps a trained head's name to the name serving reads it under. `like` is where
    config.json and tokenizer.json come from when `folder` is new.
    """
    folder.mkdir(parents=True, exist_ok=True)
    encoder = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    head = {}
    for key, value in state.items():
        if key in LOOP:  # the looped passes run inside the encoder graph
            encoder["loop." + key] = value
        elif not key.startswith("encoder."):
            name, _, part = key.rpartition(".")
            head[(head_names or {}).get(name, name) + "." + part] = value
    if onnx is not None:
        old = folder / "model.safetensors"
        patch(load_file(old) if old.exists() else {
            k.removeprefix("encoder."): v for k, v in base_weights().items()}, encoder, onnx)
    save_file(encoder, folder / "model.safetensors")
    save_file(head, folder / "head.safetensors")
    for name in ("config.json", "tokenizer.json"):
        if like is not None and not (folder / name).exists():
            shutil.copyfile(like / name, folder / name)


def publish(state: dict, served: Path, scratch: Path | None = None, head_names: dict | None = None) -> Path:
    """Put trained weights where serving reads them: the served folder and its export, or copies
    of both under `scratch`, which this process then loads instead. Returns the model folder."""
    folder, export = served, rust_encoder.ONNX_ROOT / served.name
    if scratch is not None:
        folder, export = scratch / "models" / served.name, scratch / "onnx" / served.name
        shutil.copytree(served, folder, dirs_exist_ok=True)
        shutil.copytree(rust_encoder.ONNX_ROOT / served.name, export, dirs_exist_ok=True)
        rust_encoder.ONNX_ROOT = export.parent
    save_serving(state, folder, onnx=export, head_names=head_names)
    return folder
