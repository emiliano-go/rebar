"""What the input-head trainers share: tokens, starting weights, and the run of train-rs."""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer

from organ.graph.understand import ENCODER, MAX_LEN

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "train-rs/target/release/rebar-train"


@lru_cache(maxsize=1)
def snapshot() -> Path:
    return Path(hf_hub_download(ENCODER, "model.safetensors", local_files_only=True)).parent


@lru_cache(maxsize=1)
def tokenizer() -> Tokenizer:
    tok = Tokenizer.from_file(str(snapshot() / "tokenizer.json"))
    tok.enable_truncation(MAX_LEN)
    tok.no_padding()
    return tok


def pairs(first: list[str], second: list[str]):
    return tokenizer().encode_batch(list(zip(first, second)))


def rows(first: list[str], second: list[str]) -> list[dict]:
    return [{"i": e.ids, "t": e.type_ids} for e in pairs(first, second)]


def token_span(offsets, sides, start: int, end: int) -> tuple[int, int]:
    if start < 0:
        return 0, 0
    inside = [i for i, s in enumerate(sides) if s == 1
              and offsets[i][0] < end and offsets[i][1] > start]
    return (inside[0], inside[-1]) if inside else (0, 0)


def classes(head: str, texts: list[str], gold: list[int]) -> dict:
    """Rows for a specialist head: one class per text."""
    return {"kind": "class", "head": head, "gold": gold,
            "rows": [{"i": e.ids, "t": e.type_ids} for e in tokenizer().encode_batch(texts)]}


def spans(batch: list[tuple]) -> dict:
    """(question, request, start, end) rows; a value cut off by truncation is left out."""
    out, gold = [], []
    for (_, _, start, end), e in zip(batch, pairs([b[0] for b in batch], [b[1] for b in batch])):
        at = token_span(e.offsets, e.sequence_ids, start, end)
        if start >= 0 and at == (0, 0):
            continue
        out.append({"i": e.ids, "t": e.type_ids, "s": [int(s == 1) for s in e.sequence_ids]})
        gold.append(at)
    return {"kind": "spans", "rows": out, "gold": gold}


def start_weights(path: Path, loops: int, rank: int, seed: int, heads: dict | None = None) -> None:
    """The pretrained encoder with fresh heads, named as the served model expects them."""
    rng = np.random.default_rng(seed)
    state = {"encoder." + k.removeprefix("bert."): v.astype(np.float32)
             for k, v in load_file(snapshot() / "model.safetensors").items()
             if v.dtype.kind == "f"}
    width = state["encoder.embeddings.word_embeddings.weight"].shape[1]

    def linear(name: str, out: int) -> None:
        bound = width ** -0.5
        state[name + ".weight"] = rng.uniform(-bound, bound, (out, width)).astype(np.float32)
        state[name + ".bias"] = rng.uniform(-bound, bound, out).astype(np.float32)

    linear("match", 1)
    linear("span", 2)
    for name, classes in (heads or {}).items():  # specialists over the pooled text
        linear(name, classes)
    if loops > 1:
        linear("gate", width)
        state["step"] = np.full((loops - 1, width), 0.5 if rank else 0.0, np.float32)
        if rank:
            state["down"] = (rng.standard_normal((loops - 1, width, rank)) / width ** 0.5).astype(np.float32)
            state["up"] = np.zeros((loops - 1, rank, width), np.float32)
    save_file(state, path)


def train(out: Path, steps, plan: dict, loops: int, rank: int, seed: int, heads: dict | None = None) -> None:
    """Write the start weights, the plan and one line of parts per step; then run train-rs."""
    work = out.with_suffix(".run")
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "ready").exists():       # cut off earlier: the same batches, from the last save
        start_weights(work / "start.safetensors", loops, rank, seed, heads)
        (work / "plan.json").write_text(json.dumps(plan))
        with (work / "batches.jsonl").open("w") as fh:
            for parts in steps:
                fh.write(json.dumps(parts) + "\n")
        (work / "ready").touch()
    elif json.loads((work / "plan.json").read_text()) != plan:
        raise RuntimeError("%s holds a run with another plan" % work)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("REBAR_TRAIN_GPU", "0"))
    subprocess.run([str(BINARY), "input-train", str(work / "start.safetensors"), str(work / "plan.json"),
                    str(work / "batches.jsonl"), str(out)], check=True, env=env)
