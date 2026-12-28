"""Train the looped planner trunk on synthetic traces (T0 harness).

Loss is next-byte cross-entropy on the planner target (plus EOS). The action and depth
heads are not trained here; they belong to T4. Each batch draws one loop depth: a share
`one_loop_share` of batches run one loop, the rest draw uniformly from 1..max_loops, so
the shared core sees every depth.

Usage:
  python -m training.graph.train --config cfg.json [--device cpu|cuda] [--smoke] [--resume]

A config file is JSON. Keys not in DEFAULT_CONFIG are refused. The resolved config,
manifest digest and seeds are written next to the checkpoints. Checkpoints hold model,
optimizer, step, python and torch RNG state, so a resumed run continues the same sequence.
--smoke runs on CPU with the `smoke` section of the config (a few steps, a few traces).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import resource
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from model.looped.grammar import PAD, VOCAB
from model.looped.trunk import LoopedTrunk, TrunkConfig, parameter_count
from organ.graph.errors import GraphError
from training.graph import synth
from training.graph.data_format import Example, token_ids
from training.graph.manifest import default_manifest

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 0,
    "threads": 4,
    "model": {"dim": 64, "heads": 4, "prelude": 1, "core": 2, "coda": 1,
              "max_positions": 2048, "logit_init": 10.0, "looped": True,
              "conditioned": True, "cond_dim": 256, "cond_embed": 16, "lowrank": 16},
    "train": {"steps": 1000, "batch": 8, "lr": 3e-3, "weight_decay": 0.0,
              "grad_clip": 1.0, "one_loop_share": 0.1, "mixed_after": 0.5, "grad_checkpoint": False, "max_seq": 2048,
              "log_every": 50, "checkpoint_every": 200, "amp": False},
    "data": {"split": "train", "traces": 200, "data_seed": 1, "dir": ""},
    "binding": "grammar",
    "name": "",
    "eval": {"loops": [1], "splits": ["heldout_schema", "heldout_family"]},
    "matrix": {"size": "", "arm": "", "looped_dim": 0, "control_dim": 0, "looped_params": 0,
               "control_params": 0, "config_hash": ""},
    "gate": {"metric": "call_set_exact", "split": "heldout_schema", "k": [1, 2, 3, 4],
             "margin": 0.05, "max_family_drop": 0.02, "seeds": 3},
    "out_dir": "checkpoints/graph",
    "smoke": {"steps": 20, "traces": 20, "batch": 4},
}


class ConfigError(GraphError):
    """A config file has unknown or badly typed keys."""


def _merge(base: dict[str, Any], over: dict[str, Any], path: str = "") -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        here = f"{path}{key}"
        if key not in base:
            raise ConfigError("unknown_key", f"config key {here!r} is not known")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ConfigError("bad_type", f"{here} must be an object")
            out[key] = _merge(base[key], value, here + ".")
        else:
            out[key] = value
    return out


def load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return copy.deepcopy(DEFAULT_CONFIG)
    with open(path, encoding="utf-8") as fh:
        return _merge(DEFAULT_CONFIG, json.load(fh))


def config_hash(cfg: dict[str, Any]) -> str:
    """Hash of everything that defines the model and data. The step target is excluded,
    so a resumed run may extend `train.steps`; the checkpoint hash must not refuse that."""
    keyed = copy.deepcopy(cfg)
    keyed.get("train", {}).pop("steps", None)
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise GraphError("no_cuda", "--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    raise GraphError("unknown_device", f"device must be cpu or cuda, not {name!r}")


def build_model(cfg: dict[str, Any]) -> LoopedTrunk:
    model = LoopedTrunk(TrunkConfig(vocab=VOCAB, dim=cfg["model"]["dim"],
                                   heads=cfg["model"]["heads"],
                                   prelude=cfg["model"]["prelude"],
                                   core=cfg["model"]["core"], coda=cfg["model"]["coda"],
                                   max_positions=cfg["model"]["max_positions"],
                                   logit_init=cfg["model"]["logit_init"],
                                   looped=cfg["model"]["looped"],
                                   conditioned=cfg["model"]["conditioned"],
                                   cond_dim=cfg["model"]["cond_dim"],
                                   cond_embed=cfg["model"]["cond_embed"],
                                   lowrank=cfg["model"]["lowrank"]))
    model.grad_ckpt = bool(cfg["train"]["grad_checkpoint"])
    return model


def sample_loops(rng: random.Random, one_loop_share: float, max_loops: int) -> int:
    if rng.random() < one_loop_share:
        return 1
    return rng.randint(1, max_loops)


def load_examples(split: str, traces: int, seed: int) -> list[Example]:
    """Synthetic examples for a split. The manifest must allow the generator."""
    default_manifest().require("synth_programmatic")
    generated, stats = synth.generate(split, traces, seed)
    if stats.rejected:
        raise GraphError("synth_rejected", f"verification rejected traces: {stats.rejected}")
    return [ex for tr in generated for ex in tr.examples]


def make_batch(examples: list[Example], device: torch.device, max_seq: int
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (inputs, targets, loss_mask), each (batch, time). Targets are next bytes."""
    seqs = []
    for ex in examples:
        ids, loss_start = token_ids(ex)
        if len(ids) > max_seq:
            raise GraphError("sequence_too_long", f"{len(ids)} > max_seq {max_seq}")
        seqs.append((ids, loss_start))
    width = max(len(ids) for ids, _ in seqs) - 1
    inputs = torch.full((len(seqs), width), PAD, dtype=torch.long)
    targets = torch.full((len(seqs), width), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.bool)
    for row, (ids, loss_start) in enumerate(seqs):
        n = len(ids) - 1
        inputs[row, :n] = torch.tensor(ids[:-1])
        targets[row, :n] = torch.tensor(ids[1:])
        mask[row, loss_start - 1:n] = True
    return inputs.to(device), targets.to(device), mask.to(device)


def loss_on_batch(model: LoopedTrunk, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                  loops: int, amp: bool = False) -> torch.Tensor:
    """Masked next-byte cross-entropy. `amp` runs the trunk under bf16 autocast on CUDA;
    the loss itself stays in fp32."""
    inputs, targets, mask = batch
    with torch.autocast(device_type=inputs.device.type, dtype=torch.bfloat16,
                        enabled=amp and inputs.device.type == "cuda"):
        logits = model(inputs, loops=loops).logits.float()
    per_token = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1),
                                reduction="none")
    return (per_token * mask.reshape(-1)).sum() / mask.sum().clamp(min=1)


def save_checkpoint(path: Path, model: LoopedTrunk, opt: torch.optim.Optimizer, step: int,
                    py_rng: random.Random, cfg: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "py_rng": py_rng.getstate(), "torch_rng": torch.get_rng_state(),
                "config": cfg, "config_hash": config_hash(cfg)}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, model: LoopedTrunk, opt: torch.optim.Optimizer,
                    py_rng: random.Random, cfg: dict[str, Any]) -> int:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config_hash"] != config_hash(cfg):
        raise GraphError("config_mismatch", "checkpoint was written with a different config")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    py_rng.setstate(state["py_rng"])
    torch.set_rng_state(state["torch_rng"])
    return int(state["step"])


def train(cfg: dict[str, Any], device: torch.device, resume: bool,
          log=print) -> dict[str, Any]:
    if device.type == "cpu":
        # Oversubscribed thread pools made CPU steps ~50x slower on a shared machine.
        torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    py_rng = random.Random(cfg["seed"])
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    latest = out / "latest.pt"
    step = 0
    if resume and latest.exists():
        step = load_checkpoint(latest, model, opt, py_rng, cfg)
        log(f"resumed from step {step}")
    if cfg["binding"] != "grammar":
        # Pointer and hybrid binding need a pointer loss on argument spans; not written yet.
        raise GraphError("binding_not_implemented",
                         f"binding {cfg['binding']!r} has no training loss yet; use grammar")
    if cfg["data"]["dir"]:
        from training.graph import dataset
        examples = [row[0] for row in dataset.load_for_training(cfg["data"]["dir"],
                                                                cfg["data"]["split"])]
    else:
        examples = load_examples(cfg["data"]["split"], cfg["data"]["traces"],
                                 cfg["data"]["data_seed"])
    tcfg = cfg["train"]
    max_loops = model.cfg.max_loops
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    tokens = 0
    last_loss = float("nan")
    first_loss = float("nan")
    while step < tcfg["steps"]:
        batch_examples = [examples[py_rng.randrange(len(examples))]
                          for _ in range(tcfg["batch"])]
        # Delayed mixed depth (Dory 2.0): one loop until mixed_after * steps, then uniform
        # k in 1..max_loops with a one_loop_share override.
        if step < tcfg["mixed_after"] * tcfg["steps"]:
            loops = 1
        else:
            loops = sample_loops(py_rng, tcfg["one_loop_share"], max_loops)
        batch = make_batch(batch_examples, device, tcfg["max_seq"])
        model.train()
        loss = loss_on_batch(model, batch, loops, amp=tcfg["amp"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        opt.step()
        step += 1
        tokens += int(batch[2].sum().item())
        last_loss = float(loss.item())
        if step == 1:
            first_loss = last_loss
        if step % tcfg["log_every"] == 0 or step == tcfg["steps"]:
            log(f"step {step} loops {loops} loss {last_loss:.4f}")
        if step % tcfg["checkpoint_every"] == 0 or step == tcfg["steps"]:
            save_checkpoint(out / f"step_{step:06d}.pt", model, opt, step, py_rng, cfg)
            save_checkpoint(latest, model, opt, step, py_rng, cfg)
    elapsed = time.perf_counter() - started
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 2**20
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report = {
        "steps": step, "final_loss": last_loss, "first_loss_logged": first_loss,
        "parameters": parameter_count(model), "tokens_per_s": tokens / max(elapsed, 1e-9),
        "peak_mem_mb": peak, "peak_mem_kind": "cuda" if device.type == "cuda" else "rss",
        "manifest_digest": default_manifest().digest(), "config_hash": config_hash(cfg),
        "examples": len(examples), "device": str(device),
        "model_config": asdict(model.cfg),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true", help="CPU smoke run from cfg.smoke")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--data-dir", default=None, help="dataset dir; overrides data.dir")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data"]["dir"] = args.data_dir
    device_name = args.device
    if args.smoke:
        device_name = "cpu"
        cfg["train"]["steps"] = cfg["smoke"]["steps"]
        cfg["train"]["batch"] = cfg["smoke"]["batch"]
        cfg["data"]["traces"] = cfg["smoke"]["traces"]
        cfg["threads"] = min(cfg["threads"], os.cpu_count() or 1)
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    report = train(cfg, select_device(device_name), args.resume)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
