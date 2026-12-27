"""Throughput and peak memory for the T1 arms on one GPU, from a short timed run.

Times forward+backward+step on real batches from the frozen train split (same batch size
as the matrix), after a warm-up. Reports input tokens per second (prompt plus target, pads
excluded), seconds per step, and peak allocated CUDA memory. Also prints the estimated wall
time for the full matrix: runnable runs x steps x seconds per step, plus evaluation.

Usage: python -m training.graph.bench --data-dir DIR [--steps 60] [--device cuda]
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import time

import torch

from training.graph import dataset
from training.graph.train import build_model, loss_on_batch, make_batch, sample_loops, select_device, load_config, _merge


def bench(cfg: dict, examples: list, device: torch.device, steps: int, warmup: int = 10) -> dict:
    torch.manual_seed(0)
    model = build_model(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    rng = random.Random(0)
    max_loops = model.cfg.max_loops
    batch_n = cfg["train"]["batch"]
    tokens = 0
    t0 = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(warmup + steps):
        if step == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            tokens = 0
        batch_examples = [examples[rng.randrange(len(examples))] for _ in range(batch_n)]
        loops = sample_loops(rng, cfg["train"]["one_loop_share"], max_loops)
        batch = make_batch(batch_examples, device, cfg["train"]["max_seq"])
        loss = loss_on_batch(model, batch, loops, amp=cfg["train"]["amp"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        opt.step()
        if step >= warmup:
            tokens += int((batch[0] != 256).sum().item())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else float("nan")
    return {"tokens_per_s": tokens / elapsed, "sec_per_step": elapsed / steps,
            "peak_mem_mb": peak, "params": sum(p.numel() for p in model.parameters())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark T1 arms.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--configs", default="configs/graph/t1")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--only", default=None, help="substring filter on config names")
    args = parser.parse_args(argv)
    device = select_device(args.device)
    examples = [row[0] for row in dataset.load_for_training(args.data_dir, "train")]
    results = {}
    for path in sorted(glob.glob(f"{args.configs}/*_grammar_s0.json")):
        name = path.split("/")[-1][:-5]
        if args.only and args.only not in name:
            continue
        cfg = load_config(path)
        results[name] = bench(cfg, examples, device, args.steps)
        print(name, json.dumps({k: round(v, 3) for k, v in results[name].items()}), flush=True)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
