#!/usr/bin/env python3
"""Short-adaptation follow-up to rope_budget_probe.py.

The shipped arm was trained with all 16 rotary pairs in every layer, so the
allocation variants in the probe are inference-time interventions on a model
that never saw them. This asks a narrower question: after a short, equal
continued-training budget, does an allocation stay worse, recover, or beat the
full-RoPE baseline?

Each arm starts from the same checkpoint, gets the same number of steps and
the same batches (fixed seed), and is scored on the held-out intent rows.
CPU only, 1 thread.

Usage:
  TMPDIR=/data/agent-work/tmp python rope_budget_adapt.py \
      --out results/rope_budget_adapt.json --steps 120
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rope_budget_probe import (  # noqa: E402
    CKPT, ROOT, alloc_greedy, alloc_uniform, full_cfg, load_corpora,
    run_cfg, RopePatcher,
)
from loader import load_arm  # noqa: E402

INTENT_TRAIN = "/data/ornith-byte/intent/train.jsonl"


def stream_from(path, n_rows):
    out = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            if i >= n_rows:
                break
            row = json.loads(line)
            out.append((row.get("text", "") + "\n" + row.get("target", "") + "\n").encode())
    return b"".join(out)


def batches(stream, T, B, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        off = torch.randint(0, max(1, len(stream) - T - 1), (B,), generator=g)
        rows = [stream[int(o):int(o) + T] for o in off]
        out.append(torch.tensor([list(r) for r in rows], dtype=torch.long))
    return out


def lm_loss(model, ids):
    out = model(ids)
    logits = out[0] if isinstance(out, tuple) else out
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))


def train_arm(cfg, data, steps, lr, T, B, val_rows, seed=0):
    model, _ = load_arm(CKPT)
    for param in model.parameters():
        param.requires_grad_(True)
    patcher = RopePatcher(model)
    val_initial = run_cfg(model, patcher, full_cfg(patcher.nlayers, patcher.npairs), val_rows)
    model.train()
    patcher.apply(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 5) if s < steps else 0.0)
    t0 = time.time()
    losses = []
    for step, ids in enumerate(data[:steps]):
        opt.zero_grad()
        loss = lm_loss(model, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
    train_s = time.time() - t0
    model.eval()
    patcher.reset()
    val_int = run_cfg(model, patcher, full_cfg(patcher.nlayers, patcher.npairs), val_rows)
    val_cfg = run_cfg(model, patcher, cfg, val_rows)
    return {
        "coverage": [len(c) for c in cfg],
        "loss_first": losses[0],
        "loss_last10": sum(losses[-10:]) / min(10, len(losses)),
        "train_s": train_s,
        "val_ce_initial_full_rope": val_initial,
        "val_ce_full_rope": val_int,
        "val_ce_arm_rope": val_cfg,
        "recover_delta": val_cfg - val_int,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "rope_budget_adapt.json"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--train-rows", type=int, default=2000)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    _, intent_val = load_corpora(n_intent=60)
    stream = stream_from(INTENT_TRAIN, args.train_rows)
    data = batches(stream, args.seq, args.batch, args.steps, seed=0)

    # Per-layer demand from the probe run (pair-off sum). The env override
    # exists so an arm can be re-run against a profile computed elsewhere.
    demand = None
    dem = os.environ.get("ROPE_DEMAND")
    if dem:
        demand = json.loads(dem)
    else:
        probe_path = os.path.join(HERE, "results", "rope_budget.json")
        if os.path.exists(probe_path):
            demand = json.load(open(probe_path))["demand"]["pair_sum"]
    if demand is None:
        raise SystemExit("no demand profile: run rope_budget_probe.py first "
                         "or set ROPE_DEMAND")

    arms = {
        "baseline_all16": full_cfg(8, 16),
        "uniform_B64": alloc_uniform(64, 8, 16),
        "profile_greedy_B64": alloc_greedy(demand, 64, 16),
        "nope_all": [[] for _ in range(8)],
    }
    report = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "ckpt": CKPT,
            "steps": args.steps,
            "batch": args.batch,
            "seq": args.seq,
            "lr": args.lr,
            "threads": args.threads,
            "train_rows_used": min(args.train_rows, 2000),
            "val_rows": len(intent_val),
            "demand": demand,
        },
        "arms": {},
    }
    for name, cfg in arms.items():
        report["arms"][name] = train_arm(cfg, data, args.steps, args.lr,
                                        args.seq, args.batch, intent_val)
        r = report["arms"][name]
        print("[adapt] %-20s cov=%s last10=%.4f val_ce_arm=%.4f val_ce_full=%.4f"
              % (name, r["coverage"], r["loss_last10"], r["val_ce_arm_rope"],
                 r["val_ce_full_rope"]), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print("[done] " + args.out, flush=True)


if __name__ == "__main__":
    main()
