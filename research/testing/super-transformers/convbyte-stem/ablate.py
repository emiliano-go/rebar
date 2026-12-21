"""Quality ablation for ConvByte-Stem on the shipped Rebar arm.

Protocol (identical for every arm):
  * same checkpoint, same corpus, same batch order (one seeded generator),
    same optimiser, same steps;
  * the base parameters always train at --lr-base, and the conv stem (when the
    arm has one) trains at --lr-conv in its own parameter group;
  * validation CE is measured on fixed held-out windows at step 0, then every
    --eval-every steps, so an arm's curve is comparable to the baseline's.

Arms:
  base        no conv (the control)
  stem-k1     depthwise k=1 (pointwise) stem: the parameter-light control
  stem-k3     depthwise causal k=3 stem before block 0
  stem-k5     depthwise causal k=5 stem before block 0
  stem-k3-par three parallel k=3 branches, dilations 1/4/16 (PheromoneLM-style)
  block-k3    depthwise causal k=3 before every block's attention (8x)

Usage:
  python ablate.py --arm stem-k3 --steps 200 --seed 0 --out arm_stem-k3.json
  python ablate.py --arm base --fixed uniform        # inference-time kernel only
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

import harness
from conv_stem import (install, n_stem_params, set_fixed_kernel, stem_params)

ARMS = {
    "base": dict(placement=None, kernel=0, dilations=()),
    "stem-k1": dict(placement="stem", kernel=1, dilations=(1,)),
    "stem-k3": dict(placement="stem", kernel=3, dilations=(1,)),
    "stem-k5": dict(placement="stem", kernel=5, dilations=(1,)),
    "stem-k3-par": dict(placement="stem", kernel=3, dilations=(1, 4, 16)),
    "block-k3": dict(placement="block", kernel=3, dilations=(1,)),
}


def build(arm):
    model, _ = harness.load()
    spec = ARMS[arm]
    if spec["placement"] is not None:
        install(model, placement=spec["placement"], kernel=spec["kernel"],
                dilations=spec["dilations"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--train-base", action="store_true",
                    help="also train the base weights (default: frozen arm, "
                         "only the graft trains)")
    ap.add_argument("--lr-base", type=float, default=1e-5)
    ap.add_argument("--lr-conv", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-windows", type=int, default=96)
    ap.add_argument("--fixed", default=None,
                    help="hand-set kernel (uniform/triangular/prev); no training")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    harness.pin_cpu()
    torch.manual_seed(args.seed)
    model = build(args.arm)
    if args.fixed:
        set_fixed_kernel(model, args.fixed)
        args.steps = 0          # inference-time kernel only: no training
    train, val = harness.corpus()
    windows = harness.val_windows(val, args.T, args.val_windows)

    conv_ps = stem_params(model)
    base_ps = [p for p in model.parameters()
               if not any(p is c for c in conv_ps)]
    if args.train_base:
        for p in base_ps:
            p.requires_grad_(True)
    groups = [{"params": base_ps, "lr": args.lr_base, "weight_decay": 0.0}]
    if conv_ps:
        groups.append({"params": conv_ps, "lr": args.lr_conv,
                       "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    gen = torch.Generator().manual_seed(args.seed)
    curve = []
    model.train()
    t0 = time.perf_counter()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            ce = harness.eval_ce(model, windows)
            curve.append({"step": step, "val_ce": round(ce, 6),
                          "val_ppl": round(harness.ppl(ce), 6),
                          "elapsed_s": round(time.perf_counter() - t0, 2)})
            print(f"[{args.arm}] step {step}: val CE {ce:.5f} "
                  f"PPL {harness.ppl(ce):.4f}", flush=True)
        if step == args.steps:
            break
        ids = harness.batch(train, args.B, args.T, gen)
        logits, _ = model(ids)
        loss = harness.ce_loss(logits, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    conv_diag = {}
    for name, mod in [("stem", getattr(model, "conv_stem", None))] + [
            (f"block{li}", getattr(b, "pre_conv", None))
            for li, b in enumerate(model.blocks)]:
        if mod is None:
            continue
        conv_diag[name] = {
            "scale_abs_mean": round(float(mod.scale.detach().abs().mean()), 6),
            "scale_abs_max": round(float(mod.scale.detach().abs().max()), 6),
            "weight_l2": round(float(sum((c.weight.detach() ** 2).sum()
                                        for c in mod.convs) ** 0.5), 6),
        }
    rec = {
        "arm": args.arm,
        "train_base": args.train_base,
        "conv_diag": conv_diag,
        "spec": ARMS[args.arm],
        "fixed_kernel": args.fixed,
        "seed": args.seed,
        "steps": args.steps,
        "B": args.B, "T": args.T,
        "lr_base": args.lr_base, "lr_conv": args.lr_conv,
        "train_base": args.train_base,
        "base_params": sum(p.numel() for p in base_ps),
        "stem_params": n_stem_params(model),
        "total_params": sum(p.numel() for p in model.parameters()),
        "seconds": round(time.perf_counter() - t0, 2),
        "curve": curve,
    }
    print(json.dumps({k: rec[k] for k in
                      ("arm", "stem_params", "total_params", "seconds")}))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
