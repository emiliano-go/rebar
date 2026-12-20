#!/usr/bin/env python3
"""Uniform nested rotary coverage curve, c = 0..16 pairs in every layer.

Complements rope_budget_probe.py: the allocation experiments change which layer
gets how many pairs, this changes how many pairs every layer gets while always
keeping the highest-frequency pairs (nested subset of one master bank). The
marginal column is the CE cost of adding pair c, i.e. the derivative of the
curve that a budget decision actually reads.

CPU only, 1 thread.

Usage:
  TMPDIR=/data/agent-work/tmp python rope_budget_curve.py \
      --out results/rope_budget_curve.json
"""
import argparse
import json
import math
import os
import time
from datetime import datetime, timezone

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from rope_budget_probe import (  # noqa: E402
    CKPT, RopePatcher, alloc_greedy, alloc_waterfill, chunks_of, full_cfg,
    load_corpora, run_cfg,
)
from loader import load_arm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "rope_budget_curve.json"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--coverages", default="0,1,2,3,4,5,6,7,8,10,12,14,16")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    model, _ = load_arm(CKPT)
    model.eval()
    patcher = RopePatcher(model)
    L, P = patcher.nlayers, patcher.npairs
    _, intent = load_corpora(n_intent=60)
    intent_long = chunks_of([b for _, b in intent])[:3]

    covs = [int(c) for c in args.coverages.split(",")]
    report = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "ckpt": CKPT,
            "threads": args.threads,
            "layers": L,
            "coverages": covs,
        },
        "curve": {},
    }
    prev = None
    for c in covs:
        cfg = [list(range(c)) for _ in range(L)]
        ce_i = run_cfg(model, patcher, cfg, intent)
        ce_l = run_cfg(model, patcher, cfg, intent_long)
        report["curve"][str(c)] = {
            "ce_intent": ce_i,
            "ppl_intent": math.exp(ce_i),
            "ce_intent_long": ce_l,
            "ppl_intent_long": math.exp(ce_l),
            "marginal_ce_intent": None if prev is None else ce_i - prev,
        }
        prev = ce_i
        print("[curve] c=%2d ce_intent=%.6f ppl=%.4f ce_long=%.6f marginal=%s"
              % (c, ce_i, math.exp(ce_i), ce_l,
                 "n/a" if report["curve"][str(c)]["marginal_ce_intent"] is None
                 else "%+.6f" % report["curve"][str(c)]["marginal_ce_intent"]),
              flush=True)

    # length extrapolation over three 512-byte chunks, full-prefix CE and
    # last-32-byte CE averaged over chunks (the probe's single chunk was noisy)
    demand = None
    probe_path = os.path.join(HERE, "results", "rope_budget.json")
    if os.path.exists(probe_path):
        demand = json.load(open(probe_path))["demand"]["pair_sum"]
    variants = {
        "c0_nope_all": [[] for _ in range(L)],
        "c4": [list(range(4)) for _ in range(L)],
        "c8": [list(range(8)) for _ in range(L)],
        "c12": [list(range(12)) for _ in range(L)],
        "c16_full": full_cfg(L, P),
    }
    if demand is not None:
        variants["profile_greedy_B64"] = alloc_greedy(demand, 64, P)
    phase = None
    if probe_path and os.path.exists(probe_path):
        phase = json.load(open(probe_path))["demand"]["phase_off"]
    lengths = [64, 128, 192, 256, 384, 512]
    report["length"] = {}
    for name, cfg in variants.items():
        patcher.apply(cfg)
        try:
            per_len = {}
            for upto in lengths:
                full, tail = [], []
                for _, blob in intent_long:
                    ids = torch.tensor([list(blob[:upto])], dtype=torch.long)
                    with torch.inference_mode():
                        out = model(ids)
                    logits = (out[0] if isinstance(out, tuple) else out)[0].float()
                    lp = torch.log_softmax(logits[:-1], -1)
                    tgt = ids[0, 1:]
                    nll = -lp.gather(-1, tgt[:, None])
                    full.append(float(nll.mean()))
                    tail.append(float(nll[-32:].mean()))
                per_len[str(upto)] = {
                    "ce_full": sum(full) / len(full),
                    "ce_last32": sum(tail) / len(tail),
                }
            report["length"][name] = per_len
        finally:
            patcher.reset()
        print("[length] %-20s %s" % (
            name, " ".join("%s:%.3f" % (L, v["ce_full"])
                           for L, v in report["length"][name].items())), flush=True)

    # the same B=64 allocation exercise scored by phase-off instead of pair sum
    report["alloc_phase"] = {}
    if phase is not None:
        for name, cfg in {
            "phase_greedy_B64": alloc_greedy(phase, 64, P),
            "phase_waterfill_B64": alloc_waterfill(phase, 64, P),
        }.items():
            ce_i = run_cfg(model, patcher, cfg, intent)
            ce_l = run_cfg(model, patcher, cfg, intent_long)
            report["alloc_phase"][name] = {
                "coverage": [len(c) for c in cfg],
                "ce_intent": ce_i,
                "ce_intent_long": ce_l,
            }
            print("[alloc] %-20s cov=%s ce_intent=%.6f ce_long=%.6f"
                  % (name, [len(c) for c in cfg], ce_i, ce_l), flush=True)

    report["meta"]["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print("[done] " + args.out, flush=True)


if __name__ == "__main__":
    main()
