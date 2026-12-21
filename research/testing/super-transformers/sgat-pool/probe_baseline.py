#!/usr/bin/env python3
"""Baseline pool diagnostics on the shipped 3.08M Rebar arm.

Reproduces, on a real intent corpus instead of five sentences, the three
baseline facts the SGAT-Pool candidate is built on:

  1. routing collapse   - top-2 selection share and mean gate weight per expert,
                          router entropy (nats) per layer;
  2. expert-off KL      - next-byte KL with one expert (or the whole pool) at
                          one layer ablated, per layer and per expert;
  3. pool redundancy    - the same KL for the whole pool at a layer, plus the
                          pool output norm relative to the residual.

CPU only. Writes results/baseline_probe.json and prints a compact table.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def capture_pool_inputs(model, ids):
    """Run the arm once and return, per layer, the pool input and output."""
    recorded = {}
    pool = model.pool
    orig = pool.forward

    def wrapped(x, layer):
        y = orig(x, layer)
        recorded.setdefault(layer, []).append((x.detach(), y.detach()))
        return y

    pool.forward = wrapped
    try:
        with torch.no_grad():
            base_logits = C.logits_of(model, ids)
    finally:
        pool.forward = orig
    return base_logits, {li: (torch.cat([a for a, _ in v]), torch.cat([b for _, b in v]))
                         for li, v in recorded.items()}


def routing_stats(model, x_by_layer):
    pool = model.pool
    rows = {}
    for layer in range(C.N_LAYERS):
        x = x_by_layer[layer]
        probs, topv, topi = C.pool_weights(pool, layer, x)
        sel = torch.zeros(pool.e)
        mass = torch.zeros(pool.e)
        for e in range(pool.e):
            sel[e] = float((topi == e).float().sum())
            mass[e] = float((topv * (topi == e).to(topv.dtype)).sum())
        sel = sel / sel.sum()
        mass = mass / mass.sum()
        ent_full = C.entropy_nats(probs)
        ent_top = C.entropy_nats(topv)
        rows["L%d" % layer] = {
            "selection_share": [round(float(v), 4) for v in sel],
            "gate_mass": [round(float(v), 4) for v in mass],
            "router_entropy_nats": round(ent_full, 4),
            "router_entropy_max": round(float(torch.tensor(float(pool.e)).log()), 4),
            "topk_weight_entropy_nats": round(ent_top, 4),
            "dead_experts": [int(i) for i in range(pool.e) if float(sel[i]) == 0.0],
        }
    return rows


def ablation_kl(model, ids, ids_target, base_logits, layer, experts):
    pool = model.pool
    orig = pool.forward

    def wrapped(x, li):
        if li != layer:
            return orig(x, li)
        return C.pool_out(pool, li, x, ablate=set(experts))

    pool.forward = wrapped
    try:
        with torch.no_grad():
            ablated = C.logits_of(model, ids)
    finally:
        pool.forward = orig
    return C.kl_rows(base_logits, ablated), C.ce_rows(ablated, ids_target)


if __name__ == "__main__":
    model, ck = C.load_model()
    text = C.load_text("val")
    stream = C.encode_text(text)
    ids, ids_target = C.chunk_stream(stream)
    ids, ids_target = ids[:8], ids_target[:8]       # 8 x 128 held-out bytes
    print("corpus: val bytes=%d chunks=%s" % (len(stream), tuple(ids.shape)))

    base_logits, captured = capture_pool_inputs(model, ids)
    x_by_layer = {li: v[0] for li, v in captured.items()}
    y_by_layer = {li: v[1] for li, v in captured.items()}

    base_ce = C.ce_rows(base_logits, ids_target)
    print("baseline CE %.6f  (%.4f bits/byte)" % (base_ce, base_ce / 0.6931471805599453))

    report = {
        "checkpoint": C.CKPT,
        "params": sum(p.numel() for p in model.parameters()),
        "pool_params": sum(p.numel() for p in model.pool.parameters()),
        "corpus": {"split": "val", "bytes": len(stream),
                   "chunks": int(ids.shape[0])},
        "baseline_ce": base_ce,
        "routing": routing_stats(model, x_by_layer),
        "pool_output_ratio": {},
        "expert_off_kl": {},
        "pool_off_kl": {},
    }

    # pool output relative to the residual it is added to
    for layer in range(C.N_LAYERS):
        x, y = x_by_layer[layer], y_by_layer[layer]
        report["pool_output_ratio"]["L%d" % layer] = {
            "pool_norm": round(float(y.norm(dim=-1).mean()), 4),
            "resid_norm": round(float(x.norm(dim=-1).mean()), 4),
            "cos_pool_resid": round(float(torch.nn.functional.cosine_similarity(y, x, dim=-1).mean()), 4),
        }

    # expert-off KL, per layer and expert, measured on the next-byte distribution
    for layer in range(C.N_LAYERS):
        for e in range(model.pool.e):
            kl, ce = ablation_kl(model, ids, ids_target, base_logits, layer, [e])
            report["expert_off_kl"]["L%d.e%d" % (layer, e)] = {
                "kl_nats": round(kl, 6), "ce": round(ce, 6)}
        kl, ce = ablation_kl(model, ids, ids_target, base_logits, layer, list(range(model.pool.e)))
        report["pool_off_kl"]["L%d" % layer] = {"kl_nats": round(kl, 6), "ce": round(ce, 6)}

    path = C.save_json("baseline_probe.json", report)

    print("\nROUTING (top-2 selection share | gate mass | router entropy nats)")
    for layer, row in report["routing"].items():
        print(" %s sel=%s mass=%s H=%.4f/%.4f Htop=%.4f" % (
            layer, row["selection_share"], row["gate_mass"],
            row["router_entropy_nats"], row["router_entropy_max"],
            row["topk_weight_entropy_nats"]))
    print("\nEXPERT-OFF KL (nats)")
    for layer in range(C.N_LAYERS):
        vals = [report["expert_off_kl"]["L%d.e%d" % (layer, e)]["kl_nats"]
                for e in range(model.pool.e)]
        print(" L%d %s  pool-off %.6f" % (layer, ["%.6f" % v for v in vals],
                                          report["pool_off_kl"]["L%d" % layer]["kl_nats"]))
    print("\nwrote", path)
