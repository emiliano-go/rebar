#!/usr/bin/env python3
"""Equal-parameter pool replacement on the shipped 3.08M Rebar arm.

Protocol (CPU only, backbone frozen, no model servers):

  1. capture   - run the shipped arm over real intent bytes and record, for
                 every block, the pool input x and the shipped pool output y;
  2. distill   - train a replacement pool to reproduce y from x (per-layer
                 relative MSE), with the same total parameter budget;
  3. evaluate  - plug the trained pool back into the arm and measure next-byte
                 CE / KL against the shipped arm, routing entropy, neuron
                 usage collapse and ablation KL.

Variants share the 790,528-parameter pool budget of the shipped SharedPool:
  swiglu4       the shipped 4-expert SwiGLU pool, reinitialised (control)
  sgat_entropy  product top-k, low-dim entropy/byte-class router
  sgat_hidden   product top-k, low-rank full-hidden router (router ablation)
  sgat_flat     flat top-k (no product key), entropy/byte-class router
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C          # noqa: E402
from sgat_pool import SGATPool, build_sgat  # noqa: E402
from v2 import SharedPool    # noqa: E402

BUDGET = 790_528            # shipped pool parameters


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------

def capture(model, ids, layers=range(8)):
    """Per-layer (pool input, pool output) over a batch of byte chunks."""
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
            logits = C.logits_of(model, ids)
    finally:
        pool.forward = orig
    flat = {li: (torch.cat([a for a, _ in v]).reshape(-1, v[0][0].shape[-1]),
                 torch.cat([b for _, b in v]).reshape(-1, v[0][1].shape[-1]))
            for li, v in recorded.items() if li in layers}
    return logits, flat


def stack_capture(cap, layer_list):
    xs = torch.cat([cap[li][0] for li in layer_list])
    ys = torch.cat([cap[li][1] for li in layer_list])
    return xs, ys


# ---------------------------------------------------------------------------
# variants
# ---------------------------------------------------------------------------

def make_variant(name, seed=0):
    if name == "swiglu4":
        torch.manual_seed(seed)
        return SharedPool(C.D, C.N_LAYERS)
    if name == "sgat_entropy":
        return build_sgat(C.D, C.N_LAYERS, BUDGET, groups=2, top_k=8,
                          router="entropy", seed=seed)
    if name.startswith("sgat_entropy_k"):
        return build_sgat(C.D, C.N_LAYERS, BUDGET, groups=2,
                          top_k=int(name.rsplit("_k", 1)[1]),
                          router="entropy", seed=seed)
    if name == "sgat_hidden":
        return build_sgat(C.D, C.N_LAYERS, BUDGET, groups=2, top_k=8,
                          router="hidden", seed=seed)
    if name == "sgat_flat":
        return build_sgat(C.D, C.N_LAYERS, BUDGET, groups=1, top_k=8,
                          router="entropy", seed=seed)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# distill
# ---------------------------------------------------------------------------

def _pool_forward(pool, x, li):
    """The pool's value, with the dense control's unused experts skipped.

    SharedPool.forward computes every expert and masks the weights; only the
    top-k have a nonzero weight, so computing those k gives the same value.
    """
    if not isinstance(pool, SharedPool):
        return pool(x, li)
    shape = x.shape
    x = x.reshape(1, -1, shape[-1])     # SharedPool.forward wants (B, T, d)
    _, topv, topi = C.pool_weights(pool, li, x)
    out = torch.zeros_like(x)
    for e in range(pool.e):
        if not bool((topi == e).any()):
            continue
        w = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
        out = out + w * C.expert_out(pool, e, x)
    return out.reshape(shape)


def distill(pool, data, steps=1200, batch=2048, lr=2e-3, seed=0, log_every=300):
    """Match the shipped pool output per layer. `data` is {layer: (x, y)}."""
    torch.manual_seed(seed)
    layers = sorted(data)
    xs = {li: data[li][0] for li in layers}
    ys = {li: data[li][1] for li in layers}
    # normalise each layer's target so every layer weighs the same
    rms = {li: float(ys[li].pow(2).mean().sqrt()) for li in layers}
    opt = torch.optim.Adam(pool.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = xs[layers[0]].shape[0]
    history = []
    t0 = time.time()
    for step in range(steps):
        li = layers[step % len(layers)]
        idx = torch.randint(0, n, (batch,))
        x = xs[li][idx]
        target = ys[li][idx] / rms[li]
        pred = _pool_forward(pool, x, li) / rms[li]
        mse = F.mse_loss(pred, target)
        cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        loss = mse + 0.1 * cos
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pool.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            history.append({"step": step, "layer": li, "loss": float(loss.detach()),
                            "mse": float(mse.detach()), "cos": float(1.0 - cos.detach())})
    return {"steps": steps, "seconds": round(time.time() - t0, 1),
            "history": history, "target_rms": rms}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def routing_metrics(pool, x_by_layer):
    rows = {}
    for li in sorted(x_by_layer):
        x = x_by_layer[li]
        if isinstance(pool, SGATPool):
            ids, weights = pool.route(x, li)
            if pool.groups == 2:
                probs = pool.group_probs(x, li)
                group_max = [float(v.detach()) for v in probs.max(-1).values.mean(0)]
                group_ent = [float(v.detach()) for v in
                             (-(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(-1)).mean(0)]
            else:
                probs = pool.group_probs(x, li)
                group_max = [float(probs.max(-1).values.mean())]
                group_ent = [float((-(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(-1)).mean())]
            usage = torch.bincount(ids.reshape(-1), minlength=pool.n).float()
            share = usage / usage.sum()
            nhot = pool.k
            ent = C.entropy_nats(weights)
            max_ent = math.log(pool.k)
        else:
            _, topv, topi = C.pool_weights(pool, li, x)
            share = torch.zeros(pool.e)
            for e in range(pool.e):
                share[e] = float((topi == e).float().sum())
            share = share / share.sum()
            group_max, group_ent = [], []
            ent = C.entropy_nats(topv)
            max_ent = math.log(pool.k)
            usage = share * x.shape[0]
            nhot = pool.k
        nz = share[share > 0]
        gini = float(1.0 - (nz.sort().values * torch.arange(1, len(nz) + 1)).sum()
                     / (len(nz) * nz.sum())) if len(nz) else 1.0
        rows["L%d" % li] = {
            "active_per_token": nhot,
            "entropy_nats": round(ent, 4),
            "entropy_max": round(max_ent, 4),
            "effective_experts": round(math.exp(ent), 3),
            "max_usage_share": round(float(share.max()), 4),
            "used_experts": int((share > 0).sum()),
            "total_experts": int(pool.n if isinstance(pool, SGATPool) else pool.e),
            "gini_usage": round(gini, 4),
            "group_max_prob": [round(v, 4) for v in group_max],
            "group_entropy_nats": [round(v, 4) for v in group_ent],
        }
    return rows


def model_kl_and_ce(model, ids, ids_target, base_logits):
    with torch.no_grad():
        logits = C.logits_of(model, ids)
    return {"kl_nats": C.kl_rows(base_logits, logits),
            "ce": C.ce_rows(logits, ids_target),
            "top1_agreement": float((logits.argmax(-1) == base_logits.argmax(-1)).float().mean())}


def ablate_pool(model, ids, ids_target, base_logits, layer, pool, mode, targets=()):
    """Next-byte KL with part of the pool removed at one layer.

    mode "pool"          - the whole pool at that layer is zeroed
    mode "neurons"       - the SGAT neurons in `targets` are masked out
    mode "dense_experts" - the SwiGLU experts in `targets` are removed
    """
    orig = pool.forward

    if mode == "pool":
        def wrapped(x, li):
            return torch.zeros_like(x) if li == layer else orig(x, li)
    elif mode == "neurons":
        keep_ids = torch.tensor(list(targets))
        def wrapped(x, li):
            if li != layer:
                return orig(x, li)
            sel, w = pool.route(x, li)
            keep = ~torch.isin(sel, keep_ids)
            return pool.expert_out(x, sel, w * keep)
    elif mode == "dense_experts":
        def wrapped(x, li):
            if li != layer:
                return orig(x, li)
            return C.pool_out(pool, li, x, ablate=set(targets))
    else:
        raise ValueError(mode)

    pool.forward = wrapped
    try:
        with torch.no_grad():
            ablated = C.logits_of(model, ids)
    finally:
        pool.forward = orig
    return {"kl_nats": C.kl_rows(base_logits, ablated),
            "ce": C.ce_rows(ablated, ids_target)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="swiglu4,sgat_entropy")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--capture-chunks", type=int, default=160)
    ap.add_argument("--eval-chunks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sgat_results.json")
    args = ap.parse_args()

    model, ck = C.load_model()
    train_ids, _ = C.chunk_stream(C.encode_text(C.load_text("train")))
    val_ids, val_target = C.chunk_stream(C.encode_text(C.load_text("val")))
    train_ids = train_ids[: args.capture_chunks]
    val_ids, val_target = val_ids[: args.eval_chunks], val_target[: args.eval_chunks]
    print("capture %s chunks, eval %s chunks" % (tuple(train_ids.shape), tuple(val_ids.shape)),
          flush=True)

    t0 = time.time()
    _, train_cap = capture(model, train_ids)
    base_val_logits, val_cap = capture(model, val_ids)
    print("captured in %.1fs" % (time.time() - t0), flush=True)
    x_val = {li: val_cap[li][0] for li in val_cap}
    y_val = {li: val_cap[li][1] for li in val_cap}
    base_ce = C.ce_rows(base_val_logits, val_target)
    print("shipped arm val CE %.6f" % base_ce, flush=True)

    results = {
        "checkpoint": C.CKPT,
        "budget": BUDGET,
        "shipped_pool_params": sum(p.numel() for p in model.pool.parameters()),
        "shipped_val_ce": base_ce,
        "chunks": {"train": int(train_ids.shape[0]), "val": int(val_ids.shape[0])},
        "variants": {},
    }

    SHIPPED_POOL = model.pool

    for name in args.variants.split(","):
        print("\n== %s" % name, flush=True)
        torch.manual_seed(args.seed)
        pool = make_variant(name, seed=args.seed)
        params = sum(p.numel() for p in pool.parameters())
        split = pool.split_count() if isinstance(pool, SGATPool) else {
            "experts": sum(p.numel() for p in pool.w1) + sum(p.numel() for p in pool.w2),
            "router": sum(p.numel() for r in pool.routers for p in r.parameters()),
            "total": params, "neurons": 4 * 512, "groups": 1, "top_k": 2}
        print("params", params, split, flush=True)

        t0 = time.time()
        train_info = distill(pool, train_cap, steps=args.steps, batch=args.batch, seed=args.seed)
        print("distilled %d steps in %.1fs, last loss %.5f"
              % (args.steps, time.time() - t0, train_info["history"][-1]["loss"]), flush=True)

        # per-layer fit on held-out pool I/O
        fit = {}
        for li in sorted(x_val):
            with torch.no_grad():
                pred = _pool_forward(pool, x_val[li], li)
            tgt = y_val[li]
            fit["L%d" % li] = {
                "rel_mse": round(float((pred - tgt).pow(2).mean() / tgt.pow(2).mean()), 5),
                "cosine": round(float(F.cosine_similarity(pred, tgt, dim=-1).mean()), 5),
                "norm_ratio": round(float(pred.norm(dim=-1).mean() / tgt.norm(dim=-1).mean()), 4),
            }
        mean_rel_mse = sum(v["rel_mse"] for v in fit.values()) / len(fit)
        mean_cos = sum(v["cosine"] for v in fit.values()) / len(fit)
        print("held-out pool fit relMSE %.5f cosine %.5f" % (mean_rel_mse, mean_cos), flush=True)

        # plug back into the arm
        model.pool = pool
        lm = model_kl_and_ce(model, val_ids, val_target, base_val_logits)
        print("after swap: CE %.6f (%.6f)  KL %.6f  top1 %.4f"
              % (lm["ce"], lm["ce"] - base_ce, lm["kl_nats"], lm["top1_agreement"]), flush=True)

        route = routing_metrics(pool, x_val)
        for li in ("L0", "L3", "L7"):
            r = route[li]
            print("  %s H=%.3f/%.3f eff=%.2f maxshare=%.3f used=%d/%d"
                  % (li, r["entropy_nats"], r["entropy_max"], r["effective_experts"],
                     r["max_usage_share"], r["used_experts"], r["total_experts"]), flush=True)

        # ablation KL at two layers: whole pool off, and the most-used 1% off
        abl = {}
        for li in (3, 7):
            abl["L%d.pool_off" % li] = ablate_pool(
                model, val_ids, val_target, base_val_logits, li, pool, "pool")
            if isinstance(pool, SGATPool):
                ids_sel, _ = pool.route(x_val[li], li)
                usage = torch.bincount(ids_sel.reshape(-1), minlength=pool.n)
                top = torch.topk(usage, max(1, int(0.01 * pool.n))).indices.tolist()
                abl["L%d.top1pct_off" % li] = ablate_pool(
                    model, val_ids, val_target, base_val_logits, li, pool,
                    "neurons", top)
            else:
                for e in range(pool.e):
                    abl["L%d.e%d" % (li, e)] = ablate_pool(
                        model, val_ids, val_target, base_val_logits, li, pool,
                        "dense_experts", [e])
        # restore the shipped pool for the next variant
        model.pool = SHIPPED_POOL
        results["variants"][name] = {
            "params": params, "split": split,
            "distill": {k: v for k, v in train_info.items() if k != "history"},
            "distill_history": train_info["history"],
            "heldout_fit": fit, "mean_rel_mse": round(mean_rel_mse, 5),
            "mean_cosine": round(mean_cos, 5),
            "lm": lm, "routing": route, "ablation": abl,
        }
        C.save_json(args.out, results)
        print("done", flush=True)

    path = C.save_json(args.out, results)
    print("\nwrote", path)
