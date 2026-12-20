#!/usr/bin/env python3
"""Measure the shipped Rebar arm: routing, sparsity, spectra, quantization and
low-rank sensitivity. CPU only, no training, no benchmark scoring.

Writes results/probe.json and prints a compact report.
"""
import copy
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
TEXTS = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "list the files in the current directory and show their sizes",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly",
    "please translate this sentence into spanish and send it to maria",
]


def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def logits(model, text):
    with torch.no_grad():
        out = model(ids_of(text))
    return (out[0] if isinstance(out, tuple) else out)[0].float()


def kl(p, q):
    lp = torch.log_softmax(p, -1)
    lq = torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def top1(p, q):
    return float((p.argmax(-1) == q.argmax(-1)).float().mean())


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, ck = load_arm(CKPT)
    model.eval()
    report = {}

    # ---- 1. parameter budget -------------------------------------------------
    budget = {}
    for name, p in model.named_parameters():
        key = "emb" if name.startswith("emb") else "pool" if name.startswith("pool") else (
            "slow" if name.startswith("slow") else "block" if name.startswith("blocks") else "other")
        budget[key] = budget.get(key, 0) + p.numel()
    report["param_budget"] = budget
    report["param_total"] = sum(budget.values())

    # ---- 2. baseline logits --------------------------------------------------
    base = {t: logits(model, t) for t in TEXTS}

    # ---- 3. routing and activation sparsity ----------------------------------
    routes = {}
    hooks = []
    for li, router in enumerate(model.pool.routers):
        def hook(mod, inp, out, li=li):
            flat = out.reshape(-1, out.shape[-1])
            top = flat.topk(2, dim=-1).indices
            for pos in range(top.shape[0]):
                for rank in range(2):
                    e = int(top[pos, rank])
                    key = f"L{li}.e{e}"
                    routes[key] = routes.get(key, 0) + 1
        hooks.append(router.register_forward_hook(hook))
    act = {}
    for li, block in enumerate(model.blocks):
        def mhook(mod, inp, out, li=li, tag="w1"):
            x = out.detach().float()
            act[f"L{li}.{tag}.frac_abs_lt_1e-3"] = float((x.abs() < 1e-3).float().mean())
            act[f"L{li}.{tag}.std"] = float(x.std())
        hooks.append(block.mlp.w1.register_forward_hook(lambda m, i, o, li=li: mhook(m, i, o, li, "w1")))
        hooks.append(block.mlp.w3.register_forward_hook(lambda m, i, o, li=li: mhook(m, i, o, li, "w3")))
    counts = {}
    for t in TEXTS:
        logits(model, t)
        counts[t] = len(t.encode())
    for h in hooks:
        h.remove()
    per_layer = {}
    for key, n in routes.items():
        layer, exp = key.split(".")
        per_layer.setdefault(layer, {})[exp] = n
    report["routing_top2_counts"] = per_layer
    report["activation_stats"] = act

    # ---- 4. weight spectra ---------------------------------------------------
    spectra = {}
    for name, p in model.named_parameters():
        if p.dim() != 2:
            continue
        s = torch.linalg.svdvals(p.detach().float())
        energy = (s ** 2).cumsum(0) / (s ** 2).sum()
        r90 = int((energy < 0.90).sum()) + 1
        r99 = int((energy < 0.99).sum()) + 1
        spectra[name] = {
            "shape": list(p.shape),
            "stable_rank": float((s ** 2).sum() / (s[0] ** 2)),
            "rank90": r90,
            "rank99": r99,
            "full_rank": int(min(p.shape)),
        }
    report["spectra"] = spectra

    # ---- 5. per-tensor quantization sensitivity ------------------------------
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sens = {}
    for name, p in model.named_parameters():
        if p.dim() < 1 or p.numel() < 64:
            continue
        w = p.detach().float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        wq = (w / scale).round().clamp(-127, 127) * scale
        sd_q = dict(sd)
        sd_q[name] = wq.to(sd[name].dtype)
        model.load_state_dict(sd_q, strict=True)
        ls = {t: logits(model, t) for t in TEXTS}
        sens[name] = {
            "kl": sum(kl(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
            "top1": sum(top1(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
            "numel": int(p.numel()),
        }
        model.load_state_dict(sd, strict=True)
    report["quant_int8_per_tensor"] = sens

    # global int8 baseline
    sd_q = dict(sd)
    for name, p in model.named_parameters():
        if p.dim() < 1 or p.numel() < 64:
            continue
        w = p.detach().float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        sd_q[name] = ((w / scale).round().clamp(-127, 127) * scale).to(sd[name].dtype)
    model.load_state_dict(sd_q, strict=True)
    ls = {t: logits(model, t) for t in TEXTS}
    report["quant_int8_all"] = {
        "kl": sum(kl(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
        "top1": sum(top1(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
    }
    model.load_state_dict(sd, strict=True)

    # ---- 6. low-rank truncation ---------------------------------------------
    lowrank = {}
    for frac in (0.5, 0.75):
        sd_lr = dict(sd)
        for name, p in model.named_parameters():
            if p.dim() != 2 or p.numel() < 4096:
                continue
            u, s, vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
            r = max(1, int(len(s) * frac))
            recon = (u[:, :r] * s[:r]) @ vh[:r]
            sd_lr[name] = recon.to(sd[name].dtype)
        model.load_state_dict(sd_lr, strict=True)
        ls = {t: logits(model, t) for t in TEXTS}
        lowrank[f"keep_{frac}"] = {
            "kl": sum(kl(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
            "top1": sum(top1(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
        }
        model.load_state_dict(sd, strict=True)
    report["lowrank_truncation"] = lowrank

    with open(os.path.join(RESULTS, "probe.json"), "w") as fh:
        json.dump(report, fh, indent=1)

    print("PARAMS", report["param_total"], budget)
    print("\nROUTING (top-2 selections per layer, 5 texts)")
    for layer in sorted(per_layer):
        row = per_layer[layer]
        tot = sum(row.values())
        print(f" {layer}: " + " ".join(f"{k}={v/tot:.2f}" for k, v in sorted(row.items())))
    print("\nACTIVATION")
    for k in sorted(act)[:16]:
        print(f" {k}: {act[k]:.4f}")
    print("\nSPECTRA (rank90/full, stable rank)")
    for name in ["emb.weight", "blocks.0.qkv.weight", "blocks.0.mlp.w1.weight", "pool.w1", "pool.w2", "slow.wq.weight"]:
        if name in spectra:
            s = spectra[name]
            print(f" {name:26s} {s['shape']} r90={s['rank90']}/{s['full_rank']} sr={s['stable_rank']:.1f}")
    print("\nQUANT int8 all:", report["quant_int8_all"])
    print("LOWRANK:", report["lowrank_truncation"])
    print("\nMOST SENSITIVE TENSORS")
    for name, v in sorted(sens.items(), key=lambda kv: -kv[1]["kl"])[:12]:
        print(f" {name:48s} kl={v['kl']:.6f} top1={v['top1']:.3f} n={v['numel']}")


if __name__ == "__main__":
    main()
