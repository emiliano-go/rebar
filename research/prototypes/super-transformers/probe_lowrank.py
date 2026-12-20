#!/usr/bin/env python3
"""Per-tensor low-rank sensitivity and routing-probability statistics.

CPU only. Writes results/probe_lowrank.json.
"""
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
    model, _ = load_arm(CKPT)
    model.eval()
    base = {t: logits(model, t) for t in TEXTS}
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    report = {}

    # routing probability mass and entropy per layer
    probs = {}
    hooks = []
    for li, router in enumerate(model.pool.routers):
        def hook(mod, inp, out, li=li):
            p = torch.softmax(out.detach().float(), -1).reshape(-1, out.shape[-1])
            probs.setdefault(li, []).append(p)
        hooks.append(router.register_forward_hook(hook))
    for t in TEXTS:
        logits(model, t)
    for h in hooks:
        h.remove()
    route_stats = {}
    for li, chunks in probs.items():
        p = torch.cat(chunks, 0)
        mean = p.mean(0)
        ent = -(p.clamp_min(1e-9).log() * p).sum(-1).mean()
        route_stats[f"L{li}"] = {
            "mean_prob": [round(float(v), 4) for v in mean],
            "entropy_nats": round(float(ent), 4),
            "max_prob_share": round(float(mean.max()), 4),
        }
    report["routing"] = route_stats

    # per-tensor low-rank sensitivity at rank = 50% of min(shape)
    sens = {}
    for name, p in model.named_parameters():
        if p.dim() != 2 or p.numel() < 4096:
            continue
        u, s, vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
        r = max(1, int(len(s) * 0.5))
        recon = (u[:, :r] * s[:r]) @ vh[:r]
        sd_lr = dict(sd)
        sd_lr[name] = recon.to(sd[name].dtype)
        model.load_state_dict(sd_lr, strict=True)
        ls = {t: logits(model, t) for t in TEXTS}
        sens[name] = {
            "kl": sum(kl(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
            "top1": sum(top1(base[t], ls[t]) for t in TEXTS) / len(TEXTS),
            "rank_half": r,
            "full_rank": int(min(p.shape)),
            "numel": int(p.numel()),
        }
        model.load_state_dict(sd, strict=True)
    report["lowrank_per_tensor"] = sens

    with open(os.path.join(RESULTS, "probe_lowrank.json"), "w") as fh:
        json.dump(report, fh, indent=1)

    print("ROUTING PROBS")
    for li in sorted(route_stats):
        r = route_stats[li]
        print(f" {li}: probs={r['mean_prob']} H={r['entropy_nats']:.3f} max={r['max_prob_share']}")
    print("\nLOW-RANK (rank = 50%) MOST DAMAGING")
    for name, v in sorted(sens.items(), key=lambda kv: -kv[1]["kl"])[:12]:
        print(f" {name:46s} kl={v['kl']:.5f} top1={v['top1']:.3f} r={v['rank_half']}/{v['full_rank']}")
    print("\nLOW-RANK MOST BENIGN (largest tensors)")
    for name, v in sorted(sens.items(), key=lambda kv: kv[1]["kl"])[:10]:
        print(f" {name:46s} kl={v['kl']:.5f} top1={v['top1']:.3f} r={v['rank_half']}/{v['full_rank']}")


if __name__ == "__main__":
    main()
