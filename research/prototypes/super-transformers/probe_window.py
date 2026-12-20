#!/usr/bin/env python3
"""Attention-window ablation and expert ablation on the shipped arm.

For each window size, override every block's window (the mask cache is keyed by
it, so masks rebuild) and measure cross-entropy on held-out text plus KL
against the shipped-window distribution. Also measures the effect of disabling
one expert at one layer.

CPU only. Writes results/probe_window.json.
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


DOCS = ["docs/architecture/model.md", "docs/architecture/decoder.md"]
WTROOT = WT
for _d in DOCS:
    try:
        with open(os.path.join(WTROOT, _d)) as _fh:
            TEXTS.append(_fh.read()[:800])
    except OSError:
        pass


def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def forward(model, text):
    with torch.no_grad():
        out = model(ids_of(text))
    return (out[0] if isinstance(out, tuple) else out)[0].float()


def ce(logits, ids):
    lp = torch.log_softmax(logits[:-1], -1)
    return float(-lp.gather(-1, ids[1:, None]).mean())


def kl(p, q):
    lp = torch.log_softmax(p, -1)
    lq = torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    base = {t: forward(model, t) for t in TEXTS}
    base_ce = sum(ce(base[t], ids_of(t)[0]) for t in TEXTS) / len(TEXTS)
    report = {"base_ce": base_ce, "windows": {}}
    windows = [4, 8, 16, 32, 64, 128, 192, 256, 512]
    for w in windows:
        for blk in model.blocks:
            blk.window = w
        ls = {t: forward(model, t) for t in TEXTS}
        c = sum(ce(ls[t], ids_of(t)[0]) for t in TEXTS) / len(TEXTS)
        k = sum(kl(base[t], ls[t]) for t in TEXTS) / len(TEXTS)
        report["windows"][str(w)] = {"ce": c, "kl": k}
        print(f"window {w:4d}: ce={c:.4f} kl={k:.4f}")
    for blk in model.blocks:
        blk.window = 128

    # expert ablation: force one expert off at one layer via router bias
    report["expert_ablation"] = {}
    for li, router in enumerate(model.pool.routers):
        orig = router.weight.detach().clone()
        for e in range(4):
            with torch.no_grad():
                router.weight[e] = -1e3
            ls = {t: forward(model, t) for t in TEXTS}
            k = sum(kl(base[t], ls[t]) for t in TEXTS) / len(TEXTS)
            c = sum(ce(ls[t], ids_of(t)[0]) for t in TEXTS) / len(TEXTS)
            report["expert_ablation"][f"L{li}.e{e}"] = {"kl": k, "ce": c}
            with torch.no_grad():
                router.weight.copy_(orig)
        row = [report["expert_ablation"][f"L{li}.e{e}"]["kl"] for e in range(4)]
        print(f"L{li} expert-off KL: " + " ".join(f"e{e}={v:.3f}" for e, v in enumerate(row)))

    with open(os.path.join(RESULTS, "probe_window.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
