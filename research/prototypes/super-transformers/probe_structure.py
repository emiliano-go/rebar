#!/usr/bin/env python3
"""Per-layer positional demand and FFN intrinsic dimensionality on the shipped arm.

A) For each block, replace its RoPE with identity and measure KL against the
   intact model. Layers with near-zero KL do not need rotary position.
B) Collect the SwiGLU product entering each FFN down-projection, PCA per layer,
   and report the smallest k whose reconstruction reaches cosine 0.99.

CPU only. Writes results/probe_structure.json.
"""
import json
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
DOCS = [
    "docs/architecture/model.md",
    "docs/architecture/decoder.md",
    "README.md",
    "core_py/routing.py",
]


class NoRoPE(nn.Module):
    def forward(self, x, pos=None):
        return x


def load_texts(n_docs=4, limit=900):
    texts = []
    for d in DOCS[:n_docs]:
        try:
            with open(os.path.join(WT, d)) as fh:
                texts.append(fh.read()[:limit])
        except OSError:
            pass
    texts.append("add milk to my shopping list and remind me at 3pm")
    texts.append("the quick brown fox jumps over the lazy dog")
    return texts


def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def forward(model, text):
    with torch.no_grad():
        out = model(ids_of(text))
    return (out[0] if isinstance(out, tuple) else out)[0].float()


def kl(p, q):
    lp = torch.log_softmax(p, -1)
    lq = torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    texts = load_texts()
    base = {t: forward(model, t) for t in texts}
    report = {}

    # ---- A. per-layer RoPE demand ------------------------------------------
    rope = {}
    for li, blk in enumerate(model.blocks):
        orig = blk.rope
        blk.rope = NoRoPE()
        ls = {t: forward(model, t) for t in texts}
        rope[f"L{li}"] = sum(kl(base[t], ls[t]) for t in texts) / len(texts)
        blk.rope = orig
        print(f"L{li} rope-off KL={rope[f'L{li}']:.5f}")
    report["rope_off_kl"] = rope

    # ---- B. FFN intrinsic dimensionality ------------------------------------
    acts = {}
    hooks = []
    for li, blk in enumerate(model.blocks):
        def hook(mod, inp, out, li=li):
            acts.setdefault(li, []).append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]))
        hooks.append(blk.mlp.w2.register_forward_hook(hook))
    for t in texts:
        forward(model, t)
    for h in hooks:
        h.remove()
    dims = {}
    for li in sorted(acts):
        x = torch.cat(acts[li], 0)
        x = x - x.mean(0, keepdim=True)
        _, s, vh = torch.linalg.svd(x, full_matrices=False)
        var = (s ** 2) / (s ** 2).sum()
        # smallest k whose cumulative variance reaches 0.99 (variance == cosine
        # for centred data with unit-norm directions)
        k99 = int((var.cumsum(0) < 0.99).sum()) + 1
        k90 = int((var.cumsum(0) < 0.90).sum()) + 1
        dims[f"L{li}"] = {"k90": k90, "k99": k99, "width": int(x.shape[1]),
                         "top1_share": round(float(var[0]), 4)}
        print(f"L{li} ffn width={x.shape[1]} k90={k90} k99={k99} top1={var[0]:.3f}")
    report["ffn_intrinsic"] = dims

    with open(os.path.join(RESULTS, "probe_structure.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
