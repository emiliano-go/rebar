#!/usr/bin/env python3
"""Dormant-capacity probe: does the expert pool route differently on
memory-style inputs than on ordinary text?

If the 790k-param pool is redundant on ordinary text (super-transformers
measured expert-off KL 0.001-0.017) but routes broadly on memory-style
inputs, it is free memory capacity. If it stays collapsed, the capacity is
not usable without training.

CPU only, no training, no product code. Writes dormant-probe.json.
"""
import json
import math
import os
import sys
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(MAIN, "model"))
from loader import load_arm  # noqa: E402

CKPT = os.path.join(MAIN, "models/rebar-intent-v3d.pt")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/dormant-probe.json")

ORDINARY = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly",
    "please translate this sentence into spanish and send it to maria",
    "list the files in the current directory and show their sizes",
]
MEMORY = [
    "User: I bought a red bike in May 2023. User: I sold the blue bike in June. User: How many bikes do I have now?",
    "Session 1: my project lead was Ana. Session 2: Ana left and Bo became the lead. Question: who leads my project now?",
    "I ran 5 km on Monday, 7 km on Wednesday and 3 km on Friday. How many km did I run in total this week?",
    "My old phone was an iPhone 11. I upgraded to an iPhone 13 Pro in April. Which phone do I use now?",
    "In January I weighed 82 kg, in March 79 kg, in June 76 kg. How much weight did I lose from January to June?",
]


def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def route_counts(model, texts):
    counts = {}
    hooks = []
    for li, router in enumerate(model.pool.routers):
        def hook(mod, inp, out, li=li):
            flat = out.reshape(-1, out.shape[-1])
            top = flat.topk(2, dim=-1).indices
            for pos in range(top.shape[0]):
                for rank in range(2):
                    e = int(top[pos, rank])
                    counts[f"L{li}.e{e}"] = counts.get(f"L{li}.e{e}", 0) + 1
        hooks.append(router.register_forward_hook(hook))
    with torch.no_grad():
        for t in texts:
            model(ids_of(t))
    for h in hooks:
        h.remove()
    return counts


def entropy(counts, layer):
    xs = [v for k, v in counts.items() if k.startswith(layer + ".")]
    tot = sum(xs)
    if not tot:
        return 0.0
    return -sum((x / tot) * math.log((x / tot) + 1e-12) for x in xs)


def main():
    model, _ = load_arm(CKPT)
    model.eval()
    ordinary = route_counts(model, ORDINARY)
    memory = route_counts(model, MEMORY)
    out = {"ordinary": {}, "memory": {}}
    for layer in [f"L{i}" for i in range(len(model.pool.routers))]:
        out["ordinary"][layer] = round(entropy(ordinary, layer), 4)
        out["memory"][layer] = round(entropy(memory, layer), 4)
    out["ordinary_counts"] = ordinary
    out["memory_counts"] = memory
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("ordinary", "memory")}, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
