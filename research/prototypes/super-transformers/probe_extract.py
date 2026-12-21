#!/usr/bin/env python3
"""Extractive headroom probe on the shipped arm.

Question: when a target byte is literally copied from the user's text, does the
arm's attention already point at the source byte? If yes, an extractive-first
output space (span pointer + tiny template grammar) is a small architectural
step; if no, it must be learned.

Method: run short intent rows (total prompt <= 64 bytes so one tile, no carried
keys), patch SDPA to record attention probabilities, align target bytes to the
user text by greedy longest match, and for every copied target byte measure the
attention mass on its source position per layer/head plus the rank of the
source among visible keys.

CPU only. Writes results/probe_extract.json.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
INTENT = "/data/ornith-byte/intent/val.jsonl"
EOT = 256
MAXLEN = 64


def align(text, target):
    """For each target byte index, the source text index or -1 (greedy longest)."""
    t = text.lower()
    g = target.lower()
    out = [-1] * len(g)
    i = 0
    while i < len(g):
        best, best_j = 0, -1
        for L in range(min(24, len(g) - i), 1, -1):
            j = t.find(g[i:i + L])
            if j >= 0:
                best, best_j = L, j
                break
        if best:
            for d in range(best):
                out[i + d] = best_j + d
            i += best
        else:
            i += 1
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    rows = []
    with open(INTENT) as fh:
        for line in fh:
            r = json.loads(line)
            prompt = bytes([EOT % 256, EOT // 256]) + r["text"].encode() + b"\ntool> "
            if len(prompt) + len(r["target"]) + 1 <= MAXLEN and len(r["text"]) > 6:
                rows.append((prompt, r["target"]))
            if len(rows) >= 120:
                break

    store = []
    orig = F.scaled_dot_product_attention

    def wrapped(q, k, v, attn_mask=None, **kw):
        scale = 1.0 / (q.shape[-1] ** 0.5)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if attn_mask is not None:
            mask = attn_mask if attn_mask.dtype == torch.bool else attn_mask > 0
            scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, -1)
        store.append(probs.detach())
        return torch.matmul(probs, v)

    F.scaled_dot_product_attention = wrapped
    try:
        masses = {}
        ranks = {}
        n_copied = 0
        for prompt, target in rows:
            ids = prompt + target.encode() + b"\n"
            if len(ids) > MAXLEN:
                continue
            align_map = align(prompt.decode("latin-1"), target)
            store.clear()
            with torch.no_grad():
                model(torch.tensor([[b for b in ids]]))
            T = len(ids)
            for li, probs in enumerate(store):
                p = probs[0]  # (H, T, K)
                K = p.shape[-1]
                for i_t, src in enumerate(align_map):
                    if src < 0:
                        continue
                    pos = len(prompt) + i_t  # query position in the sequence
                    key = 4 + src  # 4 sinks, no carried keys in a single tile
                    if key >= K or pos >= T:
                        continue
                    row = p[:, pos, :]  # (H, K)
                    mass = row[:, key]
                    rank = (row > mass[:, None]).sum(-1)  # rank per head
                    for h in range(row.shape[0]):
                        masses.setdefault((li, h), []).append(float(mass[h]))
                        ranks.setdefault((li, h), []).append(int(rank[h]))
                    n_copied += 1
    finally:
        F.scaled_dot_product_attention = orig

    vis = MAXLEN
    report = {"rows": len(rows), "copied_byte_positions": n_copied,
              "chance_mass": 1.0 / vis}
    per_layer = {}
    for li in range(8):
        heads = [masses.get((li, h), []) for h in range(4)]
        mean_mass = [sum(x) / max(1, len(x)) for x in heads]
        mean_rank = [sum(ranks.get((li, h), [0])) / max(1, len(ranks.get((li, h), [1])) ) for h in range(4)]
        per_layer[f"L{li}"] = {"mass": [round(v, 4) for v in mean_mass],
                              "rank": [round(v, 2) for v in mean_rank]}
        print(f"L{li} source-attention mass per head {[round(v,3) for v in mean_mass]} "
              f"rank {[round(v,1) for v in mean_rank]}")
    report["per_layer"] = per_layer
    with open(os.path.join(RESULTS, "probe_extract.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"chance mass {1/vis:.4f}; copied positions {n_copied}")


if __name__ == "__main__":
    main()
