#!/usr/bin/env python3
"""Needle-recall headroom of the shipped arm: does exact access to a far needle
change the prediction at the query?

Same 400-byte prompt in three conditions, differing only in where the needle
sits (or whether it exists):
  local   needle 60 bytes before the query (inside the 128-byte window)
  far     needle 300 bytes before the query (only reachable through the carry
          summaries)
  absent  needle replaced by filler of the same length

Reported: mean next-byte cross entropy on the needle continuation at the query,
and the attention mass the last block puts on the needle span.  A large
local-vs-far gap is the headroom a better carry could recover; a flat curve
kills the carry-capacity line at this arm.
"""
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
FILLER_SRC = "tool_system/README.md"
REC = []


def sdpa_probe(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, enable_gqa=False):
    REC.append((q.detach(), k.detach(), v.detach(), attn_mask))
    s = q @ k.transpose(-2, -1) * (scale if scale is not None else 1.0 / math.sqrt(q.size(-1)))
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else s + attn_mask
    a = torch.softmax(s, dim=-1)
    return a @ v


def filler(n):
    p = os.path.join(WT, FILLER_SRC)
    raw = open(p, "rb").read() if os.path.exists(p) else b"the quick brown fox jumps over the lazy dog. "
    out = (raw * (n // max(1, len(raw)) + 1))[:n]
    return out


def build(needle, pos, total, query):
    pre = filler(pos)
    mid_len = total - pos - len(needle) - len(query)
    mid = filler(mid_len)
    return pre + needle + mid + query


def ce_and_mass(model, prompt, target, needle_span):
    ids = torch.tensor([[b for b in prompt]])
    REC.clear()
    with torch.no_grad():
        out = model(ids)
        logits = (out[0] if isinstance(out, tuple) else out).float()
    start = len(prompt) - len(target)
    lp = torch.log_softmax(logits[0, start - 1:start - 1 + len(target)], -1)
    tgt = torch.tensor(list(target))
    ce = float(-lp.gather(1, tgt[:, None]).mean())
    # attention mass on the needle span at the last query position, last block
    mass = 0.0
    if REC:
        q, k, v, mask = REC[-1]
        s = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(q.size(-1)))
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        a = torch.softmax(s, dim=-1)[0, :, -1]          # (H, K)
        # keys are [sinks][carried][tile]; for a one-tile prompt carried=0
        qlen = q.shape[2]
        tile_start = len(prompt) - qlen
        carried = k.shape[2] - qlen - 4
        idx = torch.arange(k.shape[2]) - (max(0, carried) + 4)
        lo, hi = needle_span[0] - tile_start, needle_span[1] - tile_start
        in_span = (idx >= lo) & (idx < hi)
        mass = float(a[:, in_span].sum(-1).mean()) if in_span.any() else 0.0
    return ce, mass


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    torch.nn.functional.scaled_dot_product_attention = sdpa_probe
    total, qpos = 400, 360
    out = {}
    for name, prefix in [("marker", b"X7Q4Z"), ("phrase", b"the passphrase is ")]:
        target = b"K2M" if name == "marker" else b"7Q4Z"
        needle = prefix + target + b". "
        query = b"\n" + prefix
        for cond, pos in [("local", qpos - len(query) - 70), ("far", 40), ("absent", 40)]:
            nd = needle if cond != "absent" else filler(len(needle))
            prompt = build(nd, pos, total, query)
            # query sits at the end; target follows it
            ce, mass = ce_and_mass(model, prompt, target, (pos, pos + len(nd)))
            out[f"{name}/{cond}"] = {"ce": ce, "needle_mass_last_block": mass}
            print(f"{name:6s} {cond:6s} CE={ce:.3f}  needle_mass={mass:.4f}")
    with open(os.path.join(RESULTS, "needle_headroom.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
