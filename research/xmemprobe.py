"""How much VRAM does one 2,048-position sample cost?

Batch is the only knob that keeps the big-context arm inside 8 GB, and the
existing 144 MiB-per-sample figure was measured at 192 positions. This walks
the batch size up until it stops fitting, at the same shape xctx uses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xctx import build, forward, answer_loss, PAD  # noqa: E402

SEQ = 2048
FREE = torch.cuda.get_device_properties(0).total_memory / 2**20
print(f"card {FREE:.0f} MiB", flush=True)

for win_kv in (128, 1024):
    for bs in (1, 2, 3, 4):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = build(128, win_kv=win_kv)
            model.train()
            ids = torch.full((bs, SEQ), PAD, dtype=torch.long, device="cuda")
            ids[:, :1000] = torch.randint(2, 250, (bs, 1000), device="cuda")
            mask = torch.zeros((bs, SEQ), dtype=torch.bool, device="cuda")
            mask[:, 1900:1908] = True
            lg = forward(model, ids)
            loss = answer_loss(lg, ids, mask) * 0.0 + 1.0
            loss.backward()
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(f"win_kv {win_kv:4d} bs {bs} peak {peak:7.0f} MiB "
                  f"per_sample {peak / bs:6.0f}", flush=True)
            del model, ids, mask, lg, loss
        except torch.cuda.OutOfMemoryError:
            print(f"win_kv {win_kv:4d} bs {bs} OOM", flush=True)
            torch.cuda.empty_cache()
            break
