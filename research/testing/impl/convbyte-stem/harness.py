"""Shared corpus / eval / timing helpers for the ConvByte-Stem ablation.

Everything is CPU-only and single-threaded: on this host torch's default
16-thread pool makes a 3M-parameter forward ~100x slower than one thread,
so every entry point pins the thread count before touching the model.

The checkpoint is NOT in this worktree (models/ is untracked); REBAR_CKPT
selects it, defaulting to the shipped arm in the primary checkout.
"""
from __future__ import annotations

import glob
import hashlib
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CKPT = os.environ.get(
    "REBAR_CKPT",
    "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt")


def pin_cpu():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)


def load():
    sys.path.insert(0, os.path.join(REPO, "model"))
    from loader import load_arm
    return load_arm(CKPT)


# ---------------------------------------------------------------------------
# corpus: local text, split by file so held-out documents never leak
# ---------------------------------------------------------------------------

def _files():
    pats = ["docs/**/*.md", "model/*.py", "training/*.py", "core_py/*.py"]
    out = []
    for p in pats:
        out += glob.glob(os.path.join(REPO, p), recursive=True)
    return sorted(set(out))


def corpus(max_train=4_000_000, max_val=500_000):
    """Return (train_bytes, val_bytes) as bytearrays.

    A file goes to val when the first byte of sha256(path) is < 26 (~10%);
    every file is assigned to exactly one side, so a val document is never
    also trained on.
    """
    train, val = bytearray(), bytearray()
    for path in _files():
        h = hashlib.sha256(os.fsencode(os.path.relpath(path, REPO))).digest()[0]
        side = val if h < 26 else train
        cap = max_val if side is val else max_train
        if len(side) >= cap:
            continue
        with open(path, "rb") as f:
            raw = f.read(cap - len(side))
        side += raw
        side += b"\n"
    return bytes(train), bytes(val)


def batch(data: bytes, B: int, T: int, gen: torch.Generator):
    """Random windows: (B, T) ids."""
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    rows = [data[int(i): int(i) + T] for i in ix]
    return torch.tensor([list(r) for r in rows], dtype=torch.long)


def ce_loss(logits, ids):
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))


def val_windows(val: bytes, T: int, n: int):
    """Fixed non-overlapping windows, so every arm scores the same bytes."""
    rows = []
    for i in range(n):
        start = i * T
        if start + T > len(val):
            break
        rows.append(list(val[start:start + T]))
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def eval_ce(model, windows, B: int = 4):
    """Mean next-byte CE over fixed windows (model in eval mode).

    windows is (n, T); rows are independent sequences, so batching them does
    not change any row's score (attention is causal within a row).
    """
    was = model.training
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, windows.shape[0], B):
        ids = windows[i:i + B]
        logits, _ = model(ids)
        tot += float(ce_loss(logits, ids)) * (ids.shape[1] - 1)
        n += ids.shape[1] - 1
    model.train(was)
    return tot / n


def ppl(ce: float) -> float:
    return float(torch.exp(torch.tensor(ce)))


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------

def timed(fn, repeats=5, warmup=1):
    """Median CPU seconds over `repeats` runs after warmup.

    process_time, not perf_counter: the benchmark runs single-threaded, so CPU
    time removes scheduler noise and gives the same number under load.
    """
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.process_time()
        fn()
        ts.append(time.process_time() - t0)
    ts.sort()
    return ts[len(ts) // 2]
