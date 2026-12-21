"""Forward cost of k new bytes in one call vs k one-byte decode calls.

This decides BlockDiffuse's speed claim.  MBP's 2-byte head lost because one
forward over 2 tokens cost 1.95x a forward over 1 token.  BlockDiffuse
amortizes over a block, so the question is whether a k-position forward is
far cheaper than k single-position forwards.

Both sides run the same decode path (organ/kvcache.SlowStepper, the stepper
that carries this checkpoint's slow path / bank / z), from the same prefilled
prefix state, restored before every rep, so the only difference is k positions
per call versus one.

    TMPDIR=/data/agent-work/tmp <repo>/.venv/bin/python bench_forward_cost.py

CPU only, one torch thread (load-robust: the MBP report's pool rows show what
an oversubscribed host does to the n == 1 path).
"""
import copy
import glob
import json
import os
import sys
import time

import torch

ROOT = "/home/eclipse/Documents/GitHub/rebar"
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
MODEL_DIR = os.path.join(WORKTREE, "model")
ORGAN_DIR = os.path.join(WORKTREE, "organ")
CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TEXT_DIR = os.path.join(WORKTREE, "research", "prototypes",
                        "super-transformers", "data", "text")

sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, ORGAN_DIR)
from loader import load_arm  # noqa: E402
from kvcache import SlowStepper  # noqa: E402

PREFIX = 128
BLOCKS = (1, 2, 4, 8, 16, 32, 64)
REPS = 5
ROUNDS = 3


def prompt_bytes(n):
    parts, got = [], 0
    for f in sorted(glob.glob(os.path.join(TEXT_DIR, "*.txt"))):
        raw = open(f, "rb").read()
        parts.append(raw)
        got += len(raw)
        if got >= n:
            break
    buf = bytearray(b"".join(parts)[:n])
    return torch.tensor(buf, dtype=torch.long)[None]


def snapshot(s):
    """Everything a stepper call mutates, so a pass can be replayed."""
    return {
        "t": s.t, "k0": s.k0,
        "k": [None if x is None else x.clone() for x in s.k],
        "v": [None if x is None else x.clone() for x in s.v],
        "bank": None if getattr(s, "bank", None) is None else s.bank.clone(),
        "mems": copy.deepcopy(getattr(s, "mems", None)),
        "read_vec": None if getattr(s, "read_vec", None) is None
        else s.read_vec.clone(),
        "tile_sums": copy.deepcopy(getattr(s, "tile_sums", None)),
        "tile_x": copy.deepcopy(getattr(s, "tile_x", None)),
        "tile_n": getattr(s, "tile_n", 0),
    }


def restore(s, snap):
    s.t, s.k0 = snap["t"], snap["k0"]
    s.k = [None if x is None else x.clone() for x in snap["k"]]
    s.v = [None if x is None else x.clone() for x in snap["v"]]
    if hasattr(s, "bank"):
        s.bank = None if snap["bank"] is None else snap["bank"].clone()
        s.mems = copy.deepcopy(snap["mems"])
        s.read_vec = (None if snap["read_vec"] is None
                      else snap["read_vec"].clone())
        s.tile_sums = copy.deepcopy(snap["tile_sums"])
        s.tile_x = copy.deepcopy(snap["tile_x"])
        s.tile_n = snap["tile_n"]


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def main():
    torch.set_num_threads(1)
    os.makedirs(RESULTS, exist_ok=True)
    model, _ck = load_arm(CKPT)
    s = SlowStepper(model)
    data = prompt_bytes(PREFIX + max(BLOCKS) + 8)
    s.chunk(data[:, :PREFIX])
    base = snapshot(s)

    # parity: one k-byte call vs k one-byte calls, same start state
    parity = {}
    for k in (2, 8, 16):
        restore(s, base)
        one = s.byte(data[:, PREFIX:PREFIX + k]).clone()
        restore(s, base)
        outs = [s.byte(data[:, PREFIX + i:PREFIX + i + 1]).clone()
                for i in range(k)]
        many = torch.cat(outs, dim=1)
        parity[k] = (one - many).abs().max().item()
        print(f"parity k={k:>2}: max|dlogit| one-call vs k calls = "
              f"{parity[k]:.3e}")

    for _ in range(2):  # warm up both paths
        restore(s, base)
        s.byte(data[:, PREFIX:PREFIX + 16])
        restore(s, base)
        for i in range(2):
            s.byte(data[:, PREFIX + i:PREFIX + i + 1])

    rows = []
    for k in BLOCKS:
        ids = data[:, PREFIX:PREFIX + k]
        rounds = []
        for _ in range(ROUNDS):
            one_ms, ar_ms = [], []
            for _ in range(REPS):
                restore(s, base)
                t0 = time.perf_counter()
                s.byte(ids)
                one_ms.append(time.perf_counter() - t0)
                restore(s, base)
                t0 = time.perf_counter()
                for i in range(k):
                    s.byte(data[:, PREFIX + i:PREFIX + i + 1])
                ar_ms.append(time.perf_counter() - t0)
            rounds.append({"one_ms": median(one_ms) * 1e3,
                           "ar_ms": median(ar_ms) * 1e3})
        rows.append({"k": k, "rounds": rounds,
                     "one_call_ms": median([r["one_ms"] for r in rounds]),
                     "k_calls_ms": median([r["ar_ms"] for r in rounds]),
                     "ar_over_one_min": min(r["ar_ms"] / r["one_ms"]
                                            for r in rounds),
                     "ar_over_one_max": max(r["ar_ms"] / r["one_ms"]
                                            for r in rounds)})
    c1 = rows[0]["one_call_ms"]
    for r in rows:
        r["cost_over_cost1"] = r["one_call_ms"] / c1
    print(f"\n{'k':>3} {'one call ms':>12} {'k calls ms':>12} "
          f"{'k x cost1 / cost(k)':>20} {'range over rounds':>18}")
    for r in rows:
        print(f"{r['k']:>3} {r['one_call_ms']:>12.3f} {r['k_calls_ms']:>12.3f} "
              f"{r['k_calls_ms'] / r['one_call_ms']:>20.2f} "
              f"{r['ar_over_one_min']:>8.2f}-{r['ar_over_one_max']:.2f}")
    print(f"\ncost(k)/cost(1), cost(1) = {c1:.3f} ms:")
    for r in rows:
        print(f"  k={r['k']:>2}: {r['cost_over_cost1']:>5.2f}x   "
              f"one call {r['one_call_ms'] / r['k']:.3f} ms/byte   "
              f"k calls {r['k_calls_ms'] / r['k']:.3f} ms/byte")
    load = open("/proc/loadavg").read().split()[0]
    json.dump({"prefix": PREFIX, "reps": REPS, "rounds": ROUNDS,
               "threads": 1, "loadavg_1m": load,
               "parity_max_dlogit": parity, "rows": rows},
              open(os.path.join(RESULTS, "forward_cost.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
