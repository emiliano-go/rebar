"""Can the step be fused into fewer than 1077 kernels?

step_cost.py measures 1,077 kernel launches for one byte, 66 % of the call spent
dispatching and the remaining 2.07 ms almost entirely launch latency at 1.9 us a
launch. Precision is not the lever (bf16 measured 0.84x, slower) because there is
nothing to compute faster. Fusion is: fewer launches, at the same shapes.

This probe is deliberately cheap and decides one thing: whether compiling the
step moves the number enough to be worth wrapping the stateful call, which is
real plumbing (16 KV tensors in, 16 out). It compiles the stateless forward at a
fixed length, checks the bytes still match eager, and reports the time. If that
is a small win, the wrap is not worth writing and the honest answer is that a
8.5 M-parameter model cannot be served faster one byte at a time without surgery
on the block.

Usage:
    python compile_probe.py --ckpt /data/ornith-byte/runs/qa_mb4.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtalk as X                      # noqa: E402
from xtalk_serve import load_arm        # noqa: E402

DEV = "cuda"


def bench(fn, reps: int = 5) -> float:
    for _ in range(2):
        fn()
    best = None
    for _ in range(reps):
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1)
        best = ms if best is None else min(best, ms)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    model, ck = load_arm(a.ckpt)
    ids = torch.full((1, a.T), 65, dtype=torch.long, device=DEV)
    cpu = ids.cpu()

    with torch.no_grad():
        ref = model(ids, ids_cpu=cpu, persistent_index=None)[0]
        eager = bench(lambda: model(ids, ids_cpu=cpu, persistent_index=None))

    for mode in ("default", "reduce-overhead"):
        try:
            cm = torch.compile(model, mode=mode, dynamic=False)
            with torch.no_grad():
                got = cm(ids, ids_cpu=cpu, persistent_index=None)[0]
                torch.cuda.synchronize()
                ms = bench(lambda: cm(ids, ids_cpu=cpu, persistent_index=None),
                           reps=3)
            agree = int((ref.argmax(-1) == got.float().argmax(-1)).sum().item())
            rows.append({"stage": "compile", "mode": mode, "T": a.T,
                         "ms": round(ms, 3),
                         "eager_ms": round(eager, 3),
                         "speedup": round(eager / ms, 2),
                         "argmax_agree": agree, "of": a.T})
        except Exception as exc:                 # noqa: BLE001
            rows.append({"stage": "compile", "mode": mode,
                         "error": f"{type(exc).__name__}: {exc}"[:200],
                         "eager_ms": round(eager, 3)})
        print(json.dumps(rows[-1]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
