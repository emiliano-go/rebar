"""Where the 6.5 ms of a one-byte call actually goes.

An 8.5 M-parameter model doing one byte of work on a card that does 20 TFLOP/s
runs at about 2 GFLOP/s, so the call cannot be arithmetic. This measures which
of the three it is, because each has a different fix:

  - CPU dispatch: the wall time of launching without waiting, against the device
    time the profiler attributes to kernels. If launch dominates, the fix is to
    stop launching (a graph), not to compute less.
  - device time: the kernels themselves. If this dominates, the fix is different.
  - shape: the same call at 1, 4, 16 and 128 bytes, so the reader can see the
    fixed cost that a per-call price implies.

Also measures the cheap levers before any of them is written up: a CUDA graph of
the same forward (the dispatch-free floor) and bf16 (half the bytes moved, same
answer or not).

Usage:
    python step_cost.py --ckpt /data/ornith-byte/runs/qa_mb4.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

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
    ap.add_argument("--n", type=int, default=20, help="launches per split test")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    model, ck = load_arm(a.ckpt)
    rows.append({"stage": "setup", "ckpt": os.path.basename(a.ckpt),
                 "params": sum(p.numel() for p in model.parameters()),
                 "multi_byte": int(ck.get("multi_byte", 1))})

    # 1. cost against length: is the price per call or per byte
    shapes = {}
    for T in (1, 4, 16, 64, 128):
        ids = torch.full((1, T), 65, dtype=torch.long, device=DEV)
        cpu = ids.cpu().pin_memory()
        with torch.no_grad():
            ms = bench(lambda: model(ids, ids_cpu=cpu, persistent_index=None))
        shapes[T] = round(ms, 3)
        rows.append({"stage": "shape", "T": T, "ms": round(ms, 3)})

    # 2. dispatch against device, at T=1
    ids = torch.full((1, 1), 65, dtype=torch.long, device=DEV)
    cpu = ids.cpu().pin_memory()

    def launch_many(n: int) -> None:
        with torch.no_grad():
            for _ in range(n):
                model(ids, ids_cpu=cpu, persistent_index=None)

    launch_many(3)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    launch_many(a.n)
    t_wall = (time.perf_counter() - t0) * 1000 / a.n
    torch.cuda.synchronize()

    dev_ms = None
    try:
        from torch.profiler import ProfilerActivity, profile
        with torch.no_grad():
            with profile(activities=[ProfilerActivity.CPU,
                                     ProfilerActivity.CUDA]) as prof:
                launch_many(10)
            torch.cuda.synchronize()
        tot = 0.0
        kernels = 0
        top = []
        for e in prof.key_averages():
            if e.self_device_time_total > 0:
                kernels += e.count
                tot += e.self_device_time_total
                top.append((e.self_device_time_total, e.count, e.key[:60]))
        dev_ms = tot / 10 / 1000
        top.sort(reverse=True)
        rows.append({"stage": "split", "kernels_per_call": round(kernels / 10, 1),
                     "device_ms_per_call": round(dev_ms, 3),
                     "wall_ms_per_call": round(t_wall, 3),
                     "dispatch_share": round(1 - dev_ms / t_wall, 3)})
        for us, cnt, key in top[:12]:
            rows.append({"stage": "kernel", "per_call": round(cnt / 10, 1),
                         "us_per_call": round(us / 10, 1), "name": key})
    except Exception as exc:                     # noqa: BLE001
        rows.append({"stage": "split", "error": f"{type(exc).__name__}: "
                     f"{exc}"[:200], "wall_ms_per_call": round(t_wall, 3)})

    # 3. the dispatch-free floor: the same call under a graph
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                with torch.no_grad():
                    model(ids, ids_cpu=cpu, persistent_index=None)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                out = model(ids, ids_cpu=cpu, persistent_index=None)
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        gms = bench(lambda: g.replay())
        rows.append({"stage": "graph", "T": 1, "ms": round(gms, 3),
                     "speedup_vs_eager": round(shapes[1] / gms, 2)})
    except Exception as exc:                     # noqa: BLE001
        rows.append({"stage": "graph", "error": f"{type(exc).__name__}: "
                     f"{exc}"[:200]})

    # 4. bf16: same answer?
    try:
        with torch.no_grad():
            ref = X.forward(model, torch.full((1, 96), 65, dtype=torch.long,
                                              device=DEV))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                half = model(torch.full((1, 96), 65, dtype=torch.long,
                                        device=DEV),
                             ids_cpu=torch.full((1, 96), 65, dtype=torch.long),
                             persistent_index=None)[0]
            same = int((ref.argmax(-1) == half.float().argmax(-1)).sum().item())
            ids96 = torch.full((1, 96), 65, dtype=torch.long, device=DEV)
            cpu96 = ids96.cpu().pin_memory()
            full_ms = bench(lambda: model(ids96, ids_cpu=cpu96,
                                          persistent_index=None))

            def half_call():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(ids96, ids_cpu=cpu96, persistent_index=None)
            half_ms = bench(half_call)
        rows.append({"stage": "bf16", "T": 96,
                     "argmax_agree": same, "of": 96,
                     "fp32_ms": round(full_ms, 3),
                     "bf16_ms": round(half_ms, 3),
                     "speedup": round(full_ms / half_ms, 2)})
    except Exception as exc:                     # noqa: BLE001
        rows.append({"stage": "bf16", "error": f"{type(exc).__name__}: "
                     f"{exc}"[:200]})

    for r in rows:
        print(json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
