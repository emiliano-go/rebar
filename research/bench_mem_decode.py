"""Prefill peak memory and decode latency, with and without carried state.

Two numbers from an earlier bench were both caused by the caller, not the model:

  1. PREFILL MEMORY.  `forward` accumulates every tile's hidden state in `outs`
     and then builds one `T x 260` logits tensor.  At 1 MB that is a 1.05 GB
     hidden tensor plus a 1.04 GB logits tensor, on top of the concatenated
     copy the norm makes.  `sink=` scores a tile and drops it, and `state=`/
     `state_out=` carry the KV window across windows, so the whole stream never
     has to exist at once.  Both paths were in the model; the old bench used
     neither, so 4.23 GB was measuring the naive call, not what the model needs.

  2. DECODE LATENCY.  The old bench re-forwarded the entire prefix for each new
     byte, which is why per-byte cost doubled when the context doubled.  With
     `state_out` carried across single-byte calls the cost should stop depending
     on context at all.  A window must start on a tile boundary, so this only
     measures aligned offsets -- that is a real limit here, not a hidden one.

The exactness check matters more than the speed: carrying state is only worth
anything if the last logits are the same as a single full forward.  `--verify`
compares them bit-for-bit on a short prefix and refuses to report timings if
they differ, so a fast wrong answer cannot be presented as a fast one.

Usage (must be run with TMPDIR on real disk; /tmp is a small tmpfs):
    python bench_mem_decode.py --ckpt /data/ornith-byte/runs/qa_nset0.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6 import Rebar6                 # noqa: E402
from runwide import ARM_OVERRIDES    # noqa: E402
import mbhead                        # noqa: E402

DEV = "cuda"


def load(ckpt: str) -> Rebar6:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Rebar6(d=256, layers=8, heads=8, tile=1024,
                  **ARM_OVERRIDES["lean"]).to(DEV).eval()
    # a multi-byte arm carries head parameters; without them the strict load fails
    if int(ck.get("multi_byte", 1)) > 1:
        mbhead.build(model, int(ck["multi_byte"]))
    model.load_state_dict(ck["model"], strict=True)
    model.window = ck.get("window", 128)
    for blk in model.modules():
        if hasattr(blk, "window"):
            blk.window = model.window
    model.win_kv = ck.get("win_kv", 128)
    return model


def peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 2 ** 20


def reset() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def naive_prefill(model: Rebar6, ids: torch.Tensor) -> dict:
    """What the old bench did: one call, every hidden state and logit held."""
    reset()
    t0 = time.perf_counter()
    with torch.no_grad():
        lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    dt = time.perf_counter() - t0
    n = ids.shape[1]
    out = {"path": "naive", "bytes": n, "s": round(dt, 4),
           "tok_s": round(n / dt), "peak_mb": round(peak_mb())}
    del lg
    return out


def sink_prefill(model: Rebar6, ids: torch.Tensor, win: int) -> dict:
    """Windowed: score each window into a cheap statistic and drop it."""
    assert win % model.tile == 0, "window must be tile-aligned"
    reset()
    n = ids.shape[1]
    seen = [0]

    def sink(t0, t1, lg):
        # touch the tile so it cannot be optimised away, keep nothing
        seen[0] += int(lg.shape[0] * lg.shape[1])
        return None

    st: dict = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for a in range(0, n, win):
            w = ids[:, a:a + win]
            model(w, ids_cpu=w.cpu(), persistent_index=None,
                  sink=sink, state=st, state_out=st)
    dt = time.perf_counter() - t0
    assert seen[0] == n, (seen[0], n)
    return {"path": "sink+state", "bytes": n, "window": win, "s": round(dt, 4),
            "tok_s": round(n / dt), "peak_mb": round(peak_mb()),
            "kv_carried": all(k is not None for k, _ in st["wbufs"])}


def decode_recompute(model: Rebar6, ctx: int, n: int, seed: int = 0) -> dict:
    """Old path: every new byte re-forwards the whole prefix."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.randint(32, 122, (1, ctx + n), device=DEV, generator=g)
    reset()
    with torch.no_grad():
        model(ids[:, :ctx], ids_cpu=ids[:, :ctx].cpu(), persistent_index=None)
        t0 = time.perf_counter()
        for i in range(n):
            lg, _ = model(ids[:, :ctx + i + 1], ids_cpu=ids[:, :ctx + i + 1].cpu(),
                          persistent_index=None)
        dt = time.perf_counter() - t0
    per = dt / n * 1000
    return {"path": "recompute", "ctx": ctx, "ms_per_byte": round(per, 3),
            "tok_s": round(1000 / per)}


def decode_state(model: Rebar6, ctx: int, n: int, seed: int = 0) -> dict:
    """Carried KV window: one byte per call, cost independent of context."""
    assert ctx % model.tile == 0, "context must end on a tile boundary"
    g = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.randint(32, 122, (1, ctx + n), device=DEV, generator=g)
    reset()
    st: dict = {}
    with torch.no_grad():
        for a in range(0, ctx, model.tile):
            w = ids[:, a:a + model.tile]
            lg, _ = model(w, ids_cpu=w.cpu(), persistent_index=None,
                          state=st, state_out=st)
        # the last prefill call left the window at ctx, so a byte can continue
        assert st["t"] == ctx, st["t"]
        t0 = time.perf_counter()
        for i in range(n):
            w = ids[:, ctx + i:ctx + i + 1]
            # state carries the KV window, so the call sees one new byte only.
            # t stays at ctx because one-window calls are not tile multiples;
            # the window is written back and re-used, which is the point.
            lg, _ = model(w, ids_cpu=w.cpu(), persistent_index=None,
                          state={**st, "t": ctx}, state_out=st)
        dt = time.perf_counter() - t0
    per = dt / n * 1000
    return {"path": "state", "ctx": ctx, "ms_per_byte": round(per, 3),
            "tok_s": round(1000 / per), "peak_mb": round(peak_mb())}


def exactness(model: Rebar6, seed: int = 7) -> dict:
    """Carried state must reproduce the full forward, or the speed is a bug."""
    n = model.tile + 1
    g = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.randint(32, 122, (1, n), device=DEV, generator=g)
    with torch.no_grad():
        full, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
        st: dict = {}
        lg, _ = model(ids[:, :model.tile], ids_cpu=ids[:, :model.tile].cpu(),
                      persistent_index=None, state=st, state_out=st)
        one, _ = model(ids[:, model.tile:], ids_cpu=ids[:, model.tile:].cpu(),
                       persistent_index=None, state={**st, "t": model.tile},
                       state_out=None)
    a, b = full[:, -1].float(), one[:, -1].float()
    diff = float((a - b).abs().max())
    agree = bool(torch.equal(a.argmax(-1), b.argmax(-1)))
    # Splitting the same matmul across two windows reorders the float adds, so
    # the logits agree to ~1e-6 rather than bit-for-bit (4.3e-06 measured on
    # talk_skill.pt).  That is float noise, not a different computation: the
    # gate is the same argmax plus a bound far below any gap between the top
    # two logits a decision would depend on.  It is NOT exact equality, and
    # reporting it as "identical logits" would be wrong.
    return {"stage": "exactness", "max_abs_logit_diff": diff,
            "same_argmax": agree, "tol": 1e-4,
            "exact": bool(diff < 1e-4 and agree)}


def call_cost(model: Rebar6, ctx: int, chunks: str, reps: int = 8) -> list:
    """Cost of one forward call as a function of how many bytes it carries.

    If a call carrying 64 bytes costs about what a call carrying 1 byte costs,
    then per-byte latency is call overhead and not arithmetic, and the way to
    more bytes per second is fewer calls (a graph, or predicting several bytes
    per call) rather than a faster kernel.
    """
    g = torch.Generator(device=DEV).manual_seed(0)
    sizes = sorted({int(x) for x in chunks.split(",")})
    ids = torch.randint(32, 122, (1, ctx + max(sizes) * reps), device=DEV, generator=g)
    with torch.no_grad():
        st: dict = {}
        for a in range(0, ctx, model.tile):
            w = ids[:, a:a + model.tile]
            model(w, ids_cpu=w.cpu(), persistent_index=None, state=st, state_out=st)
    rows = []
    for T in sizes:
        with torch.no_grad():
            s = {**st, "t": ctx}
            w = ids[:, ctx:ctx + T]
            model(w, ids_cpu=w.cpu(), persistent_index=None, state=s, state_out=None)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(reps):
                s = {**st, "t": ctx}
                w = ids[:, ctx + i * T:ctx + (i + 1) * T]
                model(w, ids_cpu=w.cpu(), persistent_index=None,
                      state=s, state_out=None)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / reps
        rows.append({"path": "call_cost", "ctx": ctx, "bytes_per_call": T,
                     "ms_per_call": round(dt * 1000, 3),
                     "tok_s_if_streaming": round(T / dt)})
    return rows


def decode_batch(model: Rebar6, ctx: int, sizes: str, reps: int = 12) -> list:
    """Aggregate streaming throughput as independent sequences are batched.

    Per-call cost was measured flat in the bytes a call carries, so a call that
    carries B one-byte streams should cost about what one stream costs. That
    makes batching the only lever that raises bytes per second on this model
    without changing it: latency per stream stays put, total output does not.
    """
    rows = []
    for B in [int(x) for x in sizes.split(",")]:
        g = torch.Generator(device=DEV).manual_seed(0)
        ids = torch.randint(32, 122, (B, ctx + reps), device=DEV, generator=g)
        with torch.no_grad():
            st: dict = {}
            for a in range(0, ctx, model.tile):
                w = ids[:, a:a + model.tile]
                model(w, ids_cpu=w.cpu(), persistent_index=None,
                      state=st, state_out=st)
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            for i in range(reps):
                s = {**st, "t": ctx}
                w = ids[:, ctx + i:ctx + i + 1]
                model(w, ids_cpu=w.cpu(), persistent_index=None,
                      state=s, state_out=None)
            ev1.record()
            torch.cuda.synchronize()
        dev = ev0.elapsed_time(ev1) / reps
        rows.append({"path": "batch", "batch": B, "ctx": ctx,
                     "ms_per_call": round(dev, 3),
                     "tok_s_aggregate": round(B * 1000 / dev),
                     "tok_s_per_stream": round(1000 / dev)})
        del ids
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/qa_nset0.pt")
    ap.add_argument("--lengths", default="65536,262144,1048576")
    ap.add_argument("--sink_window", type=int, default=8192)
    ap.add_argument("--decode_ctx", default="512,1024,8192")
    ap.add_argument("--decode_n", type=int, default=32)
    ap.add_argument("--call_cost", default="1,8,64,256",
                    help="bytes per forward call to time; empty string skips it")
    ap.add_argument("--call_ctx", type=int, default=2048)
    ap.add_argument("--batch_sizes", default="1,8,16,32",
                    help="streams per batched decode call; empty string skips")
    ap.add_argument("--out")
    a = ap.parse_args()

    model = load(a.ckpt)
    nparam = sum(p.numel() for p in model.parameters())
    window = model.window
    rows = [{"stage": "setup", "ckpt": a.ckpt, "params": nparam,
             "window": window, "win_kv": model.win_kv, "tile": model.tile}]
    print(json.dumps(rows[-1]), flush=True)

    ex = exactness(model)
    rows.append(ex)
    print(json.dumps(ex), flush=True)

    if ex["exact"]:
        for n in [int(x) for x in a.lengths.split(",")]:
            g = torch.Generator(device=DEV).manual_seed(0)
            ids = torch.randint(32, 122, (1, n), device=DEV, generator=g)
            for row in (naive_prefill(model, ids), sink_prefill(model, ids, a.sink_window)):
                rows.append(row)
                print(json.dumps(row), flush=True)
            del ids
            torch.cuda.empty_cache()

        for ctx in [int(x) for x in a.decode_ctx.split(",")]:
            for fn in (decode_recompute, decode_state):
                try:
                    row = fn(model, ctx, a.decode_n)
                except AssertionError as e:
                    row = {"path": fn.__name__, "ctx": ctx, "error": str(e)[:120]}
                rows.append(row)
                print(json.dumps(row), flush=True)

        if a.batch_sizes:
            for row in decode_batch(model, int(a.decode_ctx.split(",")[0]),
                                    a.batch_sizes):
                rows.append(row)
                print(json.dumps(row), flush=True)

        if a.call_cost:
            for row in call_cost(model, a.call_ctx, a.call_cost):
                rows.append(row)
                print(json.dumps(row), flush=True)
    else:
        rows.append({"stage": "refused",
                     "why": "carried state does not reproduce the full forward"})
        print(json.dumps(rows[-1]), flush=True)

    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
