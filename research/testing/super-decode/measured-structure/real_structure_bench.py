#!/usr/bin/env python3
"""Finding 14 on the real Rebar 3.08M arm: does measured structure reorder the
decode levers?

The finding (research/findings/2026-12/super-decode/14-measured-structure-reorders-levers.md)
claims: attention saturates at window 128, the 790.5k-parameter expert pool is
25.7% of parameters and nearly redundant, 8-bit weights are robust except the
tied embedding/head (all-int8 KL 0.0036, emb alone 0.0024), and the slow path's
level gates are 0.925/0.300/0.274/0.123.  This harness re-measures the parts a
CPU can measure on the shipped checkpoint, not a simulator:

  precision  int8 KL of the blocks with embedding/head kept f16 vs all-int8,
             per-group KL (which projection dominates), storage bytes.
  timing     decode time share of the pool, the slow path, the embedding and
             the block trunk (1 thread; measured by module timing on a real
             stateful 64-byte-tile decode loop).
  slow       level-gate values, level selection over a stream, memory norms,
             read saturation, and the KL/time cost of each gate.
  speed      tok/s of the shipped f32 arm and of the int8 variants that can
             actually execute (torch.ao dynamic int8 kernels; weight-only int8
             is a quality config, not a speed config, and is reported as such).

CPU only, no GPU, no model servers.  Run from the repo root:

  TMPDIR=/data/agent-work/tmp .venv/bin/python \
    research/testing/super-decode/measured-structure/real_structure_bench.py

Writes results/results.json and results/report.md.
"""
import argparse
import copy
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if os.path.join(REPO, "model") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "model"))

from loader import load_arm  # noqa: E402

CKPT = os.environ.get(
    "REBAR_INTENT_CKPT",
    os.path.join(REPO, "models", "rebar-intent-v3d.pt"))
RESULTS = os.path.join(HERE, "results")

# The five texts the super-transformers probe used, so the KL numbers are
# comparable with the finding, plus longer/varied texts so the slow path runs
# past level 0 and the window carries more than one tile.
TEXTS_PROBE = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "list the files in the current directory and show their sizes",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly",
    "please translate this sentence into spanish and send it to maria",
]
TEXTS_EXTRA = [
    "summarize the attached document and list every action item with its owner",
    "def f(x):\n    return x * 2 + 1\n",
    "SELECT name, size FROM files WHERE size > 1024 ORDER BY size DESC;",
    "Hola, necesito cancelar mi suscripción y pedir un reembolso completo.",
    "the market opened lower after the central bank held rates steady for a "
    "third meeting, and analysts said the decision was widely expected but the "
    "guidance that followed was not, because it removed the reference to "
    "further tightening that had been in every statement since march",
    "create a calendar event for next tuesday at 9:30 called sync with the "
    "platform team, invite the whole team, and add the meeting notes link",
]


# --------------------------------------------------------------------------
# model + text helpers
# --------------------------------------------------------------------------
def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def forward_logits(model, text):
    with torch.no_grad():
        out = model(ids_of(text))
    lg = out[0] if isinstance(out, tuple) else out
    return lg[0].float()


def kl(p, q):
    lp = torch.log_softmax(p, -1)
    lq = torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def top1(p, q):
    return float((p.argmax(-1) == q.argmax(-1)).float().mean())


def eval_texts(model, texts):
    return {t: forward_logits(model, t) for t in texts}


def score(base, got):
    """Per-text KL then mean over texts, like the probe."""
    kls = {t: kl(base[t], got[t]) for t in base}
    t1 = [top1(base[t], got[t]) for t in base]
    return {"kl": sum(kls.values()) / len(kls), "top1": sum(t1) / len(t1),
            "kl_max": max(kls.values()), "kl_per_text": kls}


# --------------------------------------------------------------------------
# quantization
# --------------------------------------------------------------------------
def q_int8(w):
    """Per-output-row symmetric int8, exactly the probe's rule."""
    w = w.float()
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    return (w / scale).round().clamp(-127, 127) * scale


def q_f16(w):
    return w.float().half().float()


def group_of(name):
    if name == "emb.weight":
        return "emb"
    if name.startswith("pc_head"):
        return "head"
    if name.startswith("pool."):
        return "pool"
    if name.startswith("slow."):
        return "slow"
    if name.startswith("blocks."):
        rest = name.split(".", 2)[2] if name.count(".") >= 2 else ""
        if rest.startswith("qkv"):
            return "block.qkv"
        if rest.startswith("out"):
            return "block.out"
        if rest.startswith("mlp.w1"):
            return "block.mlp.w1"
        if rest.startswith("mlp.w3"):
            return "block.mlp.w3"
        if rest.startswith("mlp.w2"):
            return "block.mlp.w2"
        return "block.other"
    return "other"


GROUPS = ["emb", "head", "pool", "slow", "block.qkv", "block.out",
          "block.mlp.w1", "block.mlp.w3", "block.mlp.w2", "block.other",
          "other"]


def quantizable(p):
    return p.dim() >= 1 and p.numel() >= 64


def make_state(orig_sd, int8_groups=(), f16_groups=()):
    """State dict with the named groups quantized; everything else f32.

    A group listed in both is f16 (the higher-precision rule wins), which is
    how "blocks int8, embedding f16" is expressed.
    """
    int8_groups, f16_groups = set(int8_groups), set(f16_groups)
    sd = {}
    for name, p in orig_sd.items():
        g = group_of(name)
        w = p.detach().clone()
        if g in f16_groups and quantizable(p):
            w = q_f16(w).to(p.dtype)
        elif g in int8_groups and quantizable(p):
            w = q_int8(w).to(p.dtype)
        sd[name] = w
    return sd


def tagged_bytes(orig_sd, int8_groups=(), f16_groups=()):
    int8_groups, f16_groups = set(int8_groups), set(f16_groups)
    total = 0
    by_group = {}
    for name, p in orig_sd.items():
        g = group_of(name)
        n = p.numel()
        if g in f16_groups and quantizable(p):
            b = 2 * n
        elif g in int8_groups and quantizable(p):
            rows = n // p.shape[-1] if p.shape[-1] else 1
            b = n + 4 * rows
        else:
            b = 4 * n
        total += b
        by_group[g] = by_group.get(g, 0) + b
    return total, by_group


# --------------------------------------------------------------------------
# precision section
# --------------------------------------------------------------------------
def precision_section(model, texts):
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    base = eval_texts(model, texts)
    # all-int8 is the reference every mixed config is judged against
    all_int8_groups = GROUPS
    configs = {
        "all_int8": (all_int8_groups, ()),
        "all_int8_emb_f16": (all_int8_groups, ("emb",)),
        "all_int8_emb_head_f16": (all_int8_groups, ("emb", "head")),
        "all_int8_emb_head_slow_f16": (all_int8_groups, ("emb", "head", "slow")),
        "all_int8_emb_head_pool_f16": (all_int8_groups, ("emb", "head", "pool")),
        "all_int8_emb_f16_mlp_f16": (all_int8_groups,
                                     ("emb", "block.mlp.w1", "block.mlp.w3",
                                      "block.mlp.w2")),
        "all_int8_emb_f16_qkv_f16": (all_int8_groups, ("emb", "block.qkv")),
        "all_int8_emb_f16_out_f16": (all_int8_groups, ("emb", "block.out")),
        "all_int8_emb_f16_block_other_f16": (all_int8_groups,
                                             ("emb", "block.other")),
        "mixed_budget_emb_other_out_qkv_f16": (
            all_int8_groups, ("emb", "block.other", "block.out", "block.qkv")),
        "blocks_int8": (("block.qkv", "block.out", "block.mlp.w1",
                         "block.mlp.w3", "block.mlp.w2", "block.other"), ()),
        "blocks_int8_emb_f16": (("block.qkv", "block.out", "block.mlp.w1",
                                "block.mlp.w3", "block.mlp.w2", "block.other"),
                               ("emb",)),
        "blocks_int8_emb_head_f16": (("block.qkv", "block.out", "block.mlp.w1",
                                     "block.mlp.w3", "block.mlp.w2",
                                     "block.other"), ("emb", "head")),
        "emb_int8_only": (("emb",), ()),
        "emb_f16_only": ((), ("emb",)),
        "head_int8_only": (("head",), ()),
        "pool_int8_only": (("pool",), ()),
        "slow_int8_only": (("slow",), ()),
        "qkv_int8_only": (("block.qkv",), ()),
        "out_int8_only": (("block.out",), ()),
        "mlp_int8_only": (("block.mlp.w1", "block.mlp.w3", "block.mlp.w2"), ()),
        "block_other_int8_only": (("block.other",), ()),
        "all_f16": ((), GROUPS),
        "blocks_f16_emb_f16": ((), ("emb", "block.qkv", "block.out",
                                    "block.mlp.w1", "block.mlp.w3",
                                    "block.mlp.w2", "block.other")),
    }
    out = {"baseline_note": "reference is the unmodified f32 arm",
           "texts": len(texts), "configs": {}}
    for name, (i8, f16) in configs.items():
        sd = make_state(orig_sd, i8, f16)
        model.load_state_dict(sd, strict=True)
        got = eval_texts(model, texts)
        s = score(base, got)
        nbytes, by_group = tagged_bytes(orig_sd, i8, f16)
        s["weight_bytes"] = nbytes
        s["bytes_by_group"] = by_group
        s["int8_groups"] = list(i8)
        s["f16_groups"] = list(f16)
        out["configs"][name] = s
        print("  %-28s KL %.6f  top1 %.4f  bytes %8d" %
              (name, s["kl"], s["top1"], nbytes))
    model.load_state_dict(orig_sd, strict=True)
    return out


# --------------------------------------------------------------------------
# timing section
# --------------------------------------------------------------------------
class Timer:
    def __init__(self):
        self.acc = {}
        self.on = False

    def wrap(self, mod, key):
        orig = mod.forward

        def timed(*a, **kw):
            if not self.on:
                return orig(*a, **kw)
            # CPU time, not wall: the box is shared and a wall-clock module
            # timer under contention can exceed the whole loop's CPU time.
            t0 = time.process_time_ns()
            r = orig(*a, **kw)
            self.acc[key] = self.acc.get(key, 0) + (time.process_time_ns() - t0)
            return r

        mod.forward = timed
        return orig

    def take(self):
        acc, self.acc = self.acc, {}
        return acc


def decode_tiles(model, n_tiles, timer=None, record=False, start=0):
    """Run a stateful 64-byte-tile decode loop.  Returns per-tile times and
    the accumulated module times.  `start` tiles of warm context are skipped
    from the measurement but still advance the state."""
    data = (b"the quick brown fox jumps over the lazy dog while the sun sets "
            b"slowly and the decoder keeps a rolling window of the last bytes ")
    data = (data * 64)[: (start + n_tiles) * 64]
    ids = torch.tensor([list(data)])
    st = {}
    rows = []
    with torch.no_grad():
        for ti in range(start + n_tiles):
            if timer is not None:
                timer.on = ti >= start
            c0 = time.process_time()
            w0 = time.perf_counter()
            model(ids[:, ti * 64:(ti + 1) * 64], state=st, state_out=st)
            w = time.perf_counter() - w0
            c = time.process_time() - c0
            if ti >= start:
                acc = timer.take() if timer is not None else {}
                rows.append({"wall_s": w, "cpu_s": c, "modules_ns": acc})
            elif timer is not None:
                timer.take()
    if timer is not None:
        timer.on = False
    return rows


def timing_section(model):
    timer = Timer()
    wrapped = []
    for i, blk in enumerate(model.blocks):
        wrapped.append(("block.%02d" % i, blk,
                        timer.wrap(blk, "block.%02d" % i)))
    wrapped.append(("pool", model.pool, timer.wrap(model.pool, "pool")))
    wrapped.append(("emb", model.emb, timer.wrap(model.emb, "emb")))
    # slow work lives in step(), called directly from the tile tail, so the
    # module's forward hook would time nothing.
    orig_step = model.slow.step

    def timed_step(*a, **kw):
        if not timer.on:
            return orig_step(*a, **kw)
        t0 = time.process_time_ns()
        r = orig_step(*a, **kw)
        timer.acc["slow"] = timer.acc.get("slow", 0) + (
            time.process_time_ns() - t0)
        return r

    model.slow.step = timed_step
    rows = decode_tiles(model, n_tiles=24, timer=timer, record=True, start=8)
    model.slow.step = orig_step
    for _, mod, orig in wrapped:
        mod.forward = orig

    block_keys = ["block.%02d" % i for i in range(len(model.blocks))]
    keys = block_keys + ["pool", "slow", "emb"]
    # total measured time per tile from the wall clock *inside* the loop is
    # dominated by contention; use the sum of the timed modules as total and
    # report the unattributed remainder (head/norm/join) from the cpu time.
    sums = {k: sum(r["modules_ns"].get(k, 0) for r in rows) for k in keys}
    sums["blocks"] = sum(sums[k] for k in block_keys)
    cpu_total = sum(r["cpu_s"] for r in rows)
    wall_total = sum(r["wall_s"] for r in rows)
    # blocks includes pool, so blocks+slow+emb is the disjoint top-level sum.
    mod_sum = sums["blocks"] + sums["slow"] + sums["emb"]
    n = len(rows)
    out = {
        "tiles": n, "tile_bytes": 64,
        "threads": torch.get_num_threads(),
        "per_tile": {
            "cpu_ms": 1000 * cpu_total / n,
            "wall_ms": 1000 * wall_total / n,
            "blocks_incl_pool_ms": sums["blocks"] / n / 1e6,
            "pool_ms": sums["pool"] / n / 1e6,
            "slow_ms": sums["slow"] / n / 1e6,
            "emb_ms": sums["emb"] / n / 1e6,
            "unattributed_cpu_ms": 1000 * cpu_total / n - mod_sum / n / 1e6,
        },
        "share_of_measured_modules": {
            "block_self_excl_pool": (sums["blocks"] - sums["pool"]) / mod_sum,
            "blocks_incl_pool": sums["blocks"] / mod_sum,
            "pool_within_blocks": sums["pool"] / mod_sum,
            "slow": sums["slow"] / mod_sum,
            "emb": sums["emb"] / mod_sum,
        },
        "share_of_cpu": {
            "pool": (sums["pool"] / n / 1e6) / (1000 * cpu_total / n),
            "slow": (sums["slow"] / n / 1e6) / (1000 * cpu_total / n),
            "emb": (sums["emb"] / n / 1e6) / (1000 * cpu_total / n),
            "blocks_incl_pool":
                (sums["blocks"] / n / 1e6) / (1000 * cpu_total / n),
            "block_self_excl_pool":
                ((sums["blocks"] - sums["pool"]) / n / 1e6)
                / (1000 * cpu_total / n),
        },
        "per_block_ms": {k: sums[k] / n / 1e6 for k in block_keys},
        "pool_param_share": 790528 / 3079826,
        "tokens_per_s_cpu": 64 / (cpu_total / n),
        "tokens_per_s_wall": 64 / (wall_total / n),
    }
    # cross-check the hook number against the pool timed in isolation on the
    # same shape: 8 calls per tile (one per block).
    x = torch.randn(1, 64, 128)
    with torch.no_grad():
        for _ in range(2):
            for li in range(len(model.blocks)):
                model.pool(x, li)
        t0 = time.process_time()
        reps = 8
        for _ in range(reps):
            for li in range(len(model.blocks)):
                model.pool(x, li)
        dt = time.process_time() - t0
    out["pool_microbench_ms_per_tile"] = 1000 * dt / reps
    print("  decode tile: cpu %.2f ms wall %.2f ms; pool %.1f%% slow %.1f%% "
          "emb %.1f%% of cpu" %
          (out["per_tile"]["cpu_ms"], out["per_tile"]["wall_ms"],
           100 * out["share_of_cpu"]["pool"],
           100 * out["share_of_cpu"]["slow"],
           100 * out["share_of_cpu"]["emb"]))
    print("  per-block ms", {k: round(v, 2)
                             for k, v in out["per_block_ms"].items()})
    print("  pool microbench %.2f ms/tile vs hook %.2f ms/tile" %
          (out["pool_microbench_ms_per_tile"], out["per_tile"]["pool_ms"]))
    return out


# --------------------------------------------------------------------------
# slow-path section
# --------------------------------------------------------------------------
def slow_section(model, texts):
    base = eval_texts(model, texts)
    gates = [float(g) for g in model.slow.gates]
    levels = [model.slow.level_for(t) for t in range(256)]
    dist = {str(i): levels.count(i) / len(levels) for i in range(4)}

    # memory norms and read saturation after a real stream
    data = (b"the quick brown fox jumps over the lazy dog " * 128)[:4096]
    ids = torch.tensor([list(data)])
    st = {}
    reads = []
    orig_step = model.slow.step

    def rec_step(*a, **kw):
        r = orig_step(*a, **kw)
        reads.append({"norm": float(r.norm()), "absmax": float(r.abs().max()),
                      "frac_sat": float((r.abs() >= 0.99).float().mean())})
        return r

    model.slow.step = rec_step
    with torch.no_grad():
        for ti in range(64):
            model(ids[:, ti * 64:(ti + 1) * 64], state=st, state_out=st)
    model.slow.step = orig_step
    norms = model.slow.norms()

    # gate ablations: zero one gate at a time, and all of them
    abl = {}
    saved = model.slow.gates.detach().clone()
    for lvl in range(4):
        with torch.no_grad():
            model.slow.gates[lvl] = 0.0
        got = eval_texts(model, texts)
        abl["gate%d_zero" % lvl] = score(base, got)
        with torch.no_grad():
            model.slow.gates.copy_(saved)
    with torch.no_grad():
        model.slow.gates.zero_()
    got = eval_texts(model, texts)
    abl["all_gates_zero"] = score(base, got)
    with torch.no_grad():
        model.slow.gates.copy_(saved)

    # The short texts never reach a tile index that writes levels 2/3 (level 2
    # first writes at tile 16, level 3 at tile 64), so a zero KL there would be
    # an artifact of length, not a dormant row.  Repeat the ablation on a stream
    # long enough to write every level.
    long_text = ("the quick brown fox jumps over the lazy dog " * 128)[:4096]
    long_base = forward_logits(model, long_text)
    long_abl = {}
    for lvl in range(4):
        with torch.no_grad():
            model.slow.gates[lvl] = 0.0
        long_abl["gate%d_zero" % lvl] = kl(long_base, forward_logits(model, long_text))
        with torch.no_grad():
            model.slow.gates.copy_(saved)

    # time the slow path really costs: skip its step entirely
    # The slow work lives in step, not forward: time a whole decode tile with
    # slow.step replaced by a no-op.
    orig2 = model.slow.step
    model.slow.step = lambda *a, **kw: torch.zeros_like(a[0])
    t0 = time.process_time()
    decode_tiles(model, n_tiles=8, start=4)
    t_skip = (time.process_time() - t0) / 8
    model.slow.step = orig2
    t0 = time.process_time()
    decode_tiles(model, n_tiles=8, start=4)
    t_base = (time.process_time() - t0) / 8
    out = {
        "gates": gates,
        "level_selection_share_over_256_tiles": dist,
        "mem_norms_after_4096B": norms,
        "read": {
            "norm_mean": statistics.mean(r["norm"] for r in reads),
            "absmax_mean": statistics.mean(r["absmax"] for r in reads),
            "frac_sat_mean": statistics.mean(r["frac_sat"] for r in reads),
        },
        "gate_ablation_kl": {k: v["kl"] for k, v in abl.items()},
        "gate_ablation_top1": {k: v["top1"] for k, v in abl.items()},
        "gate_ablation_kl_4096B": long_abl,
        "tile_cpu_ms_with_slow": 1000 * t_base,
        "tile_cpu_ms_slow_skipped": 1000 * t_skip,
        "slow_skip_speedup": t_base / t_skip if t_skip else None,
    }
    print("  gates", gates, "levels", dist, "mem", norms)
    print("  gate-zero KL", {k: round(v, 6) for k, v in out["gate_ablation_kl"].items()})
    print("  gate-zero KL 4096B", {k: round(v, 6) for k, v in long_abl.items()})
    print("  slow skip: %.3f -> %.3f ms/tile (%.2fx)" %
          (out["tile_cpu_ms_with_slow"], out["tile_cpu_ms_slow_skipped"],
           out["slow_skip_speedup"]))
    return out


# --------------------------------------------------------------------------
# speed section
# --------------------------------------------------------------------------
def bench_decode(model, n_tiles=16, start=4, reps=3):
    cpus, walls = [], []
    for _ in range(reps):
        rows = decode_tiles(model, n_tiles=n_tiles, start=start, record=True)
        cpus.append(statistics.median(r["cpu_s"] for r in rows))
        walls.append(statistics.median(r["wall_s"] for r in rows))
    cpu = statistics.median(cpus)
    wall = statistics.median(walls)
    return {"ms_per_tile_cpu": 1000 * cpu, "ms_per_tile_wall": 1000 * wall,
            "tok_s_cpu": 64 / cpu, "tok_s_wall": 64 / wall}


def speed_section(model):
    out = {}
    out["f32"] = bench_decode(model)

    # weight-only int8: the quality config, dequantized once before the run.
    # There is no int8 kernel behind it, so it cannot be faster; measuring it
    # as a speed config would be dishonest, so it is not measured here.
    # The real int8 kernel on CPU is torch.ao dynamic quantization.
    import torch.nn as nn
    for name, modules in (("dyn_int8_linear", {nn.Linear}),
                          ("dyn_int8_linear_emb", {nn.Linear, nn.Embedding})):
        try:
            qm = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(model), modules, dtype=torch.qint8)
            out[name] = bench_decode(qm)
            out[name]["note"] = "torch.ao dynamic int8, real CPU kernels"
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    # f16 storage/emb only: compute stays f32, so speed is the f32 speed.
    out["emb_head_f16_storage"] = dict(out["f32"])
    out["emb_head_f16_storage"]["note"] = (
        "storage-only change; CPU compute stays f32, so tok/s is the f32 tok/s")
    print("  speed:", {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv)
                          for kk, vv in v.items() if kk != "note"}
                       for k, v in out.items()})
    return out


# --------------------------------------------------------------------------
# kernel section: real int8 matmul (torch._int_mm) and f16 matmul on CPU
# --------------------------------------------------------------------------
def time_fn(fn, reps=20, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.process_time()
        fn()
        ts.append(time.process_time() - t0)
    return statistics.median(ts)


def quant_rows(x):
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
    return (x / s).round().clamp(-127, 127).to(torch.int8), s


def quant_cols(w):
    """Per-output-column symmetric int8 for a (K, N) matmul weight."""
    s = w.abs().amax(0).clamp_min(1e-8) / 127.0
    q = (w / s).round().clamp(-127, 127).to(torch.int8).contiguous()
    return q, s


def mm_int8(x, wq, ws):
    """x (T,K) f32 @ w (K,N): int8 activations x int8 weights -> int32 -> f32."""
    xi, xs = quant_rows(x)
    acc = torch._int_mm(xi, wq)  # (T,N) int32
    return acc.float() * xs * ws


def kernel_section(model):
    torch.manual_seed(0)
    shapes = {
        "qkv": (128, 384), "out": (128, 128), "mlp.w1": (128, 512),
        "mlp.w3": (128, 512), "mlp.w2": (512, 128),
        "pool.w1_expert": (128, 1024), "pool.w2_expert": (512, 128),
    }
    weights = {}
    for i, blk in enumerate(model.blocks[:1]):
        # (K, N) orientation for x @ w
        weights["qkv"] = blk.qkv.weight.detach().float().T.contiguous()
        weights["out"] = blk.out.weight.detach().float().T.contiguous()
        weights["mlp.w1"] = blk.mlp.w1.weight.detach().float().T.contiguous()
        weights["mlp.w3"] = blk.mlp.w3.weight.detach().float().T.contiguous()
        weights["mlp.w2"] = blk.mlp.w2.weight.detach().float().T.contiguous()
    weights["pool.w1_expert"] = model.pool.w1[0].detach().float()
    weights["pool.w2_expert"] = model.pool.w2[0].detach().float()
    per_op = {}
    for name, (k, n) in shapes.items():
        x = torch.randn(64, k)
        w = weights[name]
        wq, ws = quant_cols(w)
        wh = w.half()
        xh = x.half()
        t32 = time_fn(lambda: x @ w)
        t16 = time_fn(lambda: (xh @ wh).float())
        t8 = time_fn(lambda: mm_int8(x, wq, ws))
        per_op[name] = {"f32_ms": 1000 * t32, "f16_ms": 1000 * t16,
                        "int8_ms": 1000 * t8,
                        "f16_speedup": t32 / t16 if t16 else None,
                        "int8_speedup": t32 / t8 if t8 else None}
        print("  %-14s f32 %.3f ms  f16 %.3f ms (%.2fx)  int8 %.3f ms (%.2fx)" %
              (name, 1000 * t32, 1000 * t16, t32 / t16, 1000 * t8, t32 / t8))

    # aggregate one 64-byte tile: 8 blocks x (qkv + out + w1 + w3 + w2) and
    # 8 pool calls x 4 experts x (w1 + w2), all dense as the shipped pool runs.
    per_tile = {}
    for tag, key in (("block", ("qkv", "out", "mlp.w1", "mlp.w3", "mlp.w2")),):
        for prec in ("f32_ms", "f16_ms", "int8_ms"):
            per_tile["block_" + prec] = 8 * sum(per_op[k][prec] for k in key)
    for prec in ("f32_ms", "f16_ms", "int8_ms"):
        per_tile["pool_" + prec] = 8 * 4 * (per_op["pool.w1_expert"][prec]
                                           + per_op["pool.w2_expert"][prec])
    for prec in ("f32_ms", "f16_ms", "int8_ms"):
        per_tile["total_" + prec] = (per_tile["block_" + prec]
                                     + per_tile["pool_" + prec])

    # end-to-end KL of an int8 pool executed with the int8 kernel
    pool = model.pool
    qw = {}
    for e in range(pool.e):
        qw[e] = (quant_cols(pool.w1[e].detach().float()),
                 quant_cols(pool.w2[e].detach().float()))
    orig_fwd = pool.forward

    def int8_pool_fwd(x, layer):
        B, T, d = x.shape
        xf = x.float()
        probs = torch.softmax(pool.routers[layer](xf), dim=-1)
        topv, topi = probs.topk(pool.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(xf)
        for e in range(pool.e):
            w_e = (topv * (topi == e).float()).sum(-1, keepdim=True)
            (w1q, w1s), (w2q, w2s) = qw[e]
            hh = mm_int8(xf.reshape(-1, d), w1q, w1s).view(B, T, -1)
            half = hh.shape[-1] // 2
            act = torch.nn.functional.silu(hh[..., :half]) * hh[..., half:]
            o = mm_int8(act.reshape(-1, half), w2q, w2s).view(B, T, d)
            out = out + w_e * o
        return out.to(x.dtype)

    base = eval_texts(model, TEXTS_PROBE + TEXTS_EXTRA)
    pool.forward = int8_pool_fwd
    got = eval_texts(model, TEXTS_PROBE + TEXTS_EXTRA)
    with torch.no_grad():
        x = torch.randn(1, 64, 128)
        t_pool8 = time_fn(lambda: [pool(x, li) for li in range(8)], reps=5)
    pool.forward = orig_fwd
    with torch.no_grad():
        t_pool32_ref = time_fn(lambda: [pool(x, li) for li in range(8)], reps=5)
    s = score(base, got)
    kl8 = s["kl"]
    print("  int8-pool end-to-end KL %.6f top1 %.4f" % (kl8, s["top1"]))
    print("  pool module 8 calls: f32 %.2f ms  int8 %.2f ms (%.2fx)" %
          (1000 * t_pool32_ref, 1000 * t_pool8,
           t_pool32_ref / t_pool8 if t_pool8 else None))
    return {"per_op": per_op, "per_tile": per_tile,
            "per_tile_note": "isolated-matmul lower bound, not additive: the "
                             "measured pool call is 3-4x the isolated matmul sum",
            "pool_module_ms_per_tile": {"f32": 1000 * t_pool32_ref,
                                        "int8": 1000 * t_pool8},
            "int8_pool_kl": kl8, "int8_pool_top1": s["top1"]}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def threads_section(model):
    """Thread scaling of one forward: this tiny arm is dispatch-bound, so the
    pool's thread budget is a measured lever, not a free knob."""
    text = TEXTS_PROBE[1]
    ids = ids_of(text)
    out = {}
    for nt in (1, 2, 4, 8, 16):
        torch.set_num_threads(nt)
        with torch.no_grad():
            model(ids)  # warm
            t0 = time.process_time()
            w0 = time.perf_counter()
            model(ids)
            cpu = time.process_time() - t0
            wall = time.perf_counter() - w0
        out[str(nt)] = {"cpu_ms": 1000 * cpu, "wall_ms": 1000 * wall}
        print("  %2d threads: cpu %.1f ms wall %.1f ms" %
              (nt, 1000 * cpu, 1000 * wall))
    torch.set_num_threads(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections",
                    default="precision,timing,slow,speed,kernel")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args()
    want = set(args.sections.split(","))
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    model, ck = load_arm(CKPT)
    model.eval()
    texts = TEXTS_PROBE + TEXTS_EXTRA
    print("arm", CKPT, "params", sum(p.numel() for p in model.parameters()),
          "threads", torch.get_num_threads(), "texts", len(texts))
    res = {"ckpt": CKPT, "threads": torch.get_num_threads(),
           "torch": torch.__version__,
           "loadavg": open("/proc/loadavg").read().strip().split()[:3]}
    t0 = time.time()
    if "precision" in want:
        print("[precision]")
        res["precision"] = precision_section(model, texts)
    if "timing" in want:
        print("[timing]")
        res["timing"] = timing_section(model)
    if "slow" in want:
        print("[slow]")
        res["slow"] = slow_section(model, texts)
    if "speed" in want:
        print("[speed]")
        res["speed"] = speed_section(model)
    if "kernel" in want:
        print("[kernel]")
        res["kernel"] = kernel_section(model)
    if "threads" in want:
        print("[threads]")
        res["threads"] = threads_section(model)
    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", os.path.join(args.out, "results.json"),
          "in %.1fs" % res["elapsed_s"])


if __name__ == "__main__":
    main()
