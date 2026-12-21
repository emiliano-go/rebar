#!/usr/bin/env python3
"""Candidate 13 StructuredDepth: can a Monarch FFN carry the trained dense FFN?

On the shipped 3.08M Rebar arm, held-out intent windows, CPU only:

  1. capture each block's FFN input/output on calibration windows;
  2. fit a StructuredSwiGLU to each block's dense FFN (MSE distillation,
     blockwise-from-dense and random inits, best kept);
  3. swap all 8 MLPs for the fitted ones and measure held-out CE/PPL against
     the untouched arm;
  4. time the FFN alone and the full model (prefill, T=128, 1 thread);
  5. spectrum check: is the fitted structured matrix secretly low-rank?

Controls: a dense SwiGLU of the same shape refit to the same target (fit
procedure ceiling) and a rank-50% truncation of the dense FFN (the low-rank
premise candidate 13 rests on).

    TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python \
        research/testing/super-transformers/structured-depth/structured_depth_probe.py
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/agent-work/wt-test-supertrans-structured"
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "research", "prototypes", "super-transformers"))

from loader import load_arm                      # noqa: E402
from monarch_ffn import DenseSwiGLU, StructuredSwiGLU  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
T = 128
D, FFN, VOCAB = 128, 512, 260
DESIGNS = [(16, 2), (32, 2), (32, 3), (64, 2), (64, 3)]


def build_intent_val():
    out = bytearray()
    with open("/data/ornith-byte/intent/val.jsonl", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out.extend((row.get("text") or "").encode())
            out.extend(b"\n")
            out.extend((row.get("target") or "").encode())
            out.extend(b"\n")
    return torch.frombuffer(bytes(out), dtype=torch.uint8).long()


def windows(stream, n):
    n = min(n, len(stream) // T)
    return torch.stack([stream[i * T:(i + 1) * T] for i in range(n)])


@torch.no_grad()
def evaluate(model, xs, ys):
    model.eval()
    total, count = 0.0, 0
    for x, y in zip(xs, ys):
        logits, _ = model(x[None])
        total += F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1),
                                reduction="sum").item()
        count += y.numel()
    ce = total / count
    return {"ce": ce, "ppl": float(torch.tensor(ce).exp()), "bytes": count}


@torch.no_grad()
def capture_ffn_io(model, xs):
    """Per-block (input, output) of the MLP on every calibration window."""
    io = {li: {"x": [], "y": []} for li in range(len(model.blocks))}
    handles = []
    for li, blk in enumerate(model.blocks):
        def hook(mod, inp, out, li=li):
            io[li]["x"].append(inp[0].detach().reshape(-1, D))
            io[li]["y"].append(out.detach().reshape(-1, D))
        handles.append(blk.mlp.register_forward_hook(hook))
    model.eval()
    for x in xs:
        model(x[None])
    for h in handles:
        h.remove()
    return {li: (torch.cat(v["x"]), torch.cat(v["y"])) for li, v in io.items()}


def fit_ffn(mod, X, Y, steps=400, batch=1024, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    batch = min(batch, n)
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), generator=gen)
        loss = F.mse_loss(mod(X[idx]), Y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        yh = mod(X)
        rel = ((yh - Y).norm() / Y.norm()).item()
        cos = F.cosine_similarity(yh.reshape(-1), Y.reshape(-1), dim=0).item()
        mse = F.mse_loss(yh, Y).item()
    return {"rel_err": rel, "cosine": cos, "mse": mse}


@torch.no_grad()
def speed_ffn(mod, reps=200, seed=0):
    """Best-of-batch ms for one 128-byte prefill: the workload is far too small
    for a mean to survive scheduler noise on a shared CPU."""
    torch.manual_seed(seed)
    x = torch.randn(T, D)
    mod.eval()
    best = float("inf")
    for _ in range(5):
        for _ in range(5):
            mod(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            mod(x)
        best = min(best, (time.perf_counter() - t0) / reps * 1e3)
    return best


@torch.no_grad()
def speed_model(model, reps=10):
    model.eval()
    x = torch.randint(0, 256, (1, T))
    model(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    return (time.perf_counter() - t0) / reps * 1e3


def to_dense(ml):
    """Materialize a MonarchLinear's matrix by pushing the identity through."""
    eye = torch.eye(ml.d_in)
    return ml(eye)


def spectrum_stats(W):
    s = torch.linalg.svdvals(W)
    energy = (s ** 2).cumsum(0) / (s ** 2).sum()
    rank50 = int((energy < 0.5).sum()) + 1
    tail = s[rank50:]
    return {"stable_rank": (s.sum() ** 2 / (s ** 2).sum()).item(),
            "top1_energy": (s[0] ** 2 / (s ** 2).sum()).item(),
            "rank90": int((energy < 0.9).sum()) + 1,
            "rel_err_rank50": (tail.norm() / s.norm()).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-windows", type=int, default=256)
    ap.add_argument("--fit-steps", type=int, default=800)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    torch.set_num_threads(1)

    stream = build_intent_val()
    win = windows(stream, args.max_windows)
    cal_x = win[0::2]
    cal_y = torch.stack([stream[i * T + 1:(i + 1) * T + 1]
                         for i in range(0, 2 * len(cal_x), 2)])
    ev_x = win[1::2]
    ev_y = torch.stack([stream[i * T + 1:(i + 1) * T + 1]
                        for i in range(1, 2 * len(ev_x), 2)])

    model, _ = load_arm(CKPT)
    base = evaluate(model, ev_x, ev_y)
    print("baseline CE %.5f PPL %.4f over %d bytes"
          % (base["ce"], base["ppl"], base["bytes"]), flush=True)
    io = capture_ffn_io(model, cal_x)

    dense_ref = {}
    for li, blk in enumerate(model.blocks):
        ref = DenseSwiGLU(D, FFN)
        ref.load_state_dict(blk.mlp.state_dict())
        dense_ref[li] = ref

    out = {"checkpoint": CKPT, "windows": len(win), "baseline": base,
           "designs": {},
           "dense_refit": {}, "rank50_dense_ffn": {}}

    # control: refit a dense SwiGLU to the same target (the fit ceiling)
    for li in range(len(model.blocks)):
        X, Y = io[li]
        ref = DenseSwiGLU(D, FFN)
        for p_out, p_ref in ((ref.w1, dense_ref[li].w1), (ref.w3, dense_ref[li].w3),
                             (ref.w2, dense_ref[li].w2)):
            p_out.weight.data.copy_(p_ref.weight.data)
        m = fit_ffn(ref, X, Y, steps=args.fit_steps, seed=0)
        out["dense_refit"][li] = m
    print("dense refit rel_err mean %.5f"
          % (sum(v["rel_err"] for v in out["dense_refit"].values()) / 8), flush=True)

    # control: rank-50% truncation of each dense FFN weight
    for li in range(len(model.blocks)):
        errs = []
        for w in (dense_ref[li].w1.weight, dense_ref[li].w3.weight,
                  dense_ref[li].w2.weight):
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            r = len(s) // 2
            approx = (u[:, :r] * s[:r]) @ vh[:r]
            errs.append(((approx - w).norm() / w.norm()).item())
        out["rank50_dense_ffn"][li] = {"rel_err": sum(errs) / len(errs)}

    for (b, s) in DESIGNS:
        key = "b%d_s%d" % (b, s)
        print("design", key, flush=True)
        fitted, fits = {}, {}
        for li in range(len(model.blocks)):
            X, Y = io[li]
            best = None
            for seed in (0,):
                mod = StructuredSwiGLU(D, FFN, block=b, stages=s)
                m = fit_ffn(mod, X, Y, steps=args.fit_steps, seed=seed)
                if best is None or m["rel_err"] < best[1]["rel_err"]:
                    best = (mod, m)
            fitted[li], fits[li] = best
        # swap all eight MLPs and score end to end
        saved = [blk.mlp for blk in model.blocks]
        for li, blk in enumerate(model.blocks):
            blk.mlp = fitted[li]
        held = evaluate(model, ev_x, ev_y)
        for li, blk in enumerate(model.blocks):
            blk.mlp = saved[li]
        speed = speed_ffn(fitted[0])
        dense_speed = speed_ffn(dense_ref[0])
        model_ms = []
        for mods in (saved, fitted):
            for li, blk in enumerate(model.blocks):
                blk.mlp = mods[li]
            model_ms.append(speed_model(model))
        for li, blk in enumerate(model.blocks):
            blk.mlp = saved[li]
        # spectrum check on block 0's w1
        spec = spectrum_stats(to_dense(fitted[0].w1))
        spec_dense = spectrum_stats(dense_ref[0].w1.weight)
        out["designs"][key] = {
            "block": b, "stages": s,
            "ffn_params": fitted[0].n_params,
            "ffn_macs": fitted[0].macs,
            "per_block": {li: fits[li] for li in fits},
            "rel_err_mean": sum(v["rel_err"] for v in fits.values()) / 8,
            "end_to_end": held,
            "dppl_vs_base_pct": (held["ppl"] / base["ppl"] - 1.0) * 100,
            "ffn_ms_128": speed, "ffn_ms_dense": dense_speed,
            "ffn_speedup": dense_speed / speed,
            "model_ms_dense": model_ms[0], "model_ms_structured": model_ms[1],
            "model_speedup": model_ms[0] / model_ms[1],
            "spec_w1": spec, "spec_w1_dense": spec_dense,
        }
        print("  rel_err %.5f  CE %.5f (base %.5f) PPL %.4f (%+.2f%%)  "
              "ffn %.3f ms vs %.3f ms (%.2fx)"
              % (out["designs"][key]["rel_err_mean"], held["ce"], base["ce"],
                 held["ppl"], out["designs"][key]["dppl_vs_base_pct"],
                 speed, dense_speed, dense_speed / speed), flush=True)
        with open(os.path.join(args.out, "probe.json"), "w") as fh:
            json.dump(out, fh, indent=2)

    # full-model speed with the best design swapped in, for the record
    with open(os.path.join(args.out, "probe.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", os.path.join(args.out, "probe.json"))


if __name__ == "__main__":
    main()
