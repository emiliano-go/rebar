#!/usr/bin/env python3
"""Decode cost model for Rebar's 3.08M byte-level decoder (CPU, 8 cores).

Calibrated to the reported serving numbers:
  decode 22.9 ms per step at ~5.59k tokens/s -> R = 128 rows per step
Measured local constants (Ryzen 7 5800X, 8 physical cores, taskset):
  spin generation barrier 0.24 us/dispatch; std Barrier 16.9 us/dispatch
  shared atomic counter 91 ns/op vs per-thread 3.6 ns/op (8 threads)
  8-row register-blocked matmat vs per-row matvec on a 12.6 MB band: 4.7x
"""
P = 3.08e6
R = 128
T_BASE = 22.9e-3
DISPATCHES = 48
DISP_SPIN = 0.24e-6
DISP_STD = 16.9e-6
BW = 68.9e9          # effective GB/s implied by the baseline (L3 + DDR4)
PEAK = 8 * 8 * 2 * 2.5e9  # 8 cores * 8 f32 lanes * FMA * 2.5 GHz

def t_traffic(params, bpp, rows=R, block=1, k=1, share_k=True):
    # weights are re-read once per block of rows processed together; k verify
    # tokens share a pass only when the kernel is band-major over them
    return ((rows + block - 1) // block) * (1 if share_k else k) * params * bpp / BW

def t_compute(rows=R, k=1, eff=0.35):
    return rows * k * 2 * P / (PEAK * eff)

def t_dispatch(n=DISPATCHES, per=DISP_SPIN):
    return n * per

def t_max(**kw):
    return max(t_traffic(P, kw.get("bpp", 4), kw.get("rows", R), kw.get("block", 1), kw.get("k", 1), kw.get("share_k", True)),
               t_compute(kw.get("rows", R), kw.get("k", 1), kw.get("eff", 0.35)),
               t_dispatch(kw.get("dispatches", DISPATCHES)))

def report(name, **kw):
    t = t_max(**kw)
    print(f"{name:<58} {t*1e3:7.2f} ms  {T_BASE/t:5.2f}x")

print("== baseline ==")
print(f"rows/step {R}, step {T_BASE*1e3:.1f} ms -> {R/T_BASE:.0f} rows/s")
print(f"implied f32 weight traffic {R*P*4/1e9:.3f} GB/step = {R*P*4/T_BASE/1e9:.1f} GB/s")
print(f"48 dispatches: spin {48*DISP_SPIN*1e6:.1f} us ({48*DISP_SPIN/T_BASE:.2%}); std {48*DISP_STD*1e3:.2f} ms ({48*DISP_STD/T_BASE:.1%})")
print(f"compute floor at 35% AVX2-FMA peak: {R*2*P/(PEAK*0.35)*1e3:.2f} ms ({T_BASE/(R*2*P/(PEAK*0.35)):.2f}x)")

print("\n== single levers (max of traffic, compute, dispatch) ==")
report("baseline f32, per-row")
report("f16 weights", bpp=2)
report("int8 weights", bpp=1)
report("8-row register blocking", block=8)
report("8-row blocking + f16", block=8, bpp=2)
report("8-row blocking + int8", block=8, bpp=1)
report("spec K=4 band-major, alpha irrelevant to cost", k=5)

print("\n== speculative verify: speedup = E[accepted] / cost ratio ==")
def E(alpha, K): return (1 - alpha**(K+1)) / (1 - alpha) if alpha < 1 else K + 1
for rows, label in ((128, "R=128 multi-session"), (1, "R=1 single session")):
    print(label)
    for alpha in (0.3, 0.5, 0.8):
        cells = []
        for K in (2, 4, 8):
            k = K + 1
            t0 = t_max(rows=rows, k=1, block=1)
            # token-major verify: every verify token re-reads weights and re-dispatches
            t_tok = t_max(rows=rows, k=k, block=1, share_k=False, dispatches=DISPATCHES*k)
            # band-major verify: one weight pass for all k rows, one dispatch sequence
            t_band = t_max(rows=rows, k=k, block=rows, share_k=True, dispatches=DISPATCHES)
            # draft: fraction f of one full step per drafted token (0.05 lookup, 0.3 layer-skip)
            for f in (0.05, 0.3):
                t_draft = f * K * t0
                if f == 0.05:
                    cells.append(f"K={K}: tok {E(alpha,K)/((t_tok+t_draft)/t0):4.2f}x band {E(alpha,K)/((t_band+t_draft)/t0):4.2f}x")
        print(f"  alpha={alpha} (lookup draft): " + "  ".join(cells))

print("\n== dispatch-count reductions (handshake only) ==")
for name, per_token in [
    ("token-major 48 kernels", 48),
    ("merge independent kernels into 12 dependency layers", 12),
    ("4-token band-major verify (K=3)", 12),
    ("12 layers + 4-token verify", 3),
]:
    print(f"{name:<56} {per_token:5.1f}/token  {per_token*DISP_SPIN*1e6:5.1f} us  ({per_token*DISP_SPIN/T_BASE:.3%} of step)")

print("\n== continuous batching T(n)=T0+c*n, calibrated at n=128 ==")
for T0 in (5e-3, 10e-3, 15e-3):
    c = (T_BASE - T0) / R
    ns = [(n, n/(T0 + c*n)) for n in range(1, 1025)]
    best = max(ns, key=lambda x: x[1])
    print(f"T0={T0*1e3:4.1f} ms c={c*1e3:5.3f} ms/row: n=128 -> {128/(T0+c*128):.0f} rows/s, "
          f"latency {(T0+c*128)*1e3:4.1f} ms; saturation {best[1]:.0f} rows/s at n={best[0]}")
