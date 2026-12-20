# Testing 03 - Regime-gated speculation with band-major verification

Date: 2026-12-20. Host: AMD Ryzen 7 5800X (8 cores / 16 threads), 31 GB RAM,
Arch Linux, rustc 1.100.0. The host was heavily loaded for most of the run
(load average 65-95 on 16 CPUs), so every wall-clock figure is marked; the
regime analysis uses process CPU time, which is not inflated by waiting for a
scheduler slot.

Worktree: `/data/agent-work/wt-test-superdecode-spec`, branch
`test/superdecode-speculation`, base `e5449782` (master).
Weights: the real checkpoint dump `models/rebar-intent-v3d.pt.rs.bin`
(12,324,831 bytes, sha256 `6c7d55d8...3ccc036c6a`, 135 tensors, geometry
window/tile/band = 128/64/64), loaded by the real `decoder-rs`.

What was added (test artifact, not product code): one new bin,
`decoder-rs/src/bin/specgate.rs`. It measures the batched row cost, runs the
draft/verify loop, and implements the regime gate. No existing decoder file was
changed.

## Commands and exits

| # | Command | Exit |
|---|---|---|
| 1 | `git worktree add -b test/superdecode-speculation /data/agent-work/wt-test-superdecode-spec master` | 0 |
| 2 | `TMPDIR=/data/agent-work/tmp CARGO_TARGET_DIR=/data/agent-work/tmp/spec-target cargo build --release --bin specgate` | 0 |
| 3 | `RB_THREADS=1 specgate <dump> cost 5 > cost-f32-t1.txt` | 0 |
| 4 | `REBAR_RS_F16=1 RB_THREADS=1 specgate <dump> cost 5 > cost-f16-t1.txt` | 0 |
| 5 | `specgate <dump> accept 128 2 > acceptance.txt` | 0 |
| 6 | `RB_THREADS=1 specgate <dump> gate 4 128 > gate-k4.txt` | 0 |
| 7 | `bench <dump> 2048 64 > bench-8thread.txt` | 0 (wall unreadable under load) |
| 8 | `python3 research/prototypes/super-decode/decode-model/decode_model.py > decode-model-rerun.txt` | 0 |
| 9 | `python3 analyze.py` (writes `summary.json`) | 0 |
| 10 | `diff stored decode-model-output.txt decode-model-rerun.txt` | 1 (stored file is two runs concatenated; see below) |

## 1. The cost model reproduces, but its band-major assumption does not

`decode-model-output.txt` is two runs of the model concatenated. The current
script's output (`decode-model-rerun.txt`, exit 0) reproduces the second run
exactly, including the headline numbers: at R=128, alpha=0.5, K=2, band-major
1.71x vs token-major 0.56x; at R=1, 1.59x vs 0.56x; K=8 band-major drops to
0.63x. So the model is internally reproducible.

The model's band-major term assumes one weight pass for *all* K+1 verify
tokens at any K (`block=rows`, `share_k=True`). The real decoder does not
deliver that for small K, which is the main failure measured below.

## 2. Real decoder cost curve: bandwidth-bound at one row, compute-bound after packing

`cost-f32-t1.txt`, single thread (`RB_THREADS=1`), process CPU time, median of
5, starting on a band/tile edge after a 64-byte prefill:

| rows n | 1 | 2 | 3 | 4 | 5 | 8 | 9 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU ms | 1.530 | 3.036 | 4.293 | 4.557 | 5.021 | 5.990 | 5.723 | 7.360 | 11.580 | 17.646 |
| per row | 1.530 | 1.518 | 1.431 | 1.139 | 1.004 | 0.749 | 0.636 | 0.460 | 0.362 | 0.276 |

Least-squares fit for n = 8..64: `t(n) = 4.700 ms + 0.1851 ms * n`. The ridge
where the fixed weight pass equals the per-row compute is **25.4 rows**; at 64
rows 67% of the time is the linear (compute) term. Per-row cost falls 5.5x from
n=1 to n=64.

The bandwidth side of n=1 is confirmed by the f16 run: `REBAR_RS_F16=1` gives
**0.624 ms vs 1.530 ms, 2.45x** for the same one-row step. Halving the weight
bytes nearly halves the step, so the single-row step is weight-traffic bound.
(At n>1 the f16 loader falls back to per-row matvec, so the curve beyond n=1 is
not comparable and is not used.)

This is the regime the finding describes, measured on the real model:
**n=1 bandwidth-bound, packed n>=32 compute-dominated** (per-row cost falling
toward the fitted slope of 0.185 ms).

## 3. Band-major verify is not free at small K

`verify_band / verify_token_major` = `t(K+1) / ((K+1) * t(1))` from the same curve:

| K | K+1 rows | band-major ms | token-major ms | ratio |
|---|---|---|---|---|
| 2 | 3 | 4.293 | 4.590 | **0.935** |
| 4 | 5 | 5.021 | 7.650 | 0.656 |
| 8 | 9 | 5.723 | 13.769 | 0.416 |

At K=2 band-major verification saves only 6% over running the rows one at a
time, because the packed matmat only engages its 16-token block at n>=16; a
3-row call falls back to the per-output-row tail. The finding's "best at K=2"
is the worst case in the real kernel. At K=8 the sharing is real (2.4x), but
acceptance has decayed by then.

## 4. Acceptance on real prompts (prompt-lookup draft, 128 generated tokens)

`acceptance.txt`, real decoder, parity against greedy checked for every run:

| prompt | text | K=2 | K=4 | K=8 |
|---|---|---|---|---|
| 0 | "how many contacts do i have / tool>" | 0.530 | 0.398 | 0.268 |
| 1 | JSON tool-call fragment | 0.250 | 0.150 | 0.092 |
| 2 | `def add(a, b): return` | 0.577 | 0.429 | 0.339 |
| 3 | English prose | 0.237 | 0.162 | 0.089 |
| 4 | repeated `abc` pattern | 0.400 | 0.271 | 0.184 |

Median alpha across all runs **0.268**. Parity was exact (`parity=true`) in
all 15 runs, so band-major verify plus longest-prefix commit is
correct on the real model. (The `tok_s` column in the file is 3-11 tok/s: the
host was at load ~70 and that number measures contention, not the decoder.
It is recorded but not used.)

The finding's prediction 3 says acceptance should be higher on structured
spans. For a prompt-lookup draft it is the opposite: the JSON fragment has the
lowest acceptance (0.25/0.15/0.09), code the highest (0.58/0.43/0.34). A
grammar draft could still invert that; this test says the zero-parameter lookup
draft does not.

## 5. Live gate

`gate-k4.txt`: the gate decides per iteration from the measured curve and an
acceptance EMA (enable iff `E(alpha_ema,K) * t(1) > t(K+1) + draft` and
`alpha_ema >= 0.4`).

- gate=regime: `gated_on=0` over 128 iterations (alpha on that prompt 0.15, and K=4 verify costs 3.3x one row); 267 tok/s.
- gate=always: alpha 0.150, 217 tok/s, parity true.
- gate=off: 255 tok/s.

Under the load those tok/s are noisy (one sample each), but they are consistent
with the projection in section 6: always-on speculation at alpha=0.15, K=4
projects to 0.39x, and the gate kept it off (gated_on=0). Parity true in both
speculative runs.

## 6. Substitutes, not multipliers: rows projection

`summary.json`, same measured curve, `E = (1-alpha^(K+1))/(1-alpha)` tokens per
iteration, draft cost `0.05*K*t(1)`. "Before packing" means the no-spec baseline
still pays one weight pass per row (`R * t(1)`); "after packing" means the
baseline is the packed call (`t(R)`, capped at 64 rows per band call).

| alpha | rows | K | before packing | after packing | gate after |
|---|---|---|---|---|---|
| 0.5 | 1 | 2 | 0.60 | 0.60 | off |
| 0.5 | 8 | 2 | 2.24 | 1.09 | on |
| 0.5 | 16 | 2 | 3.20 | 0.96 | off |
| 0.5 | 32 | 2 | 2.42 | 0.57 | off |
| 0.5 | 128 | 2 | 3.23 | **0.58** | off |
| 0.5 | 128 | 4 | 2.15 | 0.39 | off |
| 0.5 | 128 | 8 | 1.23 | 0.22 | off |
| 0.8 | 128 | 2 | 4.51 | 0.81 | off |
| 0.8 | 128 | 4 | 3.72 | 0.67 | off |
| 0.8 | 128 | 8 | 2.66 | 0.48 | off |

At R=128 the after-packing speedup is just `E/(K+1)` (0.58 at alpha=0.5, K=2),
independent of the noisy `t(1)`; that is exactly the finding's predicted ~0.6x
and it is <= 0.81 for every alpha/K tested. The gate flips off between R=8 and
R=16 at alpha=0.5, and is off by R=128 at alpha=0.8.

The before-packing column is >1 and grows with R, but that gain is row packing
of the verify rows, not speculation: the same packing applied to ordinary rows
is `t(1)/(t(64)/64) = 5.5x` here, and finding 01 gets it without accepting
draft tokens. That is the "substitutes, not multipliers" claim, confirmed.

## Verdict on the falsifiable predictions

1. **Band-major K=2 at alpha>=0.5 is >=1.5x; token-major <1x.** Half confirmed.
   Token-major is 0.58x at alpha=0.5 for any R. Band-major is 0.60x at R=1
   (rejected), 3.2x at R=128 before packing (confirmed), 0.58x after packing.
   The claim is only true for multi-session unpacked serving.
2. **After 8-row packing the same config is <=0.8x and the gate must flip off.**
   Confirmed at R=128: 0.58/0.39/0.22 at alpha=0.5 and 0.81/0.67/0.48 at
   alpha=0.8 (K=2 at alpha=0.8 is the single boundary case at 0.81). The gate
   flips off at R>=16 (alpha=0.5) and at R=128 (alpha=0.8).
3. **Grammar-state acceptance is higher on structured spans.** Not supported
   for the lookup draft (JSON was the worst prompt); a grammar draft is not
   tested here.
4. **A learned draft loses at this size.** Not tested (no learned draft was
   trained or loaded).

## Residual

- The band cap is 64 rows per call, so a 128-row serving step is two weight
  passes, not one. The cost model's 128-row single pass is not reachable
  without cross-session batching inside one band call, which this decoder does
  not have.
- n=1 takes the matvec path while n>=2 takes the transposed matmat path; they
  are different kernels, so `t(1)` is the honest speculation baseline but not a
  point on the same kernel curve. This is why the small-K verify ratio is poor.
- Single-thread CPU time is the stable regime measurement on this host. The
  8-thread wall numbers collected while load was ~70 are unusable; one earlier
  run in a quieter window measured prefill 0.053 ms/byte vs decode 0.217
  ms/byte (4.1x), i.e. packed rows reach the cost model's 8-thread compute floor
  (0.055 ms/row) almost exactly. That run is quoted with that caveat, not
  reproduced in the table.
- `t(1)` varied 1.53-2.76 ms between runs (frequency/contention), so any
  before-packing speedup that multiplies by `t(1)` moves with it. After-packing
  ratios at large R do not depend on it.
- Acceptance was measured with a prompt-lookup draft only, on 5 prompts, 128
  tokens, one seed each (greedy). Grammar drafting, tree verification and KV
  rollback cost are outside this test.
- The f16 regime probe is valid only at n=1: the f16 loader's batched path is
  per-row matvec, so f16 cannot test the packed regime.

## Files

- `cost-f32-t1.txt`, `cost-f16-t1.txt` - cost curves (single thread).
- `acceptance.txt` - per-prompt/K acceptance, parity.
- `gate-k4.txt` - live gate, always-on and off, plus projections.
- `bench-8thread.txt` - decoder bench, wall-clock under extreme load.
- `decode-model-rerun.txt` - cost model reproduced.
- `analyze.py`, `summary.json` - derivation of every speedup quoted above.
- `specgate.rs` - copy of `decoder-rs/src/bin/specgate.rs`.
