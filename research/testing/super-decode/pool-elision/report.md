# Finding 15 validation - pool elision and distillation on the real Rebar 3.08M arm

**Date:** 2026-12-20. **Finding:** `research/findings/2026-12/super-decode/15-pool-elision-distillation.md`.
**Checkpoint:** `models/rebar-intent-v3d.pt` (3,079,826 parameters; pool 790,528 = 25.67%).
**Harnesses:** `pool_elision_bench.py` (torch arm) and `rust_pool_bench.py` (served decoder) in this
directory. CPU only, no GPU, no model server. PyTorch 2.15.0+cpu, 1 thread.
The box is shared and was loaded (load average 40-50 during these runs), so absolute times move
by up to 2x between runs; ratios are interleaved or CPU-time based, and the spread is reported.

## Verdicts

| # | Claim in finding 15 | Measured here | Verdict |
|---|---|---|---|
| P1 | fused two-expert kernel beats the pool by >=1.5x, bit-comparable | bit-identical output; **1.15x** pool time in torch; Rust grouped path 1.5x prefill CPU vs dense, but the shipped decoder already uses it | **exact, speed not met in torch** |
| P2 | h128 student KL < 0.005, not faster than fused pool | h64 student KL **0.115** (KL-fitted) / 0.126 (MSE), and 23.9x faster than the pool | **not met at h64** (h128 not run) |
| P3 | Rust pool share lower than 56.1% | pool segment **38-42%** of the Rust decode step; removing it speeds decode **~2x** | **supported** |
| C1 | pool 56.1% of decode CPU | torch: removal gives 54% (29.22 -> 13.43 ms/tile); Rust segment 38-42% | **partly (torch yes, Rust lower)** |
| C2 | best cheap map is equal mean of the 2 routed experts, KL 0.0132 | **0.0155**, top-1 0.9569 | **reproduced (same order)** |
| C3 | one expert is far worse than the routed mix | top-1 routed expert **0.0161** ~ routed mix 0.0155; a *fixed* expert is far worse (best e2 0.1629, e0 0.3255) | **not reproduced for top-1; true for fixed** |
| C4 | per-layer least-squares map KL 0.0476 | 0.0903 (MSE fit) / 0.0766 (KL fit) | **not reproduced (1.6-1.9x worse)** |
| C5 | distilled SwiGLU student KL 0.0189 | 0.1264 (MSE) / 0.1152 (KL) | **not reproduced (6x worse)** |
| C6 | elision does not reach parity | best 0.0155 vs 6e-6 all-f16 and a 0.001 gate: 15x above the gate | **supported** |

The finding's central conclusion - attack the pool as a kernel, not an architecture - is
**half right**. Exact fusion is free in quality and bit-identical, but its speed win is small
(1.15x pool in torch) because a 64-row pool is weight-bandwidth-bound, not row-bound. The
larger speed lever is elision, and it misses a 0.001 KL gate by 15x. The sharpest new result:
the router's *selection* matters (a fixed expert is 10x worse) but its *mixture weights* do
not - top-1 alone matches the 2-expert weighted mix at half the expert work.

## 1. Quality on held-out texts (torch arm)

Reference is the unmodified arm on the 11 TEST texts (the measured-structure probe set, so
the numbers are comparable with the finding). KL is mean over positions then over texts.
Every fitted variant was fitted on 10 disjoint TRAIN texts only; TEST was never used to fit
or to select a hyperparameter.

| Variant | Params | KL | top-1 | KL max |
|---|---|---|---|---|
| pool off (gate 0) | 0 | 0.19100 | 0.8200 | 0.5159 |
| fixed expert 0 | 128x1024 + 512x128 | 0.32548 | 0.7793 | 0.6701 |
| fixed expert 1 | " | 0.94080 | 0.6824 | 4.5082 |
| fixed expert 2 | " | 0.16294 | 0.8610 | 0.4306 |
| fixed expert 3 | " | 1.22388 | 0.6754 | 3.9100 |
| single routed expert (top-1) | 1 expert | **0.01614** | 0.9482 | 0.0307 |
| mean of all 4 experts | 4 experts | 0.19044 | 0.8301 | 0.7640 |
| equal mean of 2 routed experts | 2 experts | **0.01546** | 0.9569 | 0.0476 |
| linear map, MSE fit | 131,072 | 0.09027 | 0.8755 | 0.2125 |
| linear map, KL fit | 131,072 | 0.07663 | 0.8881 | 0.1860 |
| SwiGLU student h64, MSE fit | 196,608 | 0.12644 | 0.8719 | 0.3353 |
| SwiGLU student h64, KL fit | 196,608 | 0.11516 | 0.8791 | 0.3310 |
| row-packed exact ("fused") | 790,528 | **0** (bit-identical) | 1.0000 | 0 |

- **Equal mean of the routed two reproduces the finding** (0.0155 vs 0.0132); it is the best
  cheap map. Pool-output MSE on TEST: linear 3.18e-4, student 9.07e-4 - the 24.5k-parameter
  student generalises *worse* than the 16k linear map, i.e. it overfits 10 texts.
- **The router claim needs splitting.** Top-1 routed expert (0.0161) is as good as the
  weighted 2-expert mix (0.0155), so the mixture weights are nearly free to drop. But a
  *fixed* expert is terrible (0.163-1.224), so the router's choice is doing real work. The
  finding's "single expert 0.364" is closest to fixed expert 0 (0.325), which suggests it
  measured a fixed expert rather than the routed argmax.
- **Mean of all 4 (0.1904) is as bad as removing the pool (0.1910):** averaging cancels the
  routed signal instead of approximating it.
- **The student does not reproduce.** 0.115 is 6x the finding's 0.0189. I cannot tell what
  training the finding used; under a disjoint fit/eval split with either an MSE-on-pool-output
  or a final-logit KL objective it is far worse. Fitting and evaluating on the same texts
  would be the easy way to reach 0.019, and is exactly what this test does not do.
- **No variant reaches 0.001.** Best elision (0.0155) is 15x above it and ~2,500x above the
  all-f16 parity KL (6e-6).

## 2. Speed (torch arm, 1 thread, process CPU time)

Pool time is 32 real pool calls (8 layers x 4 chunks of 64 rows); end-to-end is a stateful
64-byte-tile decode loop with the variant installed. Ratios are within interleaved rounds;
absolute milliseconds move with host load.

| Variant | pool ms / 32 calls | pool speedup | e2e ms/tile | e2e speedup |
|---|---|---|---|---|
| full (shipped) | 53.92 | 1.00 | 29.22 | 1.00 |
| row-packed exact (fused) | 46.81 | 1.15 | 24.29 | 1.20 |
| equal mean routed 2 | 46.61 | 1.16 | 28.69 | 1.02 |
| single top-1 expert | 26.26 | **2.05** | - | - |
| SwiGLU student h64 | 2.26 | **23.9** | 13.34 | 2.19 |
| linear map | 1.21 | 44.4 | - | - |
| pool off | 0.07 | 779 | 13.43 | **2.18** |

- **Fusion is exact but not 1.5x.** The row-packed pool produces bit-identical output
  (`max|d| = 0`, `torch.equal` true) and saves only 13%. At 64 rows the pool streams each
  expert's 768 KB of weights; halving the rows barely changes the bytes, so it is
  weight-bandwidth-bound. This is the same lesson as finding 01 (kernel shape, not count)
  applied to the pool.
- **The real speed levers are fewer experts or a smaller map.** One routed expert is 2.05x
  with KL 0.0161; the student is 23.9x with KL 0.115.
- Removing the pool entirely gives 2.18x end-to-end, so the pool is ~54% of torch decode
  time, consistent with the finding's 56.1%.

## 3. Rust served decoder (real port, CPU only)

`RB_THREADS=1`, 200 decode tokens, 256-byte prefill. Logits are compared bit for bit against
the shipped configuration. `bench cpu` is child CPU time of the whole `bench 256 16` process
(prefill-dominated); `decode cpu` is child CPU time of `logits --bench 200`.

| Config | pool us/token | pool share of step | decode cpu (s) | bench cpu (s) |
|---|---|---|---|---|
| default (group+batch) | 570 | 37.8% | 0.1164 | **0.1401** |
| `RB_POOL_GROUP=0` | 400 | 42.0% | 0.1492 | 0.2161 |
| `RB_MOE_BATCH=0` | 476 | 38.4% | 0.1308 | 0.1408 |
| both off ("dense") | 448 | 39.5% | 0.1479 | 0.2204 |
| `RB_SKIP=1` (pool off) | 0 | 0% | **0.0607** | 0.0855 |

- **Logits: `nogroup`, `nobatch` and `dense` are bit-identical to default** (KL 0, top-1 1.0,
  max |dlogit| 0 over 3 texts). The fused paths do not change the answer.
- **Pool off costs KL 0.1834, top-1 0.7894** (3 texts) - the same elision cost as torch
  (0.1910).
- **Pool share on the Rust path is 38-42% of the step**, below the finding's 56.1%;
  removing the pool halves decode CPU (0.116 -> 0.061) and roughly halves wall time
  (204 -> 102 ms per 200 tokens at best). The within-step segment share is the lower bound;
  the removal speedup is the upper bound because the pool's weight traffic also evicts
  cache used by other segments. Either way P3 holds: torch's 56% includes per-op dispatch.
- **Fusion helps prefill, not decode.** At decode batch 1 the grouped path is not entered
  (`n > 1` required), so the four configs run identical code - their decode spread
  (0.116-0.149 s) is the noise floor. On the prefill-dominated bench, group+batch is
  0.140 s vs 0.220 s dense (**1.57x**), with grouping the main term (0.140 vs 0.216) and
  batching within noise (0.140 vs 0.141 here; 0.159 vs 0.183 in an earlier 5-run set).

## 4. Method and anti-leakage

- TRAIN (10 texts) and TEST (11 texts) are disjoint. Linear maps and students are fitted on
  TRAIN captures and, for the KL variants, on TRAIN final logits. TEST texts are only
  evaluated. Hyperparameters (ridge 1e-4, h=64, 1200 MSE steps, 100 KL steps at lr 1e-4) were
  fixed before the TEST evaluation; the KL learning rate was chosen by TRAIN KL only
  (3e-5 / 1e-4 / 3e-4 after 30 steps: 0.0653 / 0.0428 / 0.1573).
- The seven fixed-expert rows and the four Rust configs are controls, not fits.
- No training of the arm, no answer lookup, no model server, no GPU.

## 5. Commands and exits

From `/data/agent-work/wt-test-superdecode-pool` (worktree of `master` on branch
`test/superdecode-pool`):

| Command | Exit |
|---|---|
| `git worktree add -b test/superdecode-pool /data/agent-work/wt-test-superdecode-pool master` | 0 |
| `cd decoder-rs && CARGO_TARGET_DIR=/data/agent-work/tmp/pool-target cargo build --release --bins` (46.3 s) | 0 |
| `REBAR_INTENT_CKPT=.../models/rebar-intent-v3d.pt TMPDIR=/data/agent-work/tmp .venv/bin/python research/testing/super-decode/pool-elision/pool_elision_bench.py` | 0 |
| `REBAR_RS_DUMP=.../models/rebar-intent-v3d.pt.rs.bin REBAR_RS_BIN_DIR=/data/agent-work/tmp/pool-target/release TMPDIR=/data/agent-work/tmp .venv/bin/python research/testing/super-decode/pool-elision/rust_pool_bench.py` | 0 |

`.venv` and the checkpoint files are untracked artifacts of the main checkout, so they are
referenced by path, not copied. The Rust dump is likewise untracked (`REBAR_RS_DUMP`).

## 6. Residual

- The box was loaded (load 40-50): absolute timings are indicative, ratios are the claim.
  The end-to-end elision speedup has roughly +-20% uncertainty; the pool microbench is tighter.
- One checkpoint and 11 held-out texts; KL has no confidence interval here.
- The h128 student (P2) was not run. h64 is already 6x off the finding's number, so I
  would not expect h128 to reach 0.005, but that is an extrapolation, not a measurement.
- The student was trained on 10 texts and overfits (TEST pool MSE worse than the linear map).
  A bigger TRAIN set would give the student a fairer shot; the finding's 0.0189 may rest on one.
- The fused kernel tested in Rust is the existing `pool_group`/`moe_batch` path, not a new
  single-dispatch kernel (w1 + activation + w2 in one job). At decode batch 1 no grouping is
  possible, so a new fused kernel could at most remove the two matvec dispatches per layer.
- The Rust dump is the port's own f32 conversion; its pool-off KL is a cross-check of the
  torch number, not an identity.
