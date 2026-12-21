# Testing second-moment attention: whitening on the real 3.08M Rebar arm

Date: 2026-12-21. Finding under test:
[second-moment-attention.md](../../../findings/2026-12/math-transformers/second-moment-attention.md)
(commit `ff5233c0`). Arm: `rebar-intent-v3d.pt`, 3,079,826 parameters (the finding's
3.08M), d128/8L/4H/hd32, window 128. Worktree `/data/agent-work/wt-test-math-whitening`,
branch `test/math-whitening`. CPU only, no model server, no GPU.

Environment: `torch 2.15.0+cpu` from `/home/eclipse/Documents/GitHub/rebar/.venv`,
8 threads, 16-core box under heavy external load (load average 22-40
through the run; timings below are affected, correctness is not).

## 0. Reproduction of the finding's measured numbers

`probe_arm_keys.py` (44 s, exit 0), 4 files x 400 bytes, post-RoPE:

| layer | k-cond | k-aniso | k-PR | q-cond | q-aniso | q-PR |
|---|---|---|---|---|---|---|
| 0 | 500.80 | 2.33 | 13.84 | 664.31 | 2.24 | 14.33 |
| 7 | 218.72 | 2.59 | 12.56 | 363.52 | 3.52 | 9.33 |

Range over 8 layers: keys A 2.33-2.69, PR 12.03-13.84; queries A 2.24-3.52,
PR 9.33-14.33; condition numbers 197-501 (keys), 317-664 (queries). Every
number matches the finding's table.

`probe_ce_ablation.py` (63 s, exit 0), zero-shot next-byte CE on 2.4 kB:

| variant | CE | delta | finding |
|---|---|---|---|
| base | 8.7062 | - | 8.7062 |
| Mahalanobis (whiten q and k) | 8.6777 | -0.0285 | -0.0285 |
| whitening + row temperature match | 8.2555 | -0.4507 | -0.4507 |
| query-only whitening | 8.4739 | -0.2323 | -0.2323 |
| best global temperature (1.5x) | 8.3934 | -0.3128 | -0.3128 |

One discrepancy with the finding's table: it labels the `-0.2323` row
"query-only / key-only whitening", but `probe_ce_ablation.py` only runs
`qwhite`; there is no key-only variant in the code.

## 1. Capacity at the arm's *measured* spectrum

`probe_capacity_arm.py` (51 s, exit 0). The prototype capacity probe used
synthetic power-law spectra; this one measures the arm's per-head covariance
eigenvalues (mean spectrum A_key 2.09, A_query 3.15) and runs the same
identification experiment with exactly that spectrum. Unit keys from the
measured covariance, random unit values, d=dv=32, 8 seeds, top-1
identification of the stored value for q=k_j:

| T | d1 acc | d2 acc | d2w acc | coh | coh whitened |
|---|---|---|---|---|---|
| 128 | 0.243 | 0.937 | 0.997 | 0.0592 | 0.0356 |
| 512 | 0.022 | 0.274 | 0.765 | 0.0605 | 0.0354 |

At the arm's real anisotropy the degree-2 read is 12.5x the degree-1
identification rate at T=512 (0.274 vs 0.022) and whitening lifts it to
0.765 (35x degree-1). The interference reduction from whitening is 1.71x,
smaller than A=2.0 because unit-normalised keys are not exactly the
covariance model - the identification gain is much larger than A because it
is measured at the capacity edge, where accuracy is very sensitive to
interference.

## 2. Lean and numerical parity

`lake env lean MathTransformerProofs/Basic.lean` in this worktree: **exit 0**
(2m24s). The `.lake` Mathlib cache had been deleted from the main checkout
between sessions, so the 7.8G cache was copied from the sibling worktree
`/data/agent-work/wt-math-transformers` first; the proof itself is unchanged.

`parity_lean.py` (exit 0, `results/parity_lean.json`): both Lean statements
hold numerically on the tensors the experiment uses -
`psd_feature_identity` max abs error 1.2e-14, PSD read equals the squared
kernel read to 5.5e-4, the Cauchy-Schwarz bound has non-negative slack,
`A >= 1`, A=1 exactly for isotropic, and whitening drives A from 2.02 to 1.0
(1.0034 with the production ridge 1e-3).

## 3. M1: matched 1k-step arms

`train_whitening.py` + `run_training.sh`, 1k steps, T=128, B=2, AdamW
(lr 1e-4, cosine with 20-step warmup, weight decay 0.01; the 32 temperature
scalars use lr 1e-2), identical init (the shipped arm), identical batch stream
per seed (`batches/seed0_T128_B2_S1000.pt`), identical val windows.
Parameter counts: `base` and `white` are 3,079,826; `base_temp` and
`white_temp` add the 32 per-(layer, head) temperature scalars (3,079,858), so
the paired comparison `base_temp` vs `white_temp` is exactly matched.
Held-out CE is on 64 windows (8 kB) of the corpus val split, covariance
frozen in eval.

| arm | temperature | val CE | BPB | PPL | train-window CE |
|---|---|---|---|---|---|
| base | no | 1.5152 | 2.1860 | 4.550 | 1.3200 |
| base_temp | learned per head | 1.5145 | 2.1849 | 4.547 | 1.3189 |
| white | no | 1.9122 | 2.7588 | 6.768 | 1.6992 |
| white_temp | learned per head | 1.8672 | 2.6939 | 6.470 | 1.6538 |
| white_temp, seed 1 | learned per head | 1.8994 | 2.7403 | 6.682 | - |
| white_temp, seed 2 | learned per head | 1.8722 | 2.7011 | 6.503 | - |
| base_temp, seed 1 | learned per head | 1.5231 | 2.1974 | 4.586 | - |
| base_temp, seed 2 | learned per head | 1.5304 | 2.2078 | 4.620 | - |

2x2 factorial (seed 0): whitening main effect **+0.3749 nats** (worse),
temperature main effect -0.0229, interaction -0.0442.

Primary M1 statistic (white_temp vs base_temp): **-23.29%**, i.e. whitening
makes held-out CE 23% worse, not better. The learned temperature does almost
nothing once the weights are trained (base_temp vs base: +0.0005 relative),
because the model's own q/k weights absorb the score scale during training -
which is exactly what the zero-shot calibration decomposition in section 4
suggests. Whitening without a temperature is worse still (1.9122 vs 1.5145
for the plain-temperature baseline).

The whitened arm's running key covariance at the end of training has
A = 2.59 mean (1.49-5.54) for white_temp and 2.43 (1.49-5.81) for white:
1k steps of training did not collapse the anisotropy to 1.5, so the
anisotropy the finding measured is still there - whitening just does not
help the loss.


## 4. Calibration decomposition

Zero-shot next-byte CE on the same 2.4 kB, `probe_ce_decomp.py` (exit 0).
The new rows are `maha@T`: whiten q and k, then multiply the scores by one
global temperature T.

| variant | CE | delta |
|---|---|---|
| base | 8.7062 | - |
| whiten q,k only (maha) | 8.6777 | -0.0285 |
| base x best global T (1.5x) | 8.3934 | -0.3128 |
| whiten + per-row T match (maha_t) | 8.2555 | -0.4507 |
| **whiten + best global T (2.5x)** | **8.2173** | **-0.4888** |
| whiten q only | 8.4739 | -0.2323 |
| whiten k only | 8.4739 | -0.2323 |

Reading: the whitening direction alone is worth -0.03 nats, 6% of the
`maha_t` gain. One global temperature on the whitened scores recovers
-0.49, i.e. more than the per-row matched variant. The -5.2% zero-shot
result is therefore a score-scale recalibration, not a capacity gain:
whitening shrinks the score scale (best T moves 1.5 -> 2.5) and the softmax
sharpness is what improves CE. q-only and k-only whitening are identical
because W is symmetric and `(qW)k^T = q(kW)^T` - the invariance to which side
is whitened is itself evidence that the effect is a global scale, not a
change in the geometry of the query-key interaction.


## 5. Kill criteria

**M1 (whitening): KILLED.** Both pre-registered clauses fail at seed 0.
- Primary: whitened+learned temperature improves held-out CE by -23.29%
  (it is 23% worse); the kill is < 1% improvement.
- Clause 2: whitening without a learned temperature (1.9122) loses to the
  plain temperature baseline (1.5145).

**M2 (PSD carry at 2 layers): NOT TESTED on the arm.** The intervention is a
real architecture change - the pooled carry summaries become a second-moment
state and the block read becomes q^T S q - and it needs retraining and a
needle eval. On this CPU-only, heavily loaded box a single 1k-step arm of the
*unmodified* model already took 777-2770 s, and the PSD read is d^3 against
d^2 per read (32x the read cost at d=32, 32x the state floats), so a trained
2-layer PSD-carry arm plus a needle baseline is a multi-hour job that was not
feasible in this session. What was measured instead:
- capacity at the arm's real spectrum (section 1): the PSD read is 12.5x the
  first-moment identification rate at T=512, whitening lifts it to 35x;
- the post-1k-step key anisotropy stays at A = 2.43-2.59 mean (section 3),
  so the M2 clause "trained A < 1.5" is not triggered - there is still
  anisotropy to whiten, and the needle-gain clause is simply unmeasured.

The M2 prediction therefore remains **open**, with the capacity premise
supported and the needle effect unmeasured.


## 6. What was not done (residual)

- **Seeds.** The 2x2 factorial is seed 0 only. Three seeds of the primary pair were run: white_temp - base_temp =
+0.3528, +0.3763, +0.3419 nats, mean **+0.3570**, sd 0.0176 (white_temp is
worse in every seed). The `base` and `white` cells are seed 0 only.
- **M2 on the arm.** No PSD carry, no needle eval; see section 5.
- **Corpus/objective.** Training is byte-LM fine-tuning of an SFT arm on
  `/data/ornith-byte/corpus` (19.6 MB train, 420 kB val), not the intent task.
  1k steps, one corpus, one arm size.
- **Whitening estimator.** Running per-head covariance over all attention
  keys (sinks + window buffer + in-tile), EMA momentum 0.9, detached,
  relative ridge 1e-3, applied to q and k. A different estimator or ridge
  could change magnitudes, though not the sign at 23%.
- **Step-0 eval** of the whitened arms is invalid (the covariance buffer is
  empty before the first training update) and is excluded from the deltas.
- **Compute.** CPU only, 8 threads, external load average 35-40 for most of
  the run; wall times are inflated and not comparable to an idle box.


## 7. Commands

All run from the worktree root unless noted.

| # | command | exit | time |
|---|---|---|---|
| 1 | `python3 research/prototypes/math-transformers/probe_arm_keys.py` | 0 | 44 s |
| 2 | `python3 research/prototypes/math-transformers/probe_ce_ablation.py` | 0 | 63 s |
| 3 | `python3 whiten_test.py` (13 tests, from `research/testing/math-transformers/whitening`) | 0 | 0.3 s |
| 4 | `python3 probe_capacity_arm.py` | 0 | 51 s |
| 5 | `lake env lean MathTransformerProofs/Basic.lean` (from `research/proofs/math-transformers`, `PATH=$HOME/.elan/bin:$PATH`) | 0 | 2m24s |
| 6 | `python3 parity_lean.py` | 0 | 1 s |
| 7 | `python3 probe_ce_decomp.py` | 0 | ~2 min (4 threads) |
| 8 | `./run_training.sh` (8 queued arms) | 0 | 1h31m, 8 arms (04:59-06:30 local) |
| 9 | `python3 analyse.py` | 0 | 1 s |

The Lean toolchain is `~/.elan/bin` (not on PATH by default) and the Mathlib
cache had to be copied from `/data/agent-work/wt-math-transformers` because
the main checkout's `.lake` was deleted between sessions.

