# Math-transformers: synthesis (2026-12-21)

Ten research cycles in one day, all CPU-only, one thread, on the shipped Rebar
intent arm (3.08M parameters) or in counted numerical experiments at its head
geometry (`d = d_v = 32`, `hd = 32`). Every cycle has a fresh arXiv ingestion
(five to thirteen passes), a Lean-checked statement, and an executable probe.
This file is the consolidated state; each cycle's detail is in its own file.

## Findings

| # | File | Outcome |
|---|---|---|
| 1 | [second-moment-attention.md](second-moment-attention.md) | PSD memory capacity 16x at fixed key width, 2x worse per float; whitening bound; **M1 whitening later killed on the arm** |
| 2 | [tropical-memory-obstruction.md](tropical-memory-obstruction.md) | max-plus / LSE fast-weight carries falsified (cosine 0.009 / 0.003 on real KV) |
| 3 | [capacity-frontier.md](capacity-frontier.md) | diagonal identification capacity >= d^2; arm key coherence 2.5x the Welch floor |
| 4 | [needle-carry-headroom.md](needle-carry-headroom.md) | carry contributes nothing (far = absent); local access worth 1.15 nats; readout is the bottleneck |
| 5 | [perm-capacity.md](perm-capacity.md) | permutation-independent capacity: PSD [256,512), Hebbian [64,128) |
| 6 | [matched-state-capacity.md](matched-state-capacity.md) | at N=256 capacity follows feature dimension, not the PSD cone |
| 7 | [matched-state-at-512.md](matched-state-at-512.md) | at N=512 the orthant read collapses, PSD holds 0.2-0.6, M=1024 restores 0.9 |
| 8 | [matched-state-bandwidth.md](matched-state-bandwidth.md) | bandwidth sweep: orthant 0.00 at N=512 for beta 0.5-4; PSD three-seed mean 0.233 |
| 9 | [learned-bandwidth.md](learned-bandwidth.md) | learned per-dim bandwidth orthant 0.40 vs PSD nine-seed mean 0.278: tie |
| 10 | [error-correcting-carry.md](error-correcting-carry.md), [preconditioner-obstruction.md](preconditioner-obstruction.md), [learned-precond.md](learned-precond.md) | RLS writes attain the capacity bound; every cheap preconditioner fails; **line closed** |
| 11 | [m2-decision.md](m2-decision.md) | M2 as specified dropped; only trained read-and-store survives |

## Corrected resource accounting

The PSD read in the probes is the `d^2 = 1024` entrywise feature vector
`k k^T`, whose span has dimension `d(d+1)/2 = 528`. Earlier notes wrote
`M = 528` as the stored feature count; the correct statement is:

- stored entries: `d^2 = 1024`, effective rank `528`;
- state per head: `1024 * d_v = 32,768` floats (not 16,896);
- the matched comparisons against `rff528` are at matched **effective rank**,
  not matched stored floats;
- the full inverse covariance of the error-correcting write is
  `1024 x 1024 = 1,048,576` floats per head, about 134 MB across 4 heads and
  8 layers.

Capacity conclusions are unchanged (redundant symmetric entries carry no
information); the resource frontier is 2x less favourable to PSD than the
earlier notes implied, and the error-correcting carry is correspondingly more
clearly undeployable.

## Measured headlines

- Real-arm KV, 76,160 samples: softmax 1.000, PSD 0.683, PSD+value whitening
  0.708, Hebbian 0.540, max-plus 0.009, LSE 0.003 (cosine to stored value).
- Permutation-independent capacity at `d = 32`: PSD [256,512), Hebbian and
  least squares [64,128); diagonal notion >= 1024 for all.
- Matched state `M = 528`, `N = 256`: PSD 1.00, orthant 1.00 (tuned bandwidth),
  so state size explains the cycle-5 gap there; at `N = 512` orthant is 0.00
  and PSD 0.1-0.5.
- Learned bandwidth closes the cone gap: 0.40 versus PSD mean 0.278.
- Error-correcting write: exact LS and RLS 1.00 at `N = 512` versus Hebbian
  0.278 mean; block-diagonal 8/32/64, truncated rank 64/128+diag, diagonal and
  learned rank-6+diag all 0.00.
- Carry needle: far 14.974 versus absent 14.956, local 13.826; needle attention
  mass 0.5% even when local.
- Whitening on the arm (dedicated test): +0.3570 nats, sd 0.0176, 3 seeds -
  killed.

## Closed lines

1. Whitening of attention scores (M1): killed on the arm; the zero-shot gain
   was score-scale recalibration.
2. Store-only whitened PSD carry (M2 as specified): dropped.
3. Tropical / max-plus / LSE fast-weight carry: falsified.
4. Error-correcting carry with any cheap preconditioner: closed.
5. The PSD cone as the special ingredient: not supported once bandwidth is
   learned.

## Open

- Trained read-and-store carry: must lift last-block needle mass above 20%
  and CE by >= 2 nats; kill below 5% or 0.5 nats. Needs a ~2 h matched-arm run.
- A learned structured preconditioner that is not a truncation and stays
  under 4k floats: 0.5 perm-full target, currently 0.00.
- Three-seed learned bandwidth to confirm the cone tie.
- The exact permutation-independent capacity in the [64,256) gap.
- Whether any capacity result transfers to the carry's needle CE.

## Lean inventory (all headless, exit 0)

`research/proofs/math-transformers/MathTransformerProofs/`

- `Basic.lean`: `psd_feature_identity`, `interference_minimised_by_isotropic`,
  `trace_sq_le_card_mul_frobenius`, `welch_algebra`, `psd_kernel_posSemidef`,
  `exact_capacity_le_feature_dim`, `orthant_feature_tendsto_one`
- `Tropical.lean`: `isGreatest_of_forall_le`, `maxplus_score_ne_dot`
- `Attain.lean`: `exact_capacity_attained`
- `Contraction.lean`: `error_contract`, `gain_lt_one`

`lake build` of the whole library was verified exit 0 when the machine was
idle; individual modules have been rechecked exit 0 since. Under a load
average near 27 a single Mathlib import can exceed 1200 s, which is why some
cycles' Lean edits were moved into short modules or reverted rather than left
unverified.

## Measured / modeled / open

- **Measured:** every number in the headlines above, on the real arm or in
  counted experiments.
- **Modeled:** the Welch bound (core step and final algebra Lean-checked, the
  Gram bookkeeping not), the `O(d^2)` identification upper bound (quoted), the
  spectral-closeness requirement for a deployable error-correcting write.
- **Open:** the five items in Open.
