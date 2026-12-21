# Matched-state capacity: the PSD cone is not the special ingredient, the state size is

Date: 2026-12-21 (sixth cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## The pre-registered kill

Cycle 5 bracketed the permutation-independent capacity at `d = 32`: PSD
`[256, 512)`, Hebbian and least squares `[64, 128)`. The registered kill was:
*the claim that the degree-2 kernel, rather than the 32x state, buys the
capacity dies if a Hebbian read with `d_state = 1024` reaches the same
bracket.*

The PSD feature count at `d = 32` is `d(d+1)/2 = 528`, so the state-matched
Hebbian comparison is `M = 528` features, with `M = 1024` as the 2x-state
check the kill names.

## Method

`probe_matched_state.py` (23 s, exit 0, `results/matched_state.json`). All
reads are `Y = (Phi Phi^T) V` over `M` row-normalised features of the same
32-dimensional keys, optimised jointly with the values for diagonal
identification (Adam, 300 steps, `d_v = 32`), then tested on 10 random value
reassignments:

- `lin32`: `Phi(k) = k`, `M = 32`.
- `psd`: `Phi(k) = k k^T`, `M = 528`.
- `rff528`: `Phi(k) = exp(2 k.w_r - 1)`, `w_r ~ N(0, I)`, `M = 528`
  (positive random features of the exponential kernel; the orthant cone).
- `rff1024`: the same, `M = 1024` (2x the PSD state).

## Measured

| read (M) | N=128 perm-full / item | N=256 perm-full / item |
|---|---|---|
| lin32 (32) | 0.00 / 0.591 | 0.00 / 0.199 |
| psd (528) | 1.00 / 1.000 | **1.00 / 1.000** |
| rff528 (528) | 1.00 / 1.000 | 0.90 / 1.000 |
| rff1024 (1024) | 1.00 / 1.000 | **1.00 / 1.000** |

All diagonal accuracies are 1.000.

**The kill triggers.** At matched state (`M = 528`) the orthant random-feature
read reaches 0.90 perm-full at `N = 256` against PSD's 1.00, and a Hebbian
read with 1024 features reaches 1.00, i.e. the same `[256, 512)` bracket. The
capacity follows the feature dimension `M`, not the PSD cone: the plain 32-key
read fails at `N = 128` while every 528-feature read succeeds. The residual
0.10 gap at matched `M` is one optimised configuration and 10 permutations,
not a resolved difference.

This also re-explains cycle 5: PSD beat plain Hebbian because it had 16.5x the
feature dimension, and the resource-frontier table of cycle 1 already said
that capacity per stored float is constant across these reads.

## Lean check

`research/proofs/math-transformers/MathTransformerProofs/Basic.lean`, headless
`lake env lean` (Mathlib v4.38.0-rc2): **exit 0**.

- `exact_capacity_le_feature_dim`: for an `M`-feature linear read `F * W`
  storing `N` independent value patterns (`(F * W).rank = N`), `N <= M`. This
  is the formal version of "state size, not input width or cone, bounds
  capacity", via `rank_mul_le_left` and `rank_le_card_width`.

Together with the earlier `psd_kernel_posSemidef`, `trace_sq_le_card_mul_frobenius`
and `welch_algebra`, the file now checks the kernel identity, the Welch step,
and the feature-dimension capacity bound.

## Falsifiable prediction and kill criterion

**Prediction.** Permutation-independent capacity is linear in the feature
count `M` for all three feature families: `rff528` at `N = 512` should be about
0.6 perm-full, like PSD at 512.

**Kill.** Kill the state-size explanation if `rff528` at `N = 256` is at least
as good as `rff1024` (then the kernel geometry, not `M`, would be doing the
work); kill the PSD line if `M = 528` orthant features match PSD at `N = 512`
and the carry needle criterion still fails.

## Assumptions and limits

- One optimised configuration per (read, N), 10 permutations; the brackets are
  lower bounds for existence and the `N = 256` differences are not resolved.
- `rff528`/`rff1024` use a fixed `beta = 2` and one random feature draw; the
  kernel bandwidth is not tuned, so their measured capacity may be pessimistic.
- `d_v = 32` and unit-norm values throughout.

## Measured / modeled / open

- **Measured:** at `d = 32`, `M = 528` features give perm-independent
  `N = 256` for PSD (1.00) and orthant RFF (0.90); `M = 1024` RFF gives 1.00;
  the plain 32-key read fails at 128. Lean `exact_capacity_le_feature_dim`
  exits 0.
- **Modeled:** capacity is bounded by feature dimension for exact reads; the
  `O(d^2)` upper bound for the permutation-independent notion.
- **Open:** whether the 0.10 PSD-vs-RFF gap at matched `M` survives more
  configurations and tuned bandwidths; the matched-state behaviour at
  `N = 512`; whether any of this transfers to a trained carry.
