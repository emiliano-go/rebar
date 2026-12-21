# Capacity frontier at d=32: Welch floor, arm geometry, and what the read can identify

Date: 2026-12-21 (third cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment or on the
shipped arm; **modeled** = follows from the stated math but was not measured;
**open** = not settled.

## Hypothesis

Fixed-state associative memories are usually argued to be capacity-limited
around the key width `d`. If instead the identification capacity of a `d x d_v`
state is genuinely superlinear (arXiv 2612.03155: exact capacity `d`,
identification `Omega(d^{3/2})` with an `O(d^2)` counting upper bound), then the
carry of the arm could hold hundreds of associations instead of 32 at the same
state size, which is a large-gain mechanism for long-context recall.

## Math

**Welch bound.** For `T` unit vectors `u_i` in `R^d` with Gram matrix
`G_ij = u_i . u_j` and coherence `mu = max_{i != j} |G_ij|`,

    mu^2 >= (T - d) / (d (T - 1)).

The proof is three lines once the Gram matrix is in hand. `G` is positive
semidefinite of rank at most `d`, `tr G = T`, so
`tr(G^2) = ||G||_F^2 >= (tr G)^2 / d = T^2 / d`. On the other hand
`||G||_F^2 = T + sum_{i != j} G_ij^2 <= T + T(T-1) mu^2`. Combining gives the
bound. The load-bearing inequality `(sum_a S_aa)^2 <= d * sum_ab S_ab^2` is
formalised and checked in Lean (below).

**Arm keys against the floor.** For keys with covariance eigenvalues `lam`,
`E[(k_i . k_j)^2] = tr(Sigma^2)/d^2` for independent pairs, while `tr Sigma = d`
because the head keys are RMS-normalised. The measured anisotropy factor
`A = d tr(Sigma^2)/(tr Sigma)^2` of the shipped arm is 2.33-2.69, so its keys
sit at `E[mu^2] = A/d = 0.073-0.084`, against the asymptotic Welch floor
`1/d = 0.031`. The arm's keys are about 2.5x less packed than optimal, at every
`T`; this is the same anisotropy the whitening note measured, seen from the
packing side.

## Numerical experiment: what a read can actually identify

`probe_capacity_frontier.py` (64 s for the main sweep, 1 thread, exit 0;
`results/capacity_frontier.json`). Keys `K` (`N x 32`) and values `V` (`N x 32`)
are free parameters, rows normalised, scores cosine, objective the N-way
identification cross-entropy, Adam 500 steps, `d = 32`. Reads: Hebbian `C`,
PSD `C o C`, least-squares `C (C + eps I)^{-1}`, and two heads of width 16.
Capacity is reported as the largest `N` with top-1 identification accuracy 1.0
on every stored item; the margin `gamma` is the worst-case correct-minus-best-wrong
cosine.

| N | Hebbian | PSD | least squares | 2 heads |
|---|---|---|---|---|
| 128 | 0.691 | **0.780** | 0.690 | 0.686 |
| 192 | 0.651 | 0.733 | 0.669 | 0.645 |
| 256 | 0.639 | 0.694 | 0.643 | 0.618 |
| 384 | 0.606 | 0.636 | 0.602 | 0.608 |
| 512 | 0.601 | 0.604 | 0.589 | 0.587 |
| 768 | 0.570 | 0.570 | - | - |
| 1024 | 0.551 | 0.537 | - | - |

**Measured:** every read identifies perfectly up to `N = 1024 = d^2`, with a
positive margin (0.54-0.55 at the top). So the *diagonal* identification
capacity of a `d x d_v` state at `d = 32` is at least `d^2`, 32x the exact
capacity `d` and 5.6x the constructive `d^{3/2}` lower bound. The four reads are
within 0.1 of each other at `N = 512`; PSD is best at small `N` (0.780 vs 0.691
at `N = 128`), and the ordering has closed by `N = 512`.

The important caveat is the one the capacity paper already makes: my
experiment measures identification for *one* assignment of values to keys. The
paper's permutation-independent capacity requires retrieval under *every*
assignment, and that is where the `O(d^2)` upper bound lives. The measured
result therefore brackets the problem from below: the `d^2` ceiling is a
property of the all-assignments requirement, not of the read kernel, since the
same reads reach `d^2` for a fixed assignment. This is a precise separation of
the two notions, not a claim that the arm can store 1024 associations.

## Lean check

`research/proofs/math-transformers/MathTransformerProofs/Basic.lean`, compiled
headless with `lake env lean MathTransformerProofs/Basic.lean` (Mathlib
v4.38.0-rc2): **exit 0**.

- `trace_sq_le_card_mul_frobenius`: for `S : Fin d -> Fin d -> R`,
  `(sum_a S_aa)^2 <= d * sum_a sum_b S_ab^2`. This is the Welch step above
  (`tr(S)^2 <= d * ||S||_F^2`), proved from the earlier
  `interference_minimised_by_isotropic` (Cauchy-Schwarz on the diagonal) and
  the Frobenius dominance of the diagonal.

## Falsifiable prediction and kill criterion

**Prediction.** If the carry's readable capacity is what limits recall past the
128-byte window, then a carry that stores 256 associations in the same
`d x d_v` state (using the optimised key geometry, no extra parameters) raises
needle recall beyond 256 bytes by at least 10 percentage points over the
current 32-slot carry.

**Pre-registered kills.** Kill the capacity-based carry line if the gain is
below 5 pp, or if the trained arm's key coherence stays above twice the Welch
floor after whitening (`A > 2`), since then the geometry, not the state, is the
binding constraint. Kill the claim that the `d^2` upper bound binds the arm if
a permutation-independent test at `N = 128` already fails while the diagonal
test at `N = 1024` succeeds: that would confirm the ceiling is about the
all-assignments requirement and not about memory size.

## Assumptions and limits

- Two restarts at most, 500 optimisation steps, `d = d_v = 32`, one assignment
  per configuration. The margins are large enough that the conclusions do not
  hinge on the last 5% of optimisation.
- The Welch-bound comparison uses the empirical key covariance; the
  Gaussian-pair expectation `E[(k_i.k_j)^2] = tr(Sigma^2)/d^2` is exact only
  for Gaussian keys, the measured covariance does not need the assumption.
- The `O(d^2)` upper bound is quoted from the capacity paper's counting
  argument; I did not re-derive it.

## Measured / modeled / open

- **Measured:** diagonal identification capacity `>= d^2 = 1024` at `d = 32`
  for Hebbian, PSD, least-squares and two-head reads; PSD leads by 0.09 in
  cosine margin at `N = 128` and ties by `N = 512`; the arm's key coherence is
  `A/d = 0.073-0.084`, 2.4-2.7x the Welch floor; Lean `trace_sq_le_card_mul_frobenius`
  exits 0.
- **Modeled:** the Welch bound and the `d^2` upper bound for the
  permutation-independent notion.
- **Open:** the permutation-independent capacity at `d = 32` (needs the
  all-assignments test, not built); whether any of this transfers to a trained
  carry.
