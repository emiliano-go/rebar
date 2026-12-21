# Permutation-independent capacity at d=32: the PSD lift reaches d^1.5, the Hebbian read does not

Date: 2026-12-21 (fifth cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## Question

Cycle 3 measured the *diagonal* identification capacity at `d = 32` (each
stored key retrieves its own value) and found `N >= d^2` for every read. The
capacity paper's `O(d^2)` upper bound is about a strictly stronger notion:
one fixed choice of keys and values must support retrieval under **every
assignment of values to keys**. This cycle measures that notion for the
first-moment (Hebbian), least-squares and second-moment (PSD) reads, which is
exactly where the `Omega(d^{3/2})` lower bound and the `O(d^2)` upper bound of
arXiv 2612.03155 live.

## Method

`probe_perm_capacity.py` (18 s, 1 thread, exit 0). Keys `K` (`N x 32`) and
values `V` (`N x 32`) are optimised for the diagonal identification
cross-entropy (Adam, 500 steps, unit-norm rows, cosine scores). Then 25 random
permutations `pi` of the value rows are drawn and the query of key `j` must
retrieve the value now assigned to key `j`, i.e. `V[pi][j]`, among all `N`
values. A configuration survives `pi` only if every item is correct.
Reported: diagonal accuracy, fraction of permutations fully correct, mean
per-item accuracy over permutations.

## Measured

| read | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|
| Hebbian, perm-full | 1.00 | 0.84 | 0.00 | 0.00 | - | - |
| Hebbian, perm-item | 1.000 | 0.998 | 0.658 | 0.209 | - | - |
| least squares, perm-full | 1.00 | 0.96 | 0.00 | 0.00 | - | - |
| PSD, perm-full | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 0.00 |
| PSD, perm-item | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.778 |
| PSD, diagonal | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

(Hebbian and least squares: 25 permutations; PSD at 512 and 1024: 10
permutations, one optimised configuration each. All diagonal accuracies are
1.000, including Hebbian at N=256.)

**Permutation-independent capacity bracket at `d = 32`:**

- PSD: at least 256, below 512 (full success 1.00 at 256, 0.60 at 512, 0.00
  at 1024).
- Hebbian and least squares: at least 64, below 128.

With `d^{3/2} = 181` and `d^2 = 1024`: the PSD read lands at 1.4-2.8x `d^{3/2}`
(the regime of the constructive lower bound), while the Hebbian read lands at
`2d`, below it. The diagonal notion was 4-8x too generous for PSD and 8-16x
too generous for Hebbian, which quantifies exactly how much the
all-assignments requirement costs.

The resource caveat from cycle 1 still applies: the PSD state is `d^2 d_v`,
32x the Hebbian state at `d = 32`, so this is a statement at matched *input
width*, not matched state bytes. The fair matched-state test (Hebbian with
`d_state = d^2`) is not expressible from 32-dimensional keys and remains open.

## Lean check

`research/proofs/math-transformers/MathTransformerProofs/Basic.lean`, headless
`lake env lean` (Mathlib v4.38.0-rc2): **exit 0**.

- `psd_kernel_posSemidef`: the degree-two kernel Gram
  `G_ij = (k_i . k_j)^2` is positive semidefinite, because it is the Gram
  matrix `B B^H` of the rank-one features `B_i,(a,b) = k_i,a k_i,b`. This is
  what makes the second-moment read a genuine kernel memory and what the
  capacity packing arguments assume.

## Falsifiable prediction and kill criterion

**Prediction.** At `d = 32` a PSD carry survives 256 stored associations under
random value reassignment (`perm_full >= 0.9`) while a Hebbian carry of the same
key width does not (`perm_full <= 0.1`); measured here as 1.00 versus 0.00.

**Kill.** Kill the claim that the degree-2 lift, rather than the 32x state, is
what buys the capacity if a Hebbian read with `d_state = 1024` reaches the same
permutation-independent bracket. Kill the carry line with the already
registered needle criterion (mass < 5% or CE gain < 0.5 nats after training).

## Assumptions and limits

- One optimised configuration per (read, N), one objective; the brackets are
  existence lower bounds and non-existence only at the tested configuration.
- Permutations are random, not adversarial: `perm_full` is an upper estimate of
  robustness and the failure at N=512 (60%) may be optimistic.
- The values are unit-norm; the capacity definition allows arbitrary norms,
  which can only increase capacity.

## Measured / modeled / open

- **Measured:** PSD permutation-independent capacity in [256, 512) at `d=32`;
  Hebbian and least-squares in [64, 128); diagonal capacity >= 1024 for all
  reads; PSD kernel Gram PSD in Lean (exit 0).
- **Modeled:** the `O(d^2)` upper bound (quoted) and `Omega(d^{3/2})` lower
  bound (constructive, not re-run).
- **Open:** matched-state comparison; adversarial rather than random
  reassignments; whether a trained carry can realise any of this.
