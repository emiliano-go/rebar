# The error-correcting carry needs the full inverse covariance: every cheap preconditioner fails

Date: 2026-12-21 (twelfth cycle of the day). Branch `research/math-transformers`.
CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## Pre-registered test

From cycle 11: a low-rank-plus-diagonal preconditioner `C = D + U U^T` of
rank 64 should recover at least half of the full-RLS capacity at `N = 512`
(perm-full >= 0.5). Kill the error-correcting carry if rank 64 does not beat
the Hebbian mean (0.278).

## Method

`probe_lowrank_precond.py` (`results/lowrank_precond.json`, 52 s, exit 0).
Take the full covariance `C_full` produced by one RLS pass over the optimised
PSD geometry (`N = 512`, `M = 528`, `d_v = 32`), build structured
approximations of it, and run the error-correcting write with the
preconditioner held fixed on 10 random value reassignments:

- `full`: `C = C_full`;
- `r128+diag`: `diag(C_full)` plus the top 128 eigenpairs of
  `C_full - diag(C_full)`;
- `r64+diag`: the same with rank 64;
- `diag`: `diag(C_full)`.

## Measured

| preconditioner | perm-full | perm-item |
|---|---|---|
| full `C_full` | **1.00** | 1.000 |
| rank 128 + diag | 0.00 | 0.873 |
| rank 64 + diag | 0.00 | 0.873 |
| diagonal | 0.00 | 0.872 |

**The kill triggers.** Rank 64 gives 0.00, below the Hebbian mean 0.278.
Even rank 128 plus the exact diagonal is indistinguishable from the diagonal
alone (0.873 versus 0.872 item accuracy). The preconditioner's value is not in
a few dominant directions; it is spread across the spectrum of the inverse
covariance, which is exactly why the block-diagonal and low-rank truncations
all land at the same place.

## The obstruction, stated

For `M` rank-one PSD features of `d = 32`-dimensional keys, attaining the
capacity bound `N <= M` with an error-correcting write requires a
preconditioner that is spectrally close to `(Phi^T Phi)^{-1}`. The measured
spectrum admits no `O(M r)` approximation with `r <= 128`: the rank-128 plus
diagonal approximation retains none of the capacity. The full state is
`M^2 = 278,784` floats per head and `O(M^2)` per token, which is larger than
the arm by an order of magnitude.

## Consequence for the carry

The error-correcting carry is an exact-capacity result, not an arm mechanism:
it is killed under the registered budget. The read-and-store variant of M2
inherits this: its store side can only be improved by a write rule whose
preconditioner is too expensive, so any trained version would have to learn a
cheap approximation that this experiment says is not a truncation of the
optimal one.

## Lean check

The capacity bound and its tightness are already in the library
(`exact_capacity_le_feature_dim`, `exact_capacity_attained`); `Basic.lean`
recompiled headless this turn, **exit 0**.

## Falsifiable prediction and kill criterion

**Prediction.** No preconditioner of the form `D + U U^T` with `r <= 128`
reaches 0.278 perm-full at `N = 512`; a learned full-rank `C` (278k floats)
is required.

**Kill.** Kill this reading if a *learned* structured preconditioner (trained
end-to-end, not truncated from `C_full`) reaches 0.5 perm-full at `N = 512`
with at most 4k floats per head. That is the only version that could still
make the mechanism deployable, and it is open.

## Assumptions and limits

- The preconditioner is held fixed after one full-RLS pass; the true online
  algorithm adapts it. A learned structured `C` could differ from any
  truncation of `C_full`.
- One geometry (PSD, seed 11) and 10 permutations.
- `M = 528`, `d = 32`, `d_v = 32`.

## Measured / modeled / open

- **Measured:** full `C` 1.00 perm-full; rank-64/128+diag and diag all 0.00
  (item 0.87).
- **Modeled:** attaining `N <= M` requires a preconditioner spectrally close
  to the inverse covariance.
- **Open:** whether a learned structured preconditioner can do what every
  truncated one cannot; the needle CE gain of any of this.
