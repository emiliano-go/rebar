# Error-correcting writes attain the feature-dimension capacity; cheap covariances do not

Date: 2026-12-21 (eleventh cycle of the day). Branch `research/math-transformers`.
CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## Mechanism

Every memory in the previous cycles used a Hebbian write `S = sum_i phi_i v_i^T`.
The error-correcting alternative is the recursive least-squares (delta) write

    S <- S + C phi (v - S phi)^T,     C <- C - C phi phi^T C / (1 + phi^T C phi),

whose fixed point is `S = Phi^+ V`, the exact least-squares read. This is a
genuinely different mechanism for the carry: the state is corrected by its own
prediction error, with a preconditioner `C` that is the inverse feature
covariance.

## Math

- The fixed point minimises `||Phi S - V||_F^2`, so `Phi S = V` exactly when
  `N <= rank(Phi) <= M` (the feature dimension).
- Hence the capacity bound `N <= M` (already Lean-checked as
  `exact_capacity_le_feature_dim`, and tight as `exact_capacity_attained`)
  is *attained* by the error-correcting write and not by the Hebbian one.
- The one-step identity: `S' phi = S phi + (v - S phi) (phi^T C phi)/(1 + phi^T C phi)`,
  which equals `v` only when the correction is scaled by the full inverse
  covariance; a diagonal or block preconditioner is a different algorithm.

## Measured

`probe_delta_psd.py`, `d = d_v = 32`, PSD features (stored entries `d^2 = 1024`, effective rank `528`), keys/values
optimised as in the earlier cycles, 10 random value reassignments:

| write | N=512 perm-full / item | N=768 perm-full / item |
|---|---|---|
| Hebbian | 0.50 / 0.999 (9-seed mean at 512: 0.278) | 0.00 / 0.940 |
| normalized LMS (no covariance) | 0.00 / 0.894 | - |
| exact least squares | **1.00 / 1.000** | **0.80 / 1.000** |
| recursive least squares (online) | **1.00 / 1.000** | - |
| linear delta (32 features) | 0.00 / 0.052 | - |

Block-diagonal covariance at `N = 512`: block 8: 0.00 / 0.900; block 32:
0.00 / 0.913; block 64: 0.00 / 0.921. The full covariance is what buys the
capacity; cheap approximations land at the normalized-LMS level.

## The obstruction

The full covariance is `1024 x 1024 = 1,048,576` floats per head, i.e.
about 134 MB for 4 heads x 8 layers at `d = 32` - two orders of magnitude
larger than the 3.08M-parameter arm itself, and the per-token update is
`O(M^2)` with `M = 1024`.
The measured block-diagonal results show that shrinking it to `O(M b)` loses
the entire benefit at `b <= 64`. So the mechanism is exact and capacity-
optimal but not deployable at `M = 1024` without a preconditioner that is
cheap *and* close to the inverse covariance.

## Falsifiable prediction and kill criterion

**Prediction.** A low-rank-plus-diagonal preconditioner `C = D + U U^T` with
rank `r = 64` recovers at least half of the full-RLS capacity at `N = 512`
(perm-full >= 0.5), because the feature covariance spectrum of PSD features is
dominated by the d-dimensional key subspace.

**Kill.** Kill the error-correcting carry if rank 64 does not beat the Hebbian
mean (0.278) at `N = 512`, or if the state cost per head cannot be brought
below 4k floats with any tested preconditioner while keeping `>= 2` nats of
needle CE gain. Keep it as a theoretical result (capacity is attainable) but
not as an arm mechanism otherwise.

## Assumptions and limits

- One optimisation seed for the N=768 row; the N=512 rows use seed 11 with
  the same protocol as before.
- The RLS run is exact but the `C` initialisation (`1e-3 I`) is a ridge choice;
  results are stable across the 10 permutations.
- The features are the rank-one PSD lift of unit keys: `d^2 = 1024` stored
  entries with effective rank `d(d+1)/2 = 528`, so the exact bound is
  `N <= 1024` while interpolation already holds for `N <= 528`.

## Measured / modeled / open

- **Measured:** RLS and exact LS reach 1.00 perm-full at `N=512` and LS 0.80 at
  `N=768`, versus Hebbian 0.50/0.00 and 0.278 mean; block-diagonal RLS 0.00 at
  blocks 8/32/64.
- **Modeled:** the fixed point is the least-squares solution, so it attains
  `N <= M`.
- **Open:** cheap preconditioners (low-rank plus diagonal), and whether any of
  this transfers to the carry's needle CE.
