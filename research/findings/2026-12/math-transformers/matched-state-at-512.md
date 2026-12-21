# At N=512 the orthant read collapses while PSD holds: capacity is not linear in M

Date: 2026-12-21 (seventh cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## What was pre-registered

Cycle 6 concluded "capacity follows the feature dimension M, not the cone"
from `N = 256`. Its registered next test was:

- **Prediction:** `rff528` at `N = 512` is about 0.6 perm-full, like PSD.
- **Kill:** kill the state-size explanation if `rff528` at `N = 256` is at
  least as good as `rff1024`.

## Measured at N = 512

Same protocol (`probe_matched_state.py`, unit-norm K,V optimised for diagonal
identification, 10 random value reassignments, seed `4242 + N`):

| read (M) | N=256 perm-full / item | N=512 perm-full / item |
|---|---|---|
| psd (528) | 1.00 / 1.000 | 0.20 / 0.997 |
| rff528 (528) | 0.90 / 1.000 | **0.00** / 0.960 |
| rff1024 (1024) | 1.00 / 1.000 | 0.90 / 1.000 |

Cycle 5's PSD run at `N = 512` with a different optimisation seed gave
0.60 / 0.999, so the PSD value at 512 is configuration-dependent: **0.2-0.6**
across two optimised configurations, while `rff528` is 0.00 and `rff1024` is
0.90 in this one.

## Verdicts

1. **The linear-in-M prediction for `rff528` is falsified** (predicted ~0.6,
   measured 0.00). The orthant random-feature read has a sharp ceiling between
   `N = 256` (0.90) and `N = 512` (0.00) at `M = 528`.
2. **The kill condition is not triggered**: `rff528(256) = 0.90 < 1.00 =
   rff1024(256)`, so the state-size explanation survives at `N = 256`.
3. **At `N = 512` the cone geometry matters again**: at matched `M = 528`,
   PSD keeps 0.2-0.6 of permutations fully correct while the orthant read keeps
   0.0; only doubling the orthant state to `M = 1024` restores 0.90. So "capacity
   follows M" is a statement about the low-load regime; at high load the PSD
   cone degrades gracefully and the orthant cone falls off a cliff.

The practical reading for Rebar's carry: a `d^2`-feature second-moment state is
the safer high-load choice at fixed state, but a first-moment state with twice
the features is still the strongest option measured. Nothing here says the
32x-state PSD read is the efficient frontier.

## Lean check

`lake build` in `research/proofs/math-transformers` (Mathlib v4.38.0-rc2,
headless): **exit 0**, whole library. New file `MathTransformerProofs/Attain.lean`:

- `exact_capacity_attained`: if the `M` features are orthonormal
  (`F * F^H = 1`), every value matrix `V` is exactly stored by some read
  `W = F^H V`, so `N <= M` from `exact_capacity_le_feature_dim` is tight.

The library root `MathTransformerProofs.lean` now imports Basic, Tropical and
Attain, so future cycles can import the modules instead of re-checking files.

## Falsifiable prediction and kill criterion

**Prediction.** At `N = 512` with `M = 1024`, the orthant read stays at or
above 0.8 perm-full across three optimisation seeds, while at `M = 528` it
stays below 0.2.

**Kill.** Kill the "geometry matters at high load" reading if `rff528` with a
tuned bandwidth (`beta` in {0.5, 1, 2, 4}) reaches 0.8 at `N = 512`: then the
collapse is a bandwidth artefact, not a cone effect. Kill the state-size
explanation if `rff528(256) >= rff1024(256)` at any bandwidth.

## Assumptions and limits

- One optimised configuration per cell and 10 permutations; the PSD 0.2 vs
  0.6 spread shows the configuration noise is large, so only the 0.00-vs-0.90
  separation is resolved.
- `beta = 2` fixed for the random features; bandwidth is the main untested
  confound (hence the kill criterion).
- Unit-norm values, `d_v = 32`, `d = 32`.

## Measured / modeled / open

- **Measured:** `rff528` perm-full 0.90 at `N=256` and 0.00 at `N=512`;
  `rff1024` 1.00 and 0.90; PSD 1.00 and 0.2-0.6; `lake build` exit 0 with the
  attainability theorem.
- **Modeled:** exact capacity `N <= M` is tight for orthonormal features.
- **Open:** bandwidth dependence of the orthant collapse; whether 3-seed
  repetition reproduces the PSD 0.2-0.6 range; transfer to a trained carry.
