# Bandwidth and seeds at N=512: the orthant read stays at zero, PSD averages 0.23

Date: 2026-12-21 (eighth cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## Pre-registered tests

From cycle 7:

1. Tuned-bandwidth orthant read `rff528` at `N = 512` with `beta` in
   {0.5, 1, 2, 4}; kill "geometry matters at high load" if any reaches 0.8
   perm-full.
2. Three-seed repeat of PSD at `N = 512` to resolve the 0.2-0.6 spread.
3. Kill the state-size explanation if `rff528(256) >= rff1024(256)` at any
   bandwidth.

## Measured

`probe_bandwidth.py` (`results/bandwidth_seeds.json`), same optimisation
protocol as cycles 6-7, 10 random value reassignments:

| read | beta | N=256 perm-full / item | N=512 perm-full / item |
|---|---|---|---|
| rff528 | 0.5 | 0.00 / 0.201 | 0.00 / 0.057 |
| rff528 | 1 | 0.00 / 0.333 | 0.00 / 0.077 |
| rff528 | 2 | **1.00** / 1.000 | 0.00 / 0.958 |
| rff528 | 4 | **1.00** / 1.000 | 0.00 / 0.972 |
| rff1024 | 2 | 1.00 / 1.000 | 0.90 / 1.000 |

PSD at `N = 512`, three optimisation seeds: **0.40, 0.10, 0.20** perm-full
(mean 0.233, item 0.997-0.998). With cycle 5's 0.60 and cycle 7's 0.20 the
overall range is 0.1-0.6, mean about 0.3: the earlier 0.6 was an outlier
configuration, not a second regime.

## Verdicts

1. **Geometry-matters survives**: at every bandwidth the orthant read is 0.00
   at `N = 512`, far from the 0.8 kill threshold, while PSD is 0.1-0.6 at the
   same `M = 528`. The cone geometry is what separates them at high load.
2. **The state-size explanation is killed at N = 256**: `rff528(256) = 1.00`
   at `beta = 2` and `4`, equal to `rff1024(256) = 1.00`. At that load 528
   features suffice for both families and doubling the state buys nothing;
   the `M = 1024` advantage appears only at `N = 512` (0.90 versus 0.00).
3. **Low bandwidth is useless even at N = 256** (0.00 at `beta = 0.5, 1`),
   consistent with the Lean limit below: as `beta -> 0` the orthant feature
   tends to a constant, the kernel becomes rank one, and the memory stores
   nothing.

The bandwidth sweep therefore does not rescue the orthant read at `N = 512`;
the only thing that did was doubling its state.

## Lean check

`MathTransformerProofs/Basic.lean`, headless `lake env lean` (Mathlib
v4.38.0-rc2): **exit 0**. The whole-library `lake build` was exit 0 at
cycle 7.

- `orthant_feature_tendsto_one`: for fixed `x, c`,
  `exp(beta x - beta c / 2) -> 1` as `beta -> 0`. This formalises the rank-one
  limit behind the measured failure of `beta = 0.5, 1`.

## Falsifiable prediction and kill criterion

**Prediction.** At `N = 512`, `beta` in {2,4} is optimal for the orthant read
and still cannot exceed 0.2 perm-full, because the limiting factor is the
`M = 528` feature budget, not the bandwidth.

**Kill.** Kill the geometry-matters reading if a learned-bandwidth orthant
read (per-dimension bandwidths, not one scalar) reaches 0.6 at `N = 512`,
matching PSD. Kill the PSD-superiority reading if PSD's three-seed mean at
`N = 512` falls below 0.15 on a larger seed set (it is 0.233 on three seeds).

## Assumptions and limits

- One configuration per (read, beta, N), 10 permutations; the PSD seed spread
  (0.10-0.40) is larger than the PSD-orthant gap at low `N`.
- Fixed `d_v = 32`, unit-norm values, `d = 32`.
- The bandwidth is a single scalar for all feature dimensions.

## Measured / modeled / open

- **Measured:** orthant `N = 512` is 0.00 at four bandwidths; `N = 256` is
  1.00 at `beta = 2, 4` (equal to `M = 1024`); PSD `N = 512` is 0.10, 0.20,
  0.40 across seeds.
- **Modeled:** `beta -> 0` gives a rank-one kernel (Lean-checked limit).
- **Open:** per-dimension bandwidths; larger seed sets; any trained-carry
  transfer.
