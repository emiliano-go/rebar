# 30 - Precision crossover located at ~27 rows by interpolation (not yet measured)

**Cycle 16. Interpolation from measured f16 ratios. Expected: switch at 24 rows; decisive shards are n=8 and n=24.**

## Claim
Fitting lines through the measured multi-row costs (f32: 16:4.18, 32:5.96, 64:10.11 ms; f16 derived from the measured ratios 1.27/0.94/0.76) puts the f16/f32 crossover at **26.8 rows**, with predicted ratios 2.09 at 8 rows, 1.29 at 16, 1.05 at 24, 0.93 at 32, 0.76 at 64. The switch belongs at 24 rows, and the two decisive validation shards are n=8 (largest predicted win) and n=24 (predicted tie).

## Cross-domain evidence
- multirow-serving REPORT: measured f16 vs f32 at 16/32/64 rows (1.27x/0.94x/0.76x), saturation 4,884 vs 6,847 rows/s; f16 has one argmax flip in 64 rows.
- super-decode 29: precision as a per-step scheduling decision.
- super-decode 26/27: the serving optimum sits at the throughput knee, so the low-row f16 win applies at low concurrency only.

## Novelty vs prior work
A crossover from two measured curves is a standard envelope; the contribution is the concrete switch point for this decoder and the explicit statement that it is interpolation, not measurement, until the n=8/n=24 shards run.

## Mechanism
Least-squares lines through the three measured points per precision; solve for equality. The linear model is the same `T(n)=a+c n` used throughout these findings; the f16 slope (0.2105 ms/row) is 1.7x the f32 slope (0.1244), which is why f16 loses at large rows despite a lower intercept.

## Expected effects
- At n<=24: f16 faster (1.05-2.09x interpolated).
- At n>=32: f32 faster.
- No memory or quality effect beyond 29.

## Falsifiable predictions
1. The n=8 shard shows f16 >= 1.5x (interpolated 2.09x).
2. The n=24 shard is within +/-10% of a tie (interpolated 1.05x).
3. The n=32 shard shows f32 faster (interpolated 0.93x for f16).
4. If the measured crossover is outside (16, 32), the linear cost model is wrong and the whole T(n) envelope in 24/26/27 must be revisited.

## Residual
No new run in this cycle: the host is loaded and each shard needs the real decoder. The n=8 and n=24 shards (f16 and f32, one config per invocation) are the decisive measurements; the quality/flip battery is still unrun, and f16 is not bit-exact.

### Sensitivity (cycle 17)

The crossover is fragile to slope error. With the f32 slope perturbed +/-5% and the f16 slope +/-10%, it ranges **20.4 to 39.2 rows** (nominal 26.8). A 10% error in the f16 slope alone moves it to 35.5, outside the predicted (16, 32) interval. The linear cost model is therefore only qualitative for the switch point: do not set the precision switch from interpolation, and treat the exact envelopes in 24/26/27 as ordering claims, not calibrated times. The n=8 and n=24 shards remain decisive.

### Linear-model check against the measured throughput (cycle 19)

The linear fit `T(n)=4.70+0.185n` used across 24/26/27 predicts throughput `n/T(n)` rising monotonically toward `1/c` (5,405 rows/s). The measured points do not: 3,828 (16), 5,369 (32), 6,337 (64), 5,735 (128) rows/s - a peak at 64, not a monotone rise. The fit also underestimates 16-64 (predicts 3,230/4,516/5,933) and overestimates 128 (predicts 6,934 vs 5,735 measured). The cost curve is concave, so:

- cap recommendations above 64 from the linear model are unsupported;
- the e2e optimum at 64 (26/27) is a measured fact, not a model output;
- the crossover (30) inherits this error, which is a second reason to treat 26.8 rows as nominal only.

### Quadratic row-cost model (cycle 20)

A quadratic `T(n)=a+b n+d n^2` fits the four measured points almost exactly: a=2.863 ms, b=0.07532, d=0.000599 (predictions 4.22/5.89/10.14/22.31 vs measured 4.18/5.96/10.10/22.32). Throughput `n/T(n)` peaks at `n*=sqrt(a/d)=69.2` rows, which reproduces the measured peak at 64 (6,314 predicted vs 6,337 measured rows/s). It also predicts 5,736 at 128 (measured 5,736) and 4,873 at 192. This replaces the linear model for cap advice: the optimal cap is the measured peak, and the model now agrees with it instead of contradicting it. The crossover result still inherits slope uncertainty, so the precision switch stays nominal.

### servegate run (cycle 23, reps=1, loaded host)

The binary's cost table starts at n=16 with step 16, so n=8 and n=24 cannot be run with the relayed CLI. Rows/s (CPU) f32 vs f16: 1,229 vs 1,925 at 16 (1.57x), 1,760 vs 2,444 at 32 (1.39x), 3,101 vs 2,312 at 64 (0.75x). Linear interpolation puts the crossover at ~46 rows - **outside the predicted (16, 32) interval**, so the linear cost model is flagged wrong for the switch point. But this is one non-interleaved run under heavy load (absolute costs ~3x the earlier test), so the crossover is only bounded to (32, 64); the switch remains nominal and unresolved. Files: `prototypes/super-decode/serving-sched/servegate-{f32,f16}.txt`.

### Cycle 24 reconciliation (no rerun: host loaded, n=48 unsupported)

servegate's table is n=16/32/64/96/128. Rows/s f32 vs f16 across the two runs: 1,229/1,925 (16), 1,760/2,444 (32), 3,101/2,312 (64), 2,225/2,378 (96), 2,465/2,169 (128). The f16/f32 ratios are non-monotone - 1.57, 1.39, 0.75, 1.07, 0.88 - so single-run ratios are noise-dominated and cannot resolve the crossover. The multirow test gave 1.27/0.94/0.76 at 16/32/64. The two runs agree only that f16 wins at 16 and loses at 64; at 32 they disagree (0.94 vs 1.39). Robust bound: crossover in **(16, 64)**, unresolved; no quiet interleaved rerun was possible on the loaded host. The linear-model flag stands: the switch point is not established.

### Noise gating for the rerun (cycle 27)

The f32 rows/s within one servegate run are 1,229 / 1,760 / 3,101 / 2,225 / 2,465 at n=16/32/64/96/128. The drop from 3,101 at 64 to 2,225 at 96 (-28%) cannot be a smooth cost effect (the quadratic model predicts -10%), so run-level noise is at least ~28%. Resolving a ratio near 1.0 at n=32 (the disputed point) with a 10% target and 2-sigma needs roughly `(0.28/0.10)^2 * 2 ~ 16` samples per precision. The 3-round interleaved script gives 3; it should run >=8 rounds (16 invocations), or wait for servebench's exact n=8/24. This is a gating result, not a crossover claim.
