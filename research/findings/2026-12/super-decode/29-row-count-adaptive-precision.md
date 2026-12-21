# 29 - Precision follows row count: f16 below the crossover, f32 above

**Cycle 15. Synthesized from measured f16 row ratios; no new run. Expected 1.2-1.27x at low concurrency, no loss at cap 64.**

## Claim
f16 weights are not uniformly better: measured at cap 16/32/64 they give 1.27x / 0.94x / 0.76x versus f32 (multirow-serving). The crossover is between 16 and 32 rows. A per-step policy that uses f16 when the packed row count is small and f32 when it is large captures the low-concurrency gain without the saturation loss - the precision analogue of the regime gate in 03.

## Cross-domain evidence
- multirow-serving REPORT: f16 1.27x at 16 rows, 0.94x at 32, 0.76x at 64; saturation 4,884 vs 6,847 rows/s (0.71x). f16 parity is close but not exact (one argmax flip in 64 rows).
- per-band-budgets test: global f16 3.0x (512) / 3.5x (2048) decode, 0.89-0.91x prefill.
- super-decode 26/27: the best cap is the throughput knee (64).
- Nightjar (2512.22420): a technique can flip sign with load; gate on the regime.

## Novelty vs prior work
Quantization is normally a global choice. This makes precision a per-step scheduling decision tied to the measured row count, with a measured crossover - closer to DVFS than to quantization.

## Mechanism
At each step, if packed rows <= 24 use the f16 weight copy; otherwise f32. Keep both copies only if memory allows (6.16 MB + 12.32 MB), or convert on the fly (measured conversion cost is the risk). Predicted per-token time is the lower envelope of the two measured curves.

## Expected effects
- Low concurrency: 1.27x on the step.
- High concurrency: no change (f32).
- Memory: +6.16 MB if both copies are resident; prefill stays f32.

## Falsifiable predictions
1. At cap 16 the adaptive policy is within 5% of pure f16 (1.27x over f32).
2. At cap 64 it is within 5% of pure f32 and 1.3x faster than pure f16.
3. The crossover measured by a per-step switch lies between 16 and 32 rows.
4. If conversion cost per step exceeds ~10% of step time, the win disappears.

## Implementation sketch and risks
Two weight representations or a fast conversion, a row-count check at step entry, and parity gating (f16 is not bit-exact). Risks: conversion cost, cache pressure from two copies, and the quality gate must run on every f16 path.
