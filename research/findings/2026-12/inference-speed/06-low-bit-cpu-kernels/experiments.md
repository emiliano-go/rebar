# Experiments

## Test plan
1. In `research/scripts/decoder-perf/`, add a standalone int8 weight-only matvec with per-row scales, plus a 4-bit group-wise variant. Measure GB/s, error against f32, and ns/token on the decoder's four real shapes (128x128, 128x512, 384x128, 260x128).
2. Run the same harness against f16 as the control. The decision rule: int8 must beat f16 by >15% in time with <1e-3 relative logit error before it is worth a battery run.
3. Only if (2) passes, add a temporary env switch in the decoder and run the full battery plus throughput test. No product code edit until both gates pass.
4. Do not prototype ternary/LUT kernels for Rebar. The corpus is unanimous that their advantage depends on ternary weights, and Rebar cannot become ternary without retraining.

## Lightweight CPU experiment (not run in this scan)
The existing `kern_f16_variants` binary covers f16 register-blocking variants only; an int8 variant does not exist yet, so there is nothing to run without writing new standalone code. The f16 control is already measured in finding 01 (1.25-1.52x decode over f32). Expected int8 outcome: 1.3-1.8x over f16 at 1 thread if unpacking is amortized, with a real chance of no gain on Zen3 because there is no VNNI.
