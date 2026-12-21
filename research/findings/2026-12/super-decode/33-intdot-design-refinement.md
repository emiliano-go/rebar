# 33 - Integer-dot design refinement: exact quantization semantics and test expectations

**Cycle 33. Design/test refinement while the larger test runs. Direction stays open-not-confirmed.**

## Claim
The cycle-31 probe measures throughput only: it quantizes activations but never dequantizes (`quant_row` returns `scale as u8`), so its checksum is not a quality path. The larger test must separate weight quantization from activation quantization and report both.

## Cross-domain evidence
- int8-shards test: weight-only mixed int8 KL 0.00056-0.00225, top-1 0.9686-0.9889 depending on the group kept f16.
- measured-structure: `emb.weight` is 63.4% of all-int8 KL; the best mixed budget is 0.000775 at 3.73 MB.
- super-decode 32: kernel probe 2.05x vs AVX2 f32 (credible), scalar-baseline ratios not credible.

## Mechanism (correct semantics)
- Activation: symmetric u8 per row, `xq = clamp(round(x / sx) + 128, 0, 255)`, `sx = max|x| / 127`.
- Weight: s8 per output row with f32 scale `sw`.
- Dot: `acc_i32 = sum (xq - 128) * w_s8`; dequantize `y = acc_i32 * sx * sw`.
- `vpmaddubsw` computes u8 x s8; the zero point must be removed after the pair-wise madd (`madd_epi16` with ones gives sum xq*w, then subtract `128 * sum w` per row, which is a precomputed per-row constant).

## Test expectations for the larger test
1. Report weight-only int8 (no activation quantization) and weight+activation u8 separately.
2. Bars unchanged: int8/f32 >=1.8x at 128 rows, L2 demand-miss <=10%, e2e >=1.3x, battery no regression.
3. Parity: max logit diff and argmax agreement per variant, with the activation-quantization delta isolated.
4. Predicted quality: weight-only KL 0.0008-0.0023; adding u8 activations should stay KL <=0.004 and top-1 >=0.97.

## Falsifiable predictions
1. Activation u8 adds less than 2x the weight-only KL (i.e., <=0.004 total).
2. The zero-point correction changes the checksum by exactly `128 * sum(w)` per row; a missing correction is detectable as a constant bias.
3. If activation quantization pushes KL above 0.01, per-channel activation scales are needed before any e2e claim.

## Residual
Not run. The direction remains open-not-confirmed until the larger test reports kernel, L2, e2e and battery together.
