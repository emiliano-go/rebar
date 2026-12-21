# 32 - Integer-dot probe: kernel bar passed, with a scalar-baseline caveat

**Cycle 31. Measured kernel probe. L2 misses, e2e and battery not run.**

## Claim
An AVX2 integer-dot (`vpmaddubsw` + `vpmaddwd`) over per-core shards is far faster than the scalar f32 and scalar i8 kernels in the same harness: rows/s 358/464/2,954 at 16 rows, 419/796/7,263 at 64, 706/657/7,300 at 128 (f32/i8/intdot). The intdot/f32 ratios are 8.2x, 17.3x and 10.3x.

**Caveat that decides how to read it:** this harness's f32 baseline is scalar. Against the AVX2 f32 register-blocked kernel the earlier test measured integer-dot at 2.05x (128 rows), which is the credible number. The probe clears the pre-registered >=1.8x kernel bar only on the 2.05x figure, not on the 8-17x scalar ratios.

## Cross-domain evidence
- int8-shards test: integer-dot 2.05x at 128 rows and 1.95x at 1 row vs AVX2 f32; i8->f32 was 1.00x.
- super-decode 31: L2-resident integer-dot mechanism, prediction and kill criteria.
- RegLUT/FairyFuse/T-SAR: low-bit CPU wins come from instruction count and layout.

## Mechanism
`prototypes/super-decode/rust-dispatch/src/bin/intdot.rs`: 8 threads, each owning N_OUT/8 output rows of a 3.08M-weight matrix; activations quantized per row to u8; weights i8; 32-wide AVX2 integer dot with an i32 accumulator.

## Kill criteria applied
| Criterion | Status |
|---|---|
| int-dot < 1.5x | **not triggered** (2.05x vs AVX2 f32) |
| L2 demand-miss >= 20% | **not measured** (perf counters not run) |
| e2e < 1.2x | **not measured** (kernel probe only) |
| Battery regression | **not run** |

Verdict: the kernel bar is passed; the direction stays open, not confirmed.

## Falsifiable predictions for the larger test
1. An 8-row blocked integer-dot inside the real decoder is >=1.8x over AVX2 f32 at 128 rows.
2. Per-core L2 demand-miss rate is <=10% with 376 KiB shards.
3. End-to-end decode is >=1.3x with mixed-int8 weights (emb/head f16).
4. The battery shows no regression beyond the mixed-int8 KL budget (0.000775-0.00225).

## Residual
No L2 counters, no end-to-end run, no battery. The next test is the blocked integer-dot in a decoder test binary with `perf stat` and the quality battery; only then can 31 be ranked.

## Superseded by the integrated test (cycle 45)

The 8-17x scalar-baseline ratios did not transfer: the integrated integer-dot path is **0.40x** f32 e2e at 1t (kill <1.5x). Exact-parity kernel variants are 3.33x (YMM8), 3.45x (YMM16), 3.19x (XMM4) at 1t over the AVX2 f32 8-row baseline, and 1.95x/1.82x/1.59x at 8t. Quality: weight-only KL 0.00040 (16/16); 8-bit `maddubs` saturates (KL 0.054, 13/16); exact 8-bit scalar 0.00131 (16/16); 7-bit fast 0.00695 (15/16) - so the fast 8-bit `maddubs` contract is not exact.

## Final register-tile and quality numbers (cycle 56)

1t vs AVX2 f32: XMM4 3.04x, YMM8 3.42x, YMM16 3.23x, exact8 widen+maddwd 1.24x, nibble 1.53x; 8t YMM8 2.01x. Quality: weight-only KL 0.000544 (32/32); exact8 0.00244 (31/32); fast8 saturating 0.06266 (30/32); 7-bit weight 0.00357 (31/32). Battery: cargo 106 pass; run_suites 193 fail with deps/baseline the same; the battery does not load int8. Direction closed by the e2e speed kill.
