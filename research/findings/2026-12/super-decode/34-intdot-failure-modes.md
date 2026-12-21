# 34 - Pre-analyzed failure modes for the integer-dot direction

**Cycle 34. Analytic, while the larger test runs. Direction open-not-confirmed.**

## Claim
Before the larger test reports, the integer-dot direction can fail in seven specific ways. Each has a detector and a threshold, so the result is decisive either way.

## Failure modes, detectors and thresholds
1. **No L2 effect.** The int8-shard test already found flat ns/weight from 32 KiB to 3 MiB shards: residency alone does not gate throughput. Detector: `perf stat` L2 demand-miss. Kill if >=20%; no gain expected if already <10% and time unchanged.
2. **Amdahl ceiling.** Integer-dot is 2.05x on the matvec, not on the whole step. If matvec is 70% of the step, e2e is `1/((0.30)+0.70/2.05)=1.39x`. Detector: e2e rows/s. Kill if <1.2x.
3. **Activation quantization error.** u8 activations add to the weight-only KL (0.0008-0.0023). Detector: KL with and without activation quantization. If total KL >0.01, per-channel activation scales are required; if >0.02, stop.
4. **Zero-point bias.** Omitting the `128*sum(w)` correction adds a constant per-row bias. Detector: mean logit difference per row vs the exact path; must be <1e-3.
5. **Tail waste.** Rows not a multiple of 8 leave up to 7 lanes idle. Detector: rows/s vs R mod 8. Accept <12% loss; use a scalar tail otherwise.
6. **Thread CPU efficiency.** 8 threads measured 2.6x more CPU per row than 1 thread. Detector: CPU seconds per 1k rows and energy. Flag if CPU/row rises >2x for <2x wall gain.
7. **Quality gate.** Mixed-int8 KL is 100-400x all-f16 (6e-6). Detector: the battery plus per-behavior deltas (Compression Tax). Kill on any regression beyond the pre-registered budget.

## Falsifiable predictions
1. The measured e2e gain falls in 1.2-1.5x if the matvec share is 60-75%, independent of the kernel's 2.05x.
2. L2 miss rate with 376 KiB shards is <=10%, but time does not improve unless the kernel is integer-dot (already shown).
3. The zero-point bias, if present, is exactly `128*sum(w)` per row and disappears when corrected.
4. Tail loss at R not a multiple of 8 is <=7/R.

## Residual
Analytic only. The larger test supplies the detectors; this finding fixes what each outcome will mean.

## Which modes fired (cycle 45)

- Mode 1 (L2): did **not** fire - 5.10% demand miss, under the 10% bar.
- Mode 2 (Amdahl/integration): **fired hard** - 0.40x e2e despite a 3.33x kernel; the integration overhead is 4.9x instructions/epilogue/scalar tail.
- Mode 3 (activation quantization): **fired** - 8-bit `maddubs` saturates (KL 0.054, 13/16); exact scalar is 0.00131 but slower; 7-bit fast is 0.00695 at 15/16.
- Mode 4 (zero-point): this is the saturation cause - the Lean bound (`KernelMath.lean`) holds only for *centered* activations (|x| <= 128, |w| <= 127 -> pair <= 32,512 < 32,767). Raw u8 activations break the hypothesis, which is exactly the measured saturation.
- Modes 5-7: tile 8 vs 16 is +4%; thread scaling falls from 3.33x to 1.95x at 8t; the quality gate is not cleared by the fast path.

## Final (cycle 56)

Modes 1 (L2) did not fire; mode 2 (Amdahl/integration) fired and closed the direction (0.756x e2e vs the 1.8x bar); mode 3 (activation quantization) is confirmed by fast8 KL 0.06266 vs exact8 0.00244. The register tile itself is strong (YMM8 3.42x at 1t) - the loss is integration, not the kernel.
