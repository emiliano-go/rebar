# 19 - Integer-dot int8 kernel: 2x at 128 rows, quality-gated

**Cycle 4. Rank 2 - kernel candidate. Expected ~2x kernel over AVX2 f32, with a real quality budget.**

## Claim
The tested int8 shard path only pays with an integer-dot kernel, not i8-to-f32 FMA: `vpmaddubsw` + `vpmaddwd` with per-row activation quantization measured 2.05x at 128 rows and 1.95x at 1 row against AVX2 f32 register-blocked, while the i8->f32 kernel was 1.00x. The quality cost is real but budgetable: quantized-dump KL was 0.00225 (english), 0.00109 (code), 0.00056 (bytes), and a mixed f16 embedding reduces it.

## Cross-domain evidence
- int8-shards README: memory claim holds (376 KiB vs 1504 KiB per core), but L2 residency does not change row scaling; integer dot is the only kernel that beats f32; mixed int8 KL by domain as above.
- measured-structure: all-int8 KL 0.00353; best mixed budget 0.000775 at 3.73 MB (emb+other+out+qkv f16); all-f16 KL 6e-6.
- RegLUT (2612.08817), FairyFuse (2604.20913), T-SAR (2511.13676): low-bit CPU kernels win from fewer instructions and better data layout, not from cache residency alone.
- super-decode 01/16: row packing is the multiplier; the integer dot is an instruction-level gain on top.

## Novelty vs prior work
The repo's 8-row AVX2 matvec is f32 FMA. This is the first measured integer-dot path on the real Rebar weights with a per-domain quality table, and it ties the kernel choice to a mixed-precision budget rather than assuming int8 everywhere.

## Mechanism
Per row, quantize the 128-wide activation to u8 with one scale; weights are s8 per output row; `vpmaddubsw` accumulates u8 x s8 into i16 pairs, `vpmaddwd` against ones folds to i32; dequantize with the row scale. Register-block 8 rows so each weight load feeds 8 activations.

## Expected effects
- Kernel 2x over AVX2 f32 at 128 rows; end-to-end decode gain is capped by the non-matvec share (pool, attention, embedding).
- Weights 3.1 MB (+96 KiB scales) vs 12.3 MB f32; RSS down ~9 MB.
- Quality: KL 0.0006-0.0023 depending on domain, dominated by `emb.weight`; keep it f16.

## Falsifiable predictions
1. Integer-dot stays >=1.8x over AVX2 f32 at 16/64/128 rows.
2. Keeping `emb.weight` f16 cuts KL by >=50% at <2% extra bytes.
3. The end-to-end decode gain is 1.3-1.6x, not 2x, because matvec is only part of the step.
4. The battery shows no regression at the mixed budget while English KL stays <0.0015.

## Implementation sketch and risks
u8 activation quantization per row, s8 weights with per-row scales, 8-row register blocking, f16 embedding/head. Risks: activation quantization error at outlier rows, overflow in i16 pairs, quality drift on rare tokens, and the code complexity versus the already-measured f16 win.
