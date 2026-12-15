# Weight formats below f16: can the decoder keep the same decisions?

Probe: `quant_probe.py` (same directory). It parses the RBW1 dump, quantises and
dequantises every matrix that feeds a dot product, writes a new dump, and runs
the real `decoder-rs/target/release/logits` binary (chunk=1) on the 14-sentence
battery (366 positions) and on a wider 76-prompt set (1,918 positions: battery +
50 templated prompts + 12 random printable strings). Baseline is the same dump
with f32 weights through the same binary; `f16` is the probe's own control
(every matvec matrix rounded to f16, f32 kernel).

Protocol note: the running binary was rebuilt by the parent during measurement
(md5 changed twice); the six key formats were re-run against the final binary
and reproduced the same flips and deltas. Earlier session numbers (f16 worst
0.169, typical 0.027) differ from the probe's f16 control (0.310 / 0.017)
because the f16-rounded weights through the f32 kernel and through
`matvec_f16_avx2` differ slightly and the model has near-tie sensitivity; the
probe is self-consistent (same binary for baseline and candidates).

Margins in the probe's baseline: battery smallest top1-top2 margin 0.0606 (the
parent's bar used 0.048); wide set 0.00151 (random strings produce near-ties).
Even f16 flips 1/1,918 on the wide set, at that near-tie.

## Ranked table (bytes assume non-matvec tensors at f16)

| format | MB | x f16 | dot err vs f16 (Frobenius) | battery dlogit worst / typical | battery flips | wide flips | verdict |
|---|---|---|---|---|---|---|---|
| f16 | 6.16 | 1.00 | 1.00x | 0.310 / 0.017 | 0/366 | 1/1918 | **reference, keep** |
| q8_g32 pool only, rest f16 | 5.42 | 0.88 | 2.67x | 0.306 / 0.020 | 0/366 | 3/1918 | near-miss, not safe |
| q8_row pool only, rest f16 | 5.38 | 0.87 | 3.23x | 0.300 / 0.021 | 0/366 | 3/1918 | near-miss, not safe |
| q8_g32 blocks only, rest f16 | 4.16 | 0.68 | 7.86x | 0.898 / 0.247 | 6/366 | 34/1918 | reject |
| q8_row blocks only, rest f16 | 4.06 | 0.66 | 9.03x | 0.906 / 0.289 | 0/366 | 17/1918 | reject (margins gone) |
| q8_g32 big (blocks+pool), rest f16 | 3.43 | 0.56 | 8.24x | 0.873 / 0.245 | 6/366 | — | reject |
| q8_row big (blocks+pool), rest f16 | 3.28 | 0.53 | 9.54x | 0.900 / 0.291 | 0/366 | 18/1918 | reject (margins gone) |
| q8_g32 all matvec | 3.30 | 0.54 | 25.1x | 1.197 / 0.424 | 5/366 | 44/1918 | reject |
| q8_row all matvec | 3.15 | 0.51 | 30.4x | 2.177 / 0.460 | 8/366 | 49/1918 | reject |
| q4_g32 pool only, rest f16 | 5.03 | 0.82 | 44.9x | 0.870 / 0.204 | 0/366 | 13/1918 | reject |
| fp8_e4m3 per-row scale | 3.15 | 0.51 | 124.8x | 5.852 / 1.975 | 26/366 | 172/1918 | reject |
| q6_g32 | 2.54 | 0.41 | 103.1x | 7.004 / 1.707 | 19/366 | — | reject |
| q6_row | 2.38 | 0.39 | 124.6x | 7.997 / 2.006 | 26/366 | — | reject |
| fp8_e5m2 per-row scale | 3.15 | 0.51 | 249.2x | 11.571 / 3.933 | 53/366 | — | reject |
| q5_row | 2.00 | 0.32 | 256.2x | 12.283 / 3.907 | 46/366 | — | reject |
| q4_g32 | 1.77 | 0.29 | 456.7x | 15.343 / 7.327 | 93/366 | — | reject |
| q4_g32 + outlier rows at f16 (0.5% kept) | 1.82 | 0.30 | 455.7x | 15.354 / 7.318 | 93/366 | — | reject |
| q4_g32 centered (mid) per-group | 1.81 | 0.29 | 453.6x | 19.257 / 6.806 | 101/366 | — | reject |
| q4 centered (mid) per-row | 1.66 | 0.27 | 503.0x | 20.596 / 8.114 | 115/366 | — | reject |
| q4 centered (mean) per-row | 1.66 | 0.27 | 547.8x | 20.477 / 9.874 | 96/366 | — | reject |
| q4_row | 1.62 | 0.26 | 552.6x | 19.479 / 8.270 | 111/366 | — | reject |

Outlier-row sweep for q4: threshold 3.0 keeps 10.4% of rows and only moves the
Frobenius error 457x -> 382x; threshold 3.5 keeps 2.4% (443x); 4.0 keeps 0.5%
(456x). Tail rows do not dominate the error, so keeping them at f16 does not
rescue q4.

## Dot error per matrix (median row residual L2, unit-variance x)

| matrix | f16 row err | q8_row row err (ratio) | q8_g32 row err (ratio) | q4_g32 ratio |
|---|---|---|---|---|
| emb.weight | 2.264e-03 | 7.018e-02 (30.8x) | 5.868e-02 (25.6x) | 470x |
| blocks.0.qkv.weight | 1.230e-04 | 2.933e-03 (24.0x) | 2.606e-03 (21.3x) | 388x |
| blocks.0.mlp.w1.weight | 1.288e-04 | 2.873e-03 (22.4x) | 2.587e-03 (20.3x) | 368x |
| blocks.0.mlp.w2.weight | 1.408e-04 | 4.218e-03 (29.8x) | 3.223e-03 (23.0x) | 417x |
| slow.wq.weight | 1.292e-04 | 3.330e-03 (25.2x) | 2.888e-03 (22.3x) | 402x |
| pool.w1[e] | 5.033e-05 | 1.567e-03 (30.5x) | 1.305e-03 (25.6x) | 465x |
| pool.w2[e] | 3.506e-05 | 1.381e-03 (39.8x) | 9.558e-04 (27.4x) | 503x |

The per-matrix ratios (22x-40x for q8) match the earlier int8 estimate (24-30x,
worst row 56x). The measured logit drift tracks them: q8_row typical dlogit
0.46 against a 0.048 margin is ~10x the margin, and 8/366 positions flip.

## Recommendation

Keep f16 (6.16 MB). No format below 16 bits keeps the decisions. q8 per-row is
the most accurate sub-f16 format and it is already 22-40x worse per matrix,
25-30x Frobenius, with 8/366 battery flips (5/366 for group-32 q8) and 49/1918
wide flips. Every lower width is worse monotonically (q6 19-26/366, q5 46/366,
q4 93-115/366, fp8_e4m3 26/366).

Mixed formats that leave most matrices at f16 and quantise only the pool (or
only the blocks) at q8 do clear the 14-sentence battery (0/366) because the
remaining f16 rounding dominates the error (pool-only q8 has the same worst
dlogit, 0.300, as f16 itself), but they are not decision-safe: the wide set
gives 3, 17 and 18 flips for pool-only, blocks-only and big-only q8 against
1 for f16, and typical dlogit rises from 0.017 to 0.29 when blocks are
involved. Pool-only q8 remains the closest near-miss if the parent wants a
risk trade: 0.87x size, ~30% less per-token traffic (pool is 6.29 MB of the
10.55 MB per-token weight traffic), 0 battery flips, 3 vs 1 wide flips.

## Reconstruction cost per 8 weights (AVX2 / Zen3)

The current f16 kernel is issue-limited, not bandwidth-limited: 0.66 Mcycles and
1.72 M instructions per 6.16 MB pass (IPC 2.6), L1 misses equal the compulsory
96k line fills, isolated 31.8 GB/s vs 25.7 on the decoder's mixed call pattern.
So extra dequantisation instructions cost time directly and the byte saving does
not buy it back.

| format | per 8 weights (one row) | vs f16 |
|---|---|---|
| f16 (shipped) | 1 `vcvtph2ps` (mem) + 1 `vfmadd231ps`; x load amortised over 4 rows | 1.0x |
| q8 per-row | 1/4 `vmovdqu` (32B load) + 1 `vpmovsxbd` + 1 `vcvtdq2ps` + 1 `vmulps` + 1 `vfmadd`; scale broadcast per row | ~1.5-1.9x instr |
| q8 per-group-32 | same + 1 scale broadcast per 4 chunks | ~1.6-2.0x instr |
| fp8 | widen (vcvtph2ps-like) + scale multiply per element | ~1.5-2x |
| q4 / q4 centered | nibble unpack (shift/and or nibble permute) + `vpmovzxbd` + `vcvtdq2ps` + `vmulps` + `vfmadd`; centered adds `vaddps` and 2 f16 scalars per row | ~2-2.8x instr |
| q6 / q5 packed | bit-unpack (shift/mask/merge) + widen + scale + fma | ~2.5-3.5x instr |

More concretely: q8 per-row needs about 4.25 instructions per 8 weights against
about 2.25 for f16 (excluding amortised x loads and loop overhead), so on this
issue-bound kernel a q8 decode would spend more cycles per weight than f16 even
though it reads half the bytes; q4 needs roughly 5-6, and packed q6/q5 more.
