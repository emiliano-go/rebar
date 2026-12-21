# 38 - Exact `maddubs` via 7-bit weights, folded scales and a zero-point correction

**Cycle 46. Kernel-path mechanism. Lean-checked bounds; code probe pending.**

## Claim
The fast 8-bit `vpmaddubsw` path is inexact because raw u8 x s8 pairs saturate i16. Three Lean-checked facts give an exact fast path: (1) a 7-bit weight (|w| <= 63) with a full u8 activation cannot saturate (2 * 255 * 63 = 32,130 < 32,767); (2) folding a per-row scale out of the inner loop is exact; (3) the zero-point correction `sum (x-128)*w = sum x*w - 128*sum w` is exact. So 7-bit weights + u8 activations + folded scale + correction is an exact integer contract on the same instruction class.

## Fresh ingestion (cycle 46, 20 papers recorded in papers-read)
Query: weight-only quantization inference. Relevant reads: 2612.19368 ReCast (error-compensating weight shaping for ultra-low-bit), 2611.25971 Kameleo (in-situ activation-precision selection), 2611.21974 Beyond Bitwidth (deployment-constrained mixed precision), 2610.38210 GAAC (lossless KV compression on personal devices), 2610.17531 energy of quantized inference.

## Novelty vs prior work
RegLUT/FairyFuse block registers for ternary kernels; the int8-shard test used full 8-bit `maddubs` and hit saturation (KL 0.054, 13/16). This is the first proposal to make the *fast* instruction exact by shrinking the weight to 7 bits and proving the pair bound, instead of falling back to the scalar exact path (KL 0.00131 but slow) or accepting the 7-bit fast path's 0.00695.

## Mechanism
- Weights per output row: s7 in [-63, 63] with one f32 scale.
- Activations: u8 with zero point 128.
- Inner loop: `vpmaddubsw` (u8 x s7), `vpmaddwd` with ones, i32 accumulate.
- Epilogue: `y = scale * (acc - 128 * sum_w)`; `sum_w` is precomputed per output row, and `scale` is folded once (exact by `fold_scale`).

## Expected effects
- Exactness: KL 0 by construction against the dequantized integer reference (weight quantization error remains, expected 0.002-0.006 from 7-bit).
- Speed: same instruction count as the fast 8-bit path, so the kernel ratio should stay near YMM8/YMM16's 3.33-3.45x at 1t; the integrated epilogue cost is unchanged.
- Bytes: 7-bit packing is 12.5% smaller than int8 if packed; otherwise same 1 byte.

## Falsifiable predictions (pre-registered)
1. The 7-bit `maddubs` output is bit-identical to an f32 dequantized reference of the same 7-bit weights (KL 0, 16/16).
2. Its weight-only KL is between the measured 8-bit exact (0.00131) and 7-bit fast (0.00695), i.e. 0.002-0.006.
3. Kernel speed is within 10% of the 8-bit `maddubs` fast path (same instruction count).
4. Integrated e2e stays below 1.5x unless the epilogue is fixed; this mechanism fixes exactness, not the epilogue.

**Kill criteria:** weight-only KL > 0.01; kernel <1.5x exact scalar; battery regression.

## Lean validation (headless, `lean WeightMath.lean`, exit 0)
- `fold_scale`: `sum ((w*s)*x) = s * sum (w*x)`.
- `pair_bound_7bit`: `a*b + c*d <= 32767` for `a,c <= 255`, `b,d <= 63`.
- `KernelMath.lean` (exit 0) has the zero-point identity and the centered pair bound.

## Residual
No code probe yet: the next step is a YMM8 7-bit `maddubs` variant in the standalone kernel harness, comparing parity and speed against the 8-bit fast and exact scalar paths. The epilogue result from 2153ca56 still decides the integrated path.

## Probe result (cycle 47): exact contract confirmed, speed 10.07x over exact scalar

Commands: `cargo build --release --bin maddubs7` (exit 0); `taskset -c 0-7 ./target/release/maddubs7`. Artifact: `prototypes/super-decode/rust-dispatch/src/bin/maddubs7.rs`, output `maddubs7-local.jsonl`.

- Exact parity against the exact integer reference `sum (x-128)*w`: **4,096/4,096 rows, max abs diff 0**, `sum_w = 302`. The 7-bit `maddubs` path with zero-point correction is exact, as the Lean bound predicted.
- Speed: scalar exact **0.000082 ms/row** vs fast **0.000008 ms/row** = **10.07x**.
- Kill criteria: kernel < 1.5x exact scalar -> **not triggered** (10.07x). Weight-only KL > 0.01 -> **not measured** (needs the real weights and the battery; this probe proves the instruction contract, not 7-bit quantization quality).
- Caveat: 10.07x is over the scalar exact loop, not over the 8-bit fast path, and it excludes the epilogue that made the integrated 8-bit path 0.40x e2e.

Residual: the 16-row epilogue from 2153ca56 still decides the integrated path; real-weight 7-bit KL and the battery are open.

## Real-weight probe (cycle 48): all-7-bit crosses the KL kill; emb-f32 survives narrowly

`prototypes/super-decode/q7-probe/q7_probe.py` (per-output-row symmetric 7-bit, 6 texts, 1 thread, CPU):

| variant | KL mean | KL max | top-1 |
|---|---|---|---|
| all weights 7-bit | **0.01313** | 0.0207 | 0.9672 |
| 7-bit, embedding/head f32 | **0.00620** | 0.0095 | 0.9764 |

Kill criteria: weight-only KL > 0.01 -> **triggered for all-7-bit (0.01313)**; not triggered for emb-f32 (0.0062), which is still 5x the measured 8-bit exact-scalar KL (0.00131) and 2.7x the all-int8 KL (0.00353). The arithmetic contract is exact (cycle 47), but the 7-bit *representation* error is the price: the fast path is only viable with emb/head f32, and only if the battery accepts 0.0062.

Battery: **not run** (product quality gate, outside this worktree's scope).

Residual: the epilogue result from 2153ca56 still decides the integrated speed, and the battery decides whether 0.0062 is acceptable. Without both, 7-bit stays a kernel-only option, not a recommendation.

## Sparse residual correction (cycle 49): marginal, not a rescue

`q7_sparse.py`: 7-bit weights + exact restoration of the top-k residual entries per row (embedding/head f32), 6 texts:

| variant | KL mean | KL max | top-1 |
|---|---|---|---|
| 7-bit, no correction (cycle 48) | 0.00620 | 0.0095 | 0.9764 |
| + 1% sparse correction | 0.00609 | 0.00984 | 0.9776 |
| + 5% sparse correction | 0.00481 | 0.00831 | 0.9836 |

Restoring 5% of entries exactly only moves KL 0.0062 -> 0.0048, still 3.7x the 8-bit exact-scalar KL (0.00131). The residual is spread, not concentrated, so sparse correction is not a rescue. Decision: park the 7-bit direction until the 16-row epilogue and the battery land; no further 7-bit investment.

## Exact 8-bit alternative (cycle 50): nibble split

Lean `Exact8.lean` (headless, exit 0) checks the exact 8-bit path for byte values (`x < 256`): `x = 16*(x/16) + x%16` with both nibbles <= 15; a pair of nibble products is at most `2*15*127 = 3810`, far under the i16 limit; and `(16*xh + xl)*w = 16*(xh*w) + xl*w`. Two `vpmaddubsw` passes (high and low nibble) against the same s8 weights, combined as `16*acc_hi + acc_lo` plus the zero-point correction, are therefore exact with no saturation. Cost is 2 maddubs per 32 elements instead of 1, modeled at 1.5-2x the fast path's instructions. Parity, speed and KL belong to 2153ca56's register-path tests; this is only the machine-checked bound.


## Nibble-split code probe (cycle 51)

`prototypes/super-decode/rust-dispatch/src/bin/nibble8.rs`, 4,096 rows, full-range weights [-127,127] and u8 activations:

- single-pass fast 8-bit: exact on **152/4,096** rows, max abs diff **46,769** - saturation confirmed.
- nibble split (two maddubs passes, `16*acc_hi + acc_lo`, zero-point correction): exact on **4,096/4,096**, max abs diff **0**.
- Speed: per-row time is below the clock resolution in this harness (all variants printed 0.000000 ms), so the ratios 0.97/0.93 are timer noise and are **not** a speed claim. The modeled 1.5-2x instruction cost over the fast path remains unmeasured.

Measured: nibble-split parity is exact where the fast path saturates. Open: speed and battery for XMM4/YMM8/YMM16.


## Speed probe, second attempt (cycle 52)

The first speed numbers were invalid: the timed closures returned a checksum that was discarded, so LLVM removed the loops. Keeping the sinks alive (printed) gives, per row over 4,096 rows, 100 reps:

| kernel | ms/row | vs scalar exact | vs single-pass fast | parity |
|---|---|---|---|---|
| scalar exact | 0.000054 | 1.00x | 0.09x | exact by definition |
| single-pass fast 8-bit | 0.000005 | 10.8x | 1.00x | 152/4,096 (saturates) |
| nibble split exact | 0.000008 | **7.10x** | **0.59x** (1.7x slower) | **4,096/4,096** |

The measured 1.7x cost against the single-pass fast path lands inside the modeled 1.5-2x instruction estimate, and the nibble split is 7.1x faster than the exact scalar loop while staying exact. Battery and the XMM4/YMM8/YMM16 comparison remain open (2153ca56).


## i16-unpack `vpmaddwd` probe (cycle 55)

`nibble8.rs` extended with an unpack-to-i16 `vpmaddwd` kernel (`cvtepu8_epi16`, `cvtepi8_epi16`, `madd_epi16` into i32), 4,096 rows, full-range weights and u8 activations:

| kernel | exact rows | max abs diff | ms/row (one run) | vs scalar | vs fast |
|---|---|---|---|---|---|
| scalar exact | by definition | 0 | 0.000027 | 1.00x | 0.22x |
| single-pass fast 8-bit | 152/4,096 | 46,769 | 0.000006 | 4.5x | 1.00x |
| nibble split exact | 4,096/4,096 | 0 | 0.000007 | 3.99x | 0.86x |
| **i16 unpack `vpmaddwd`** | **4,096/4,096** | **0** | **0.000006** | **4.81x** | **1.04x** |

The i16 path is exact and, in this run, as fast as the fast 8-bit path and 1.20x faster than nibble-split. It is the best exact kernel measured. Caveat: host load makes absolute ms/row vary 2x between runs (the previous run's scalar was 0.000054), so only within-run ratios are claimed. The Maddwd.lean bound explains why it is exact: u8 x s8 <= 32,385 fits i16 and 128 terms fit i32.

## Final register-path numbers from 2153ca56 (cycle 56)

1t vs AVX2 f32: exact8 widen+maddwd 1.24x, nibble 1.53x (XMM4 3.04x, YMM8 3.42x, YMM16 3.23x for the intdot tile overall). Quality: exact8 KL 0.00244 (31/32), 7-bit weight 0.00357 (31/32). Battery cargo 106 pass; run_suites 193 fail with dependencies/baseline the same; the battery does not load int8. These are 2153ca56's measurements; my nibble probe agrees in direction (exact, slower than the saturating fast path).
