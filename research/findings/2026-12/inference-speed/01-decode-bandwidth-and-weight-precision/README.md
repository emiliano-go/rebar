# Decode is bytes-moved bound: weight precision beats kernel tuning

**Claim.** For a 3.08M-parameter, 12.4 MB model, one decode step reads every weight once and does almost no arithmetic per byte. Measured decode throughput sits at 86-87% of the machine's L3 read bandwidth, so the reliable decode lever is reducing weight bytes (f16 now, int8 later), not shaving instructions. Any precision change must be phase-aware: the current f16 path helps decode and badly hurts batched prefill.

**Cross-paper evidence.**
- RegLUT (2612.08817) shows weight bytes dominate on edge CPUs: "on an Apple M1 a 4-bit multiply kernel that reads more than twice the weight bytes can beat the best batched LUT kernel on every weight shape." Its batched prefill kernel is 1.69x over Vec-LUT and 2.97x over llama.cpp's ternary kernel.
- FairyFuse (2604.20913) reports that 16x weight compression "shifts memory-bound GEMV toward the compute regime on bandwidth-limited CPUs", with a 29.6x kernel speedup and 1.24x end-to-end over llama.cpp Q4_K_M at near-lossless quality (WikiText-2 ppl 5.52 vs 5.47 FP16).
- BITCOS (2609.16338) gets 1.18x CPU decode purely from a denser ternary weight layout, with no arithmetic change.
- Gemma 4 K=V caching (2611.23035) cuts KV bytes 1.34-1.40x and raises decode tokens per step 1.38x, the same bytes-to-speed relation on the KV side.
- The llama.cpp quantization evaluation (2601.14277) measures CPU prefill and decode throughput across 3-8 bit formats, confirming that the throughput ranking is format- and phase-dependent rather than monotone in bit width.
- A negative control: MemVanta (2611.27997) cuts peak RSS 47.5% but drops prompt processing from 45.82 to 3.15 tok/s and generation from 7.76 to 1.52 tok/s. Memory savings that add unpacking or paging work are not speed.

**Rebar applicability.** Direct. `REBAR_RS_F16=1` already exists and keeps arithmetic in f32 while storing halves. On host A this scan measured (bench, 2048-byte prefill / 128-byte decode, 7 reps, median):

| threads | f32 decode | f16 decode | f32 prefill | f16 prefill |
|---|---|---|---|---|
| 1 | 2,887 tok/s | 4,403 tok/s (1.52x) | 6,752 tok/s | 5,044 tok/s (0.75x) |
| 8 | 4,438 tok/s | 5,532 tok/s (1.25x) | 12,825 tok/s | 5,315 tok/s (0.41x) |

The decode gain matches the 1.8x already recorded in the decoder doc. The prefill regression is new: the batched prefill path does not exploit f16 weights, so enabling f16 globally trades a large prefill loss for a decode win. int8 could roughly double the decode gain again, but the doc's own measurement is that per-row q8 drifts about 10x the smallest decision margin and flips answers.

**Risk.** (1) Accuracy: f16 weights with f32 arithmetic is the only safe step today; int8 needs per-row scales and a battery gate. (2) Phase split: enabling f16 for decode only requires a per-phase policy, which is a code change, not a flag. (3) L3 capacity: f16 shrinks the working set from 12.4 MB to 6.2 MB, which should reduce cache pressure, yet prefill still regressed, so the cause is the kernel path rather than capacity. (4) Conversion cost: a dequantize-on-read path can erase the byte savings, as MemVanta shows.
