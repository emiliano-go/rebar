# Ultra-low-bit CPU kernels are the biggest published wins, but they assume ternary weights

**Claim.** The largest CPU speedups in the scan (up to 95x) come from 1.58-bit/ternary kernels that replace multiplies with additions and table lookups. Those gains require a model trained or distilled to ternary, which Rebar is not and cannot become without retraining. The transferable parts are the mechanics: register-blocked partial sums, shared table construction across threads, and avoiding per-token table rebuilds. For Rebar, int8 weight-only is the realistic next step, and Zen3 has no int8 VNNI dot product, so its advantage over f16 is not guaranteed.

**Cross-paper evidence.**
- T-SAR (2511.13676): in-register LUT generation for ternary CPU inference, "5.6-24.5x and 1.1-86.2x improvements in GEMM latency and GEMV throughput", with 3.2% power and 1.4% area overhead in SIMD units, and "2.5-4.9x the energy efficiency of an NVIDIA Jetson AGX Orin."
- Vec-LUT (2512.06443): a unified LUT across parallel tokens, integrated into llama.cpp, "outperforms state-of-the-art baselines by up to 4.2x" on 5 edge devices across 3 LLMs.
- RegLUT (2612.08817): register-blocked partial sums give 1.69x over Vec-LUT and 2.97x over llama.cpp's ternary kernel, with 28% less energy than Vec-LUT. Crucially, "on cores with wide int8 matrix units (ARM i8mm and SME, Intel AMX) the ratio falls below 1 and the model recommends the dot path."
- Litespark (2605.06485): SIMD add/sub kernels reach "18.15x higher throughput, 7.15x faster time-to-first-token and 6.03x memory reduction compared to standard PyTorch inference on Apple Silicon, with comparable or higher throughput speedups up to 95.81x on Intel and AMD processors."
- FairyFuse (2604.20913): 16x weight compression, 29.6x kernel, 32.4 tok/s on one Xeon, 1.24x over llama.cpp Q4_K_M at near-lossless quality.
- Ternix (2611.36480): a distilled ternary 9B decodes "32.19 tokens/s on an Intel Core Ultra 5 laptop and 51.85 tokens/s on Apple M6" with a 2.53 GB weight file, scoring 76.9% of its BF16 teacher.
- BITCOS (2609.16338): a better ternary layout alone improves CPU decode 1.18x, showing layout is separable from the arithmetic.
- PolyQ (2607.14618): mixed 2/3/4/8/16-bit channels with compiler layout regularization are "stable quality scaling from 3-6 b" and improve perplexity 2.4-32.1% at a 3 b target.

**Rebar applicability.** Partial. Rebar's 3.08M weights are f32 today and 12.4 MB; an 8-bit weight-only encoding would be ~3.1 MB, comfortably inside L3, and a 4-bit one ~1.55 MB. But (a) ternary requires retraining, which is out of scope; (b) Zen3 has AVX2 but no VNNI, so int8 dot products are unpack + `vpmaddwd`-style work, and RegLUT's own result says the dot path wins only when wide int8 units exist; (c) a 3M model has little redundancy to absorb quantization error. The most useful idea is RegLUT's: build the dequantization table once per weight block and share it across threads, rather than per token tile.

**Risk.** (1) Quality loss on a tiny model is proportionally larger and Rebar's q8 measurement already flips answers. (2) Without VNNI, unpacking can cost more than the bytes saved, as MemVanta's throughput collapse illustrates. (3) Table build cost per tile can dominate at small layer sizes, which is exactly the regime Rebar is in.
