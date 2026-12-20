# On Zen3 the SIMD lever is register blocking and fusion, not wider vectors

**Claim.** The Ryzen 7 5800X is Zen3: AVX2 with FMA, no AVX-512. The dot kernel already carries four independent accumulators, so the remaining wins are structural: keep a block of keys and the output accumulator in registers instead of calling a dot and an axpy per key, fuse elementwise chains, and let the compiler see independent partial sums. Measured on the attention shape, blocking 64 keys is 1.57x faster than per-key calls.

**Cross-paper evidence.**
- GFortran/ifx SIMD study (2612.04381): GFortran's inner product widened the multiply but did a horizontal reduction every iteration, giving "only a 1.05x AVX2 speedup and no material benefit from forced ZMM execution", while ifx with "independent partial accumulators" reached "a maximum speedup of 15.82x." SGEMM reached 4.38x with GFortran and 12.21x with ifx. The paper also found that "IFX-AVX512-AUTO selected YMM arithmetic for both workloads despite targeting the AVX-512 architecture" and that 100% vector capacity usage did not imply the fewest clockticks.
- AVXMIKE (2612.21485): hand-tailored AVX-512 integer FMA and reorganized independent operations give 2.17-2.93x keygen and 2.38-3.20x exchange on an i7-11800H, and 2.14-2.84x / 2.92-3.97x on a Ryzen 7 9700X.
- Autovesk in MLIR (2612.21880): global SIMD packing beats LLVM's greedy SLP by "1.08x to 1.14x" and the original Autovesk by "1.14x to 1.23x."
- vla.simd (2609.24274): shared SIMD micro-kernels give "approximately 1.4x median speedup over compiled PyTorch references while preserving fp32 numerical fidelity."
- FairyFuse (2604.20913): fusing "the eight real-valued sub-GEMVs of each widely-linear layer into a single AVX-512 loop using masked additions and subtractions, with zero floating-point multiplications" yields a 29.6x kernel speedup.
- RegLUT (2612.08817): keeping "a block of partial sums in vector registers" instead of memory is the mechanism behind its 1.69x prefill gain over Vec-LUT.

**Rebar applicability.** Direct. `dot_avx2` in `kernels_simd.rs` already uses four FMA accumulators over 32-element chunks, which is the pattern the Fortran study says matters. What has not been done is the attention-side blocking: the standalone `attr_cost` harness measures per-key dot+axpy calls at 115.50 ns/key against 73.65 ns/key when a 64-key block keeps score and accumulation in registers, a 1.57x difference on exactly Rebar's head width (hd=32, stride 128). Elementwise fusion (silu-mul, softmax-exp) is the other candidate; `attr_silu` exists to price the divide versus a Newton-refined reciprocal.

**Risk.** (1) Diminishing returns: attention is a smaller share of decode than the weight matvecs, so a 1.57x attention kernel may be a few percent end to end. (2) Code complexity and register pressure can make the compiler spill, reversing the gain. (3) Any reassociation changes floating-point results; Rebar's parity tests may reject it even when the error is tiny.
