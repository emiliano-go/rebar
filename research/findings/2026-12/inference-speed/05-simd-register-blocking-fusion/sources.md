# Sources

## 2612.04381 - GFortran and ifx SIMD Performance on Intel Tiger Lake (2026-11-29)
https://arxiv.org/abs/2612.04381
- "GFortran widened the multiplication but performed horizontal reduction within each vector-loop iteration, yielding only a 1.05x AVX2 speedup and no material benefit from forced ZMM execution."
- "ifx generated independent partial accumulators and achieved a maximum speedup of 15.82x."
- "IFX-AVX512-AUTO selected YMM arithmetic for both workloads despite targeting the AVX-512 architecture."

## 2612.21485 - AVXMIKE: Accelerating MIKE with AVX-512 on x86 Processors (2026-12-14)
https://arxiv.org/abs/2612.21485
- "AVXMIKE accelerates complete Keygen and Exchange by 2.17--2.93x and 2.38--3.20x on the Intel Core i7-11800H, and by 2.14--2.84x and 2.92--3.97x on the AMD Ryzen 7 9700X."

## 2612.21880 - Improving Global SIMD Packing for Static Kernels with Irregular Memory Accesses (2026-12-14)
https://arxiv.org/abs/2612.21880
- "Autovesk+idiom achieves 1.08x to 1.14x speedup over LLVM's SLP vectorizer, and 1.14x to 1.23x over the original Autovesk."

## 2609.24274 - vla.simd: Efficient CPU Inference for Language-Conditioned Manipulation (2026-09-21)
https://arxiv.org/abs/2609.24274
- "approximately 1.4x median speedup over compiled PyTorch references while preserving fp32 numerical fidelity."

## 2604.20913 - FairyFuse (2026-04-22)
https://arxiv.org/abs/2604.20913
- "fusing the eight real-valued sub-GEMVs of each widely-linear layer into a single AVX-512 loop using masked additions and subtractions, with zero floating-point multiplications."
- "29.6x kernel speedup while offering little benefit on GPUs."

## 2612.08817 - RegLUT (2026-12-05)
https://arxiv.org/abs/2612.08817
- RegLUT "keeps a block of partial sums in vector registers, and builds each table once across threads."
