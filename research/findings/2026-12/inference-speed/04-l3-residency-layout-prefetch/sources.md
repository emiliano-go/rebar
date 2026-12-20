# Sources

## 2611.37426 - GPUFREELINSCALELLM: Architecting Memory Hierarchy for Scalable LLM Inference on SIMD Multicores (2026-11-27)
https://arxiv.org/abs/2611.37426
- "reduced arithmetic work increases weight-consumption rates, making L2 latency a primary scaling bottleneck."
- "The D12/K1 configuration (12 cache lines ahead, degree 1) achieves an L2 demand-miss rate of approximately 3.3% up to 16 cores."
- "up to 12.20x SIMD speedup on a single core and 71.23x overall speedup on 64 cores over the single-core non-SIMD baseline."

## 2611.07105 - NUMA-Torch (2026-11-04)
https://arxiv.org/abs/2611.07105
- Kernels shift "toward the higher-bandwidth L3 and L2 cache tiers, increasing overall throughput (GFLOPS)."

## 2603.09216 - PIM-SHERPA: Software Method for On-device LLM Inference (2026-03-10)
https://arxiv.org/abs/2603.09216
- "DRAM double buffering (DDB), which keeps a single PIM-aware weights in the non-cacheable region while prefetching the swizzled weights of the next layer into small cacheable buffers."
- "approximately 47.8-49.7% memory capacity savings while maintaining comparable performance to the theoretical maximum."

## 2607.14618 - PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference (2026-07-16)
https://arxiv.org/abs/2607.14618
- "compiler layout regularization reduces activation reorder traffic by up to 70.8%."

## 2611.17526 - User-Schedulable Approximations for Quantized Tensor Programs (2026-11-12)
https://arxiv.org/abs/2611.17526
- "our kernels reach at least 95% of the speed of GGML's format-specific kernels in 91.0% of the cases that have one, with a median speedup of 1.13x."

## 2612.08817 - RegLUT (2026-12-05)
https://arxiv.org/abs/2612.08817
- "Sizing the tile to the Orin's L1 gives 1.15-1.28x."
