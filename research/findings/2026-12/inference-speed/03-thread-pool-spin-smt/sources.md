# Sources

## 2610.28671 - Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation (2026-10-17)
https://arxiv.org/abs/2610.28671
- "unified graph caching (+1.23x stepwise) and transactional KV isolation (+1.09x stepwise) account for +35.0% of throughput gains over native llama.cpp speculative decoding."
- "the ternary kernel provides a +6.0% speedup, our systems context and cache management dominate performance."

## 2612.08817 - RegLUT (2026-12-05)
https://arxiv.org/abs/2612.08817
- "The gain from sharing grows with the thread count, to 1.84 at six threads."

## 2611.07105 - NUMA-Torch: Compiler-Driven NUMA-Aware LLM Prefill on Multi-Socket CPUs (2026-11-04)
https://arxiv.org/abs/2611.07105
- "prefill speedups of up to 2.63x on a dual-socket Haswell platform, up to 1.87x on a dual-socket Cascade Lake platform, and up to 2.27x on a four-socket Haswell-EX platform."
- Single-socket execution is described as "the worst option by a wide margin; it runs slower than default in 143 of 144 configurations" (its geometric-mean speedup is reported only as a figure, not as text).

## 2612.28865 - autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing (2026-12-17)
https://arxiv.org/abs/2612.28865
- "runs 16 parallel programs 1.21x and 1.38x faster than NUMA balancing when threads stay on their CPUs, and 1.27x and 1.32x faster after we move the threads to another node."

## 2611.37426 - GPUFREELINSCALELLM: Architecting Memory Hierarchy for Scalable LLM Inference on SIMD Multicores (2026-11-27)
https://arxiv.org/abs/2611.37426
- "The D12/K1 configuration (12 cache lines ahead, degree 1) achieves an L2 demand-miss rate of approximately 3.3% up to 16 cores."
- "Scaling memory-controller resources with core count restores scalability, achieving up to 127.55x speedup on 64 cores."

## 2609.07862 - Parallelizing the Factorial Space: Multi-Core OpenMP Scaling and Scalable SIMD Acceleration (2026-09-07)
https://arxiv.org/abs/2609.07862
- "On a 6-core processor, the multi-threaded engine delivers a 5.25x throughput gain."
- "Hyper-Threading virtual cores yield zero additional throughput due to physical SIMD port saturation."
