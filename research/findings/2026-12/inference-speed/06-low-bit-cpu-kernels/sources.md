# Sources

## 2511.13676 - T-SAR: A Full-Stack Co-design for CPU-Only Ternary LLM Inference via In-Place SIMD ALU Reorganization (2025-11-17)
https://arxiv.org/abs/2511.13676
- "5.6-24.5x and 1.1-86.2x improvements in GEMM latency and GEMV throughput, respectively, with only 3.2% power and 1.4% area overheads in SIMD units."
- "up to 2.5-4.9x the energy efficiency of an NVIDIA Jetson AGX Orin."

## 2512.06443 - Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices (2025-12-06)
https://arxiv.org/abs/2512.06443
- "Vec-LUT outperforms state-of-the-art baselines by up to 4.2x" on 5 edge devices across 3 LLMs; integrated into llama.cpp.

## 2612.08817 - RegLUT (2026-12-05)
https://arxiv.org/abs/2612.08817
- "on cores with wide int8 matrix units (ARM i8mm and SME, Intel AMX) the ratio falls below 1 and the model recommends the dot path."
- "up to 1.69x over Vec-LUT and up to 2.97x over llama.cpp's ternary kernel ... while using up to 28% less energy than Vec-LUT."

## 2605.06485 - Litespark Inference for CPUs: Ultra-Fast SIMD Framework for Ternary Language Models (2026-05-07)
https://arxiv.org/abs/2605.06485
- "18.15x higher throughput, 7.15x faster time-to-first-token and 6.03x memory reduction ... with comparable or higher throughput speedups up to 95.81x on Intel and AMD processors."

## 2604.20913 - FairyFuse (2026-04-22)
https://arxiv.org/abs/2604.20913
- "16x weight compression ... yielding a 29.6x kernel speedup"; "32.4 tokens per second on a single Intel Xeon 8558P, outperforming llama.cpp Q4_K_M by 1.24x."

## 2611.36480 - Ternix: Learning and Deploying Ternary Language Models with Shared Scaling (2026-11-26)
https://arxiv.org/abs/2611.36480
- "decoding at 32.19 tokens/s on an Intel Core Ultra 5 laptop and 51.85 tokens/s on Apple M6" with "a 2.53 GB CPU execution weight file."

## 2609.16338 - Breaking the 1.58-bit Barrier for Ternary LLMs (2026-09-14)
https://arxiv.org/abs/2609.16338
- "decode throughput improves by up to 1.18x on CPUs and 1.27x on GPUs."

## 2607.14618 - PolyQ (2026-07-16)
https://arxiv.org/abs/2607.14618
- "PolyQ provides stable quality scaling from 3--6 b and improves perplexity by 2.4--32.1% over prior methods at a 3 b target."
