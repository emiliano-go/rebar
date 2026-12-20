# Sources

## 2603.15954 - MobileLLM-Flash: Latency-Guided On-Device LLM Design (2026-03-16)
https://arxiv.org/abs/2603.15954
- Kendall tau: "#params vs. latency per tok 0.40 0.40; FLOPs vs. latency per tok 0.46 0.55."
- "up to 1.8x and 1.6x faster prefill and decode on mobile CPUs with comparable or superior quality."

## 2605.27435 - When NPUs Are Not Always Faster: A Stage-Level Analysis of Mobile LLM Inference (2026-05-22)
https://arxiv.org/abs/2605.27435
- "CPUs outperform NPUs in the compute-intensive Prefill stage (up to 1.6x), while NPUs provide only limited acceleration in the memory-bound Decode stage (1.05-1.2x)."
- "increasing NPU offloading leads to higher energy consumption (up to 51%)."

## 2607.05475 - Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference (2026-07-06)
https://arxiv.org/abs/2607.05475
- "Framework-induced performance gaps are substantially amplified on NPUs, reaching up to 10x."
- "tuning CPU frequency alone reduces energy consumption by up to 39.7%."

## 2609.08307 - A Measurement Study of LLM Inference Trade-offs Across Edge Continuum Hardware (2026-09-08)
https://arxiv.org/abs/2609.08307
- "CPU-only execution is consistently dominated in latency for our workload."
- "parameter count and downloaded weight-file size alone do not reliably predict observed accuracy or latency."

## 2604.09083 - EdgeFlow: Fast Cold Starts for LLMs on Mobile Devices (2026-04-10)
https://arxiv.org/abs/2604.09083
- "EdgeFlow reduces cold-start latency by up to 4.07x compared with three state-of-the-art mobile LLM inference frameworks."

## 2610.34717 - VLA-HWBench: Where the Time Goes When VLA Models Run on Edge Hardware (2026-10-26)
https://arxiv.org/abs/2610.34717
- "parameter count explains at most 15% of latency variance."
- "CPU preprocessing grows from 12% to 39% of the GR00T N1.7 call."

## 2612.05714 - Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls (2026-12-03)
https://arxiv.org/abs/2612.05714
- "shape-aware placement improves average prefill/decode throughput by 32.9%/20.2% over ... FCFS ... and 253.8%/12.6% over the CPU-only strategy."

## 2611.27997 - MemVanta (2026-08-25)
https://arxiv.org/abs/2611.27997
- 47.50% lower peak RSS but 45.82 -> 3.15 tok/s prompt processing and 7.76 -> 1.52 tok/s generation.

## Rebar internal measurements (2026-12-19)
- `bench`: load 86.9 ms in a cold process; resident 19.7 MB.
- `loadbench`: load median 8.2 ms warm (runs 7.4-10.6 ms).
- `prefixbench`: peak RSS 37.4 MiB.
