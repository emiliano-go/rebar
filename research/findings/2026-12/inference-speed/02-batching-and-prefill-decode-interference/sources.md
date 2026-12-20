# Sources

## 2610.39216 - PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference (2026-10-29)
https://arxiv.org/abs/2610.39216
- "Prefill is then compute-bound and benefits from aggressive GPU loading, while decode is I/O-bound and requires conservative PCIe transfers."
- "PDScope achieves 2.5-10.3x higher prefill throughput and 2.1-6.1x higher decode throughput than existing systems."

## 2612.14893 - Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving (2026-12-09)
https://arxiv.org/abs/2612.14893
- "Under high-load serving scenarios, Prism reduces E2E P99 latency by up to 95.7% compared with existing routing approaches."

## 2612.26085 - EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving (2026-12-16)
https://arxiv.org/abs/2612.26085
- "EvoDP cuts logical KV traffic by 45.6% and raises 4 s TTFT goodput by 3.9% over token-count balancing, while lowering TTFT p99 by 44.6% against cache-aware routing."

## 2612.17776 - Premix: Towards Optimal Caching for Hybrid LLM Serving (2026-12-10)
https://arxiv.org/abs/2612.17776
- "Premix achieves 2.8-7.1x higher throughput, 1.9-2.0x lower mean time-to-first-token (TTFT), and 2.2-3.5x lower P99 TTFT on average than state-of-the-art LLM serving systems."

## 2609.38386 - Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits (2026-09-29)
https://arxiv.org/abs/2609.38386
- "three paired 100-request trials reduce P99 inter-token latency by 24.8%, 30.1%, and 28.2% ... with exact output agreement."
- "mean P99 time to first token increases 34.8% while remaining inside the declared SLO."
- "the mechanism does not generalize to Qwen3-8B, Qwen3-32B, or a two-GPU tensor-parallel configuration."

## 2612.29390 - Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving (2026-12-17)
https://arxiv.org/abs/2612.29390
- "a 1-minute surge of 200 sessions triggered persistent KV-cache thrashing almost devoid of hits to run end (30/30 initial 7B/8B runs ...), multiplying median session latency by at least 20.8-35.4x where reached and uncached prefill tokens by 9.5-25.9x."
- "Bounding concurrent sessions prevented thrashing via lossless queuing (30/30 runs) or shedding."

## 2612.02487 - Write, Return, Reserve: KV Memory for Multi-User CPU LLM Servers under a Memory Budget (2026-11-27)
https://arxiv.org/abs/2612.02487
- "unmodified llama.cpp uses 12.3 times as much peak memory."
- "extra concurrency raises throughput 1.17-1.26 below CPU saturation. Once the CPU is saturated, throughput is similar."

## 2609.01338 - mzCache: On-Device LLM Memory Management under Multitasking (2026-09-01)
https://arxiv.org/abs/2609.01338
- "mzCache achieves 2.1-5.5x reduction in Time-to-First-Token compared to storage-backed partial offload."
