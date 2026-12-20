# Sources

## 2611.23035 - Storing the Gemma 4 K=V Cache Once (2026-11-17)
https://arxiv.org/abs/2611.23035
- "steady decode KV memory per request falls by a factor of 1.34 to 1.40 at 32K to 64K tokens."
- "ran 1.38 times the stock decode tokens per step for 16K-token prompts."

## 2606.04511 - SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference (2026-06-03)
https://arxiv.org/abs/2606.04511
- "up to 1.25x prefill speedup and 1.7x decode speedup over the sparse-attention offload baseline."

## 2511.14510 - LiteCache: A Query Similarity-Driven, GPU-Centric KVCache Subsystem (2025-11-18)
https://arxiv.org/abs/2511.14510
- "improving decoding throughput by 10.7-224.2% on both H100 and A40 GPUs and easily supporting sequence lengths beyond 1M."

## 2612.29390 - Prefix-Cache Thrashing (2026-12-17)
https://arxiv.org/abs/2612.29390
- "multiplying median session latency by at least 20.8-35.4x where reached and uncached prefill tokens by 9.5-25.9x."

## 2612.28038 - Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching (2026-12-17)
https://arxiv.org/abs/2612.28038
- "a token behind an unchanged prefix costs 10-50x less than a recomputed one."
- "LazySweep always stays within 6.8% of the optimum, whereas a fixed schedule tuned to each ratio is up to 13.5% off."

## 2612.02487 - Write, Return, Reserve (2026-11-27)
https://arxiv.org/abs/2612.02487
- "unmodified llama.cpp uses 12.3 times as much peak memory."
- "extra concurrency raises throughput 1.17-1.26 below CPU saturation."

## 2609.01338 - mzCache (2026-09-01)
https://arxiv.org/abs/2609.01338
- "2.1-5.5x reduction in Time-to-First-Token compared to storage-backed partial offload."

## 2609.26828 - Bridging LLM Serving and CXL-SSDs with Chunk-Aware KV Cache Management (2026-09-20)
https://arxiv.org/abs/2609.26828
- "reduces average TTFT over a stock CXL-SSD by up to 2.6x with compute asynchronous prefetching and 4.03x with layerwise prefetching."

## 2612.17776 - Premix (2026-12-10)
https://arxiv.org/abs/2612.17776
- "2.8-7.1x higher throughput ... than state-of-the-art LLM serving systems."

## Rebar internal: decoder-rs/src/bin/prefixbench.rs (run 2026-12-19 in this scan)
- 1024-byte prefix: prefill 67.23 ms, restore 0.972 ms, 69x.
- 2048-byte prefix: prefill 124.48 ms, restore 0.963 ms, 129x; 1,163 pages, 4.5 MiB in memory.
- Constrained decode 64 bytes: per-byte 9.104 ms, batched 7.512 ms, 1.21x.
