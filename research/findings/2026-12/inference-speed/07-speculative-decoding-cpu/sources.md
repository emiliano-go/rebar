# Sources

## 2610.28671 - Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation (2026-10-17)
https://arxiv.org/abs/2610.28671
- "SubTernary achieves a 1.35x speedup over llama.cpp speculative decoding and 3.99x over autoregressive decoding, maintaining O(1) rollback latency."
- "unified graph caching (+1.23x stepwise) and transactional KV isolation (+1.09x stepwise) account for +35.0% of throughput gains."

## 2605.26558 - Cassandra: Enabling Reasoning LLMs at Edge via Self-Speculative Decoding (2026-05-26)
https://arxiv.org/abs/2605.26558
- "up to 2.41x speedup over the BF16 baseline without additional training."
- "on Llama 3 8B running on an NVIDIA GeForce RTX 4090, Cassandra generates 1.81x more tokens under the same memory budget compared to Eagle-3."

## 2605.16786 - Lever: Speculative LLM Inference on Smartphones (2026-05-16)
https://arxiv.org/abs/2605.16786
- "reduces inference latency by an average of 2.93x over baseline flash-offloaded inference and 1.50x over conventional speculative decoding."

## 2512.22420 - Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving (2025-12-27)
https://arxiv.org/abs/2512.22420
- "up to 14.76% higher throughput than standard speculative decoding and up to 20.18% lower latency."
- "it improves throughput in low-load, memory-bound systems but degrades performance in high-load, compute-bound environments due to verification overhead."

## 2609.33184 - Resource-Efficient Speculative Decoding for Long-Context LLM Serving (2026-09-27)
https://arxiv.org/abs/2609.33184
- "average output throughput ranges from 1.44x to 2.82x that of the offloading baselines."

## 2612.01605 - Prompt-Based Speculative Decoding for Grammatical Error Correction (2026-12-01)
https://arxiv.org/abs/2612.01605
- "Prompt-based drafting reaches a 12.24x speedup at batch size 1, whereas a draft-model baseline is slower than autoregressive decoding in 53 of 60 configurations."

## 2612.08817 - RegLUT (2026-12-05)
https://arxiv.org/abs/2612.08817
- "with these models speculation is itself slower than plain decoding (0.41-0.62x), so we claim no speedup from it."

## Rebar internal: decoder-rs/src/bin/specbench.rs (measured 2026-12-19 in this scan)
Local harness, prompt-lookup drafting plus batched verification:
- k=8: sequential 2,989 tok/s, speculative 1,552 tok/s, 0.52x, 45 accepted of 83 iterations, stream match true.
- k=32: 3,480 vs 1,573 tok/s, 0.45x.
- k=64: 3,550 vs 1,515 tok/s, 0.43x.
- Header verdict from earlier runs: 0.72x (k=8) / 0.92x (k=32), acceptance ~52%/token, and verify chunks of 4-9 tokens "only amortize at chunk>=64 (9644 vs 2370 tok/s single-step on the Ryzen 7 5800X)."
