# Batching is the biggest serving lever, and prefill/decode interference is its tax

**Claim.** A decode step reads the weights once for the whole batch, so batch size amortizes the dominant cost of finding 01. The published wins are large but always come with a scheduling problem: a new long prefill stalls tokens for requests already decoding, and prefix/KV memory caps how many requests can share the weights. Continuous batching plus admission control is worth more than any single kernel on a CPU server.

**Cross-paper evidence.**
- PDScope (2610.39216), phase-aware MoE offloading: "2.5-10.3x higher prefill throughput and 2.1-6.1x higher decode throughput than existing systems", because prefill is compute-bound and decode is I/O-bound and the two want opposite transfer policies.
- Prism / Two Birds (2612.14893), unified prefill+decode routing from one prefill pass: "reduces E2E P99 latency by up to 95.7% compared with existing routing approaches."
- EvoDP (2612.26085): "cuts logical KV traffic by 45.6% and raises 4 s TTFT goodput by 3.9% ... while lowering TTFT p99 by 44.6%."
- Premix (2612.17776), hybrid-model cache co-scheduling: "2.8-7.1x higher throughput, 1.9-2.0x lower mean time-to-first-token (TTFT), and 2.2-3.5x lower P99 TTFT."
- Decode-Latency Feedback Prefill (2609.38386) is the honest counterweight: P99 inter-token latency falls 24.8-30.1%, but "mean P99 time to first token increases 34.8%" and "the mechanism does not generalize to Qwen3-8B, Qwen3-32B, or a two-GPU tensor-parallel configuration."
- Prefix-Cache Thrashing (2612.29390): above the all-miss capacity, FCFS prefix caches collapse; a one-minute surge multiplied median session latency by "at least 20.8-35.4x" and uncached prefill tokens by "9.5-25.9x". Admission control restored hits.
- Write, Return, Reserve (2612.02487): returning unused KV to the OS "raises throughput 1.17-1.26x below CPU saturation. Once the CPU is saturated, throughput is similar."
- mzCache (2609.01338): 2.1-5.5x lower time-to-first-token under mobile multitasking by restoring evicted LLM memory instead of recomputing.

**Rebar applicability.** `decode_many(batch=32)` already exists. With 12.4 MB of weights, a batch of B reads them once instead of B times, so the weight-traffic term per token falls by up to B; what grows is compute, KV traffic and scheduling. Rebar's KV at the 2048 window is roughly 16.8 MB per request (8 layers x 2 x 2048 x 128 x 4 B), already larger than the weights, so at long context the KV stream, not the weights, limits batch size. At the 128 window it is about 1 MB per request and batching is much cheaper. The prefix cache (paged, refcounted, tenant-namespaced) is exactly the mechanism the prefix-thrashing paper says needs an admission cap.

**Risk.** (1) Latency: throughput batching raises per-request inter-token latency, so an SLO must be declared first. (2) KV memory: batch x window x layers can exceed L3 and then DRAM. (3) Cache thrashing: unbounded concurrency destroys prefix hits, as the 20.8-35.4x result shows. (4) Prefill interference: a long prompt can stall decodes; chunked prefill has a tunable cost and a negative result on generalization.
