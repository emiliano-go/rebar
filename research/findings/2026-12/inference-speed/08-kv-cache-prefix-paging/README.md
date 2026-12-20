# KV work pays at long context and across requests, not inside a short decode

**Claim.** KV compression and paging mainly buy capacity and reuse, not raw single-request speed. The exceptions are large: prefix reuse turns a prefill into a millisecond-scale restore, and lazy KV commitment multiplies how many requests a CPU server can hold. Rebar already has a paged, refcounted, tenant-namespaced prefix cache; the remaining wins are admission control, f16 KV, and not pinning KV that no request can reuse.

**Cross-paper evidence.**
- Gemma 4 K=V sharing (2611.23035): storing one row instead of key+value cuts steady decode KV per request "by a factor of 1.34 to 1.40" and raises decode tokens per step "1.38 times" for 16K prompts, bit-identically in real arithmetic.
- SparDA (2606.04511): decoupled sparse attention with a forecast projection gives "up to 1.25x prefill speedup and 1.7x decode speedup over the sparse-attention offload baseline", and up to 5.3x higher decode throughput from larger feasible batches.
- LiteCache (2511.14510): query-similarity-driven KV reuse with overlapped prefetch improves decoding throughput "by 10.7-224.2%" and supports sequences beyond 1M.
- Prefix-Cache Thrashing (2612.29390): without admission control, a surge collapses hit rate and inflates median latency 20.8-35.4x and uncached prefill tokens 9.5-25.9x.
- LazySweep (2612.28038): a cached token costs "10-50x less than a recomputed one", and the rent-or-buy sweep rule stays "within 6.8% of the optimum" while a fixed schedule is up to 13.5% off.
- Write, Return, Reserve (2612.02487): lazy KV commit plus returning finished pages cuts peak memory 12.3x and raises throughput 1.17-1.26x below saturation.
- mzCache (2609.01338): restoring evicted KV instead of recomputing cuts TTFT 2.1-5.5x under mobile multitasking.
- CXL-SSD prefix caching (2609.26828): chunk-aware, layerwise-pipelined KV movement reduces TTFT up to 4.03x over a stock CXL-SSD.
- Premix (2612.17776): co-scheduling KV and recurrent caches in hybrid models gives 2.8-7.1x throughput.

**Rebar applicability.** Strong for serving, weak for a single decode. At the 2048 window Rebar's KV is about 16.8 MB per request (8 layers x 2 x 2048 x 128 x 4 B), larger than the weights; at 128 it is about 1 MB. Measured on host A with `prefixbench`: restoring a 1024-byte prefix takes 0.972 ms against 67.23 ms of prefill (69x), and 2048 takes 0.963 ms against 124.48 ms (129x), using 4.5 MiB of cache for 1,163 pages. Batched forced grammar runs are 1.21x over per-byte decode. The direct KV-quantization win is smaller: f16 KV would halve the 16.8 MB, but Rebar's precision gate is strict.

**Risk.** (1) KV quantization changes logits; f16 is safer than int8. (2) Prefix sharing must keep tenant isolation, which Rebar's page namespacing already does. (3) Admission caps trade throughput for tail latency. (4) Cache memory competes with weights in L3.
