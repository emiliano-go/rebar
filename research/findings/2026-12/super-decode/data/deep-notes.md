# Deep-read notes (full text fetched from arXiv HTML)

## 2610.28671 SubTernary - CPU speculative decoding
- Unified graph caching for draft+target contexts; transactional KV isolation for O(1) rollback.
- Systems runtime = +35.0% throughput; ternary AVX2 kernel = +6.0%. Context/cache management dominates the kernel.
- Motivates: speculation wins only when the runtime stops re-instantiating contexts and re-synchronizing thread pools per speculative step.

## 2605.26558 Cassandra - self-speculative decoding at edge
- Self-draft without extra training; up to 2.41x over BF16 baseline.
- Reasoning workloads make decode dominate; batching raises throughput but adds latency.
- Quantization + speculation are complementary (compression frees memory for draft/KV).
- Motivates: a draft that shares the target's weights/KV avoids the memory tax that kills separate drafts on a small device.

## 2512.22420 Nightjar - adaptive speculative serving
- Speculation helps in the low-load memory-bound regime and hurts in the high-load compute-bound regime: verification overhead is not free.
- Reclaims draft-model memory for KV cache, enabling larger batches.
- Up to +14.76% throughput and -20.18% latency vs standard SD under dynamic arrivals.
- Motivates: speculation must be gated by load and by whether the verify pass is bandwidth- or compute-bound.

## 2612.08817 RegLUT - register-blocked ternary CPU kernels
- Batched ternary inference is *not* memory bound at these batch sizes; matmul is 71-97% of prefill time, so kernel inefficiency dominates.
- Up to 1.69x over Vec-LUT and 2.97x over llama.cpp ternary, bit-exact, 28% less energy.
- Motivates: at small batch, compute efficiency of the inner loop matters more than bytes; at large batch the balance flips. Register blocking is the shared mechanism.

## 2612.01605 PAN-SD - prompt-based speculative decoding for GEC
- Position-aware n-gram drafting raises acceptance in every configuration; 12.24x at batch 1.
- Draft-model baseline is slower than autoregressive in 53 of 60 configurations: draft latency, not draft quality, decides.
- Motivating: a zero-parameter draft (prompt/grammar lookup) beats a learned draft on small models.

## 2609.17008 FlexEE - self-speculative + early exit
- Early exit reduces executed layers and avoids weight movement; self-speculation verifies the exit.
- 1.27x/3.16x (0% offload) and 1.25x/2.83x (50% offload) on Llama2-7B/Llama3-8B.
- Motivating: a layer-subset draft is nearly free because it reuses the same weights and KV; the verify pass is the cost.

## 2612.29390 Prefix-Cache Thrashing - admission control
- Above the cache-disabled throughput, steady-state service needs high KV hit rates; a load-aware escape route cascaded a 400-session surge to 4/4 replicas, while per-replica caps kept hits cluster-wide.
- Motivating: prefix-cache capacity is a throughput guarantee, not a nicety; admission must be per-replica.

## 2612.28038 Mark Now, Sweep Later - context-edit scheduling
- LazySweep within 6.8% of the offline optimum across 7,215 sessions and 7 price ratios; fixed schedules up to 13.5% off; CADOC up to 19.4% worse when results die out of order.
- Masking cuts cost 0.50x but drops hit rate 98.2%->53.7% (Gemini) and 97.8%->48.0% (Qwen3-Coder); first call after compaction loses 66% of hits.
- Motivating: edits invalidate prefixes; the scheduling rule should price retained context, not sweep eagerly.

## 2612.17776 Premix - hybrid serving cache
- 2.8-7.1x throughput, 1.9-2.0x lower mean TTFT, 2.2-3.5x lower P99 TTFT vs SOTA; closes 59-99% of the gap to an offline optimal cache.
- Agent traces: median call 59K context but only 1K new tokens; 96.4% of prompt tokens reusable.
- Motivating: with tiny new-token counts, prefill is mostly a cache lookup; the cache policy is the serving policy.

## 2612.14893 Two Birds, One Pass - PD routing
- Prefix reuse concentrates traffic; top 20% of prefixes are 61% of requests. Prism unifies prefill routing (semantic + load) and decode routing (predicted output length, A-SRLF).
- Up to 73.5%/94.7%/95.7% lower E2E P99 vs SGLang/vLLM/Preble-PD.
- Motivating: routing and batching are one problem when prefixes are shared; length prediction helps intra-decoder scheduling.

## 2612.26085 EvoDP - decode rank scheduling
- Capacity- and prefix-aware decode placement: -45.6% logical KV traffic, +3.9% 4s-TTFT goodput, -44.6% TTFT p99 vs cache-aware routing; under memory pressure 92.0% attainment vs 84.3%/61.5%.
- Spilling a busy preferred rank too early wastes cached prefixes; waiting too long inflates tail.
- Motivating: prefix affinity and decode capacity must be co-scheduled; eviction timing is the lever.

## 2611.37708 ServeCast - serving performance prediction
- Microbenchmark-calibrated analytical model: MAPE 6.4% throughput, 11.9% TTFT, 7.5% TPOT vs Vidur 8.9/25.0/8.6.
- Motivating: a calibrated cost model is accurate enough to drive admission/batching decisions online; Rebar's step cost model can be fitted from 2-3 points.

## 2511.14510 LiteCache - GPU KV subsystem
- Cache-related CPU time reaches 68% of GPU compute time; kernel launch overhead up to 60% of E2E latency. Query-similarity KV selection + CPU-overhead reduction: decode throughput +10.7-224.2%, >1M context.
- Motivating: when the cache manager's CPU work rivals compute, metadata and launch cost are the real target.

## 2609.01338 mzCache - on-device multitasking
- Restoration-oriented KV management under memory pressure: 2.1-5.5x lower TTFT than storage-backed partial offload on phones (llama.cpp/Android).
- Motivating: keep evicted state cheap to restore; eviction policy should protect restorability, not just capacity.

## 2611.23035 Gemma 4 K=V once - exact KV savings
- Global-KV 37.5% fewer values; eager decode +1.30x/+1.11x in the prototype path, but the runtime prototype is 4-9% slower at equal batch and does not stack with 8-bit KV at default scale.
- Weights are ~85% of the bytes a decode step reads at these batch sizes, so a smaller KV gives little speed per step.
- Motivating for Rebar: at 3M params, decode bytes are weights-dominated; KV compression is a capacity lever, not a decode-speed lever.

## 2609.26828 CXL-SSD chunk-aware KV
- Block I/O threads share LLC with inference threads; isolating their cache lowers P99 TTFT up to 44%; NAND latency is over half the SSD slowdown; prefetch 2.6x/4.03x TTFT.
- Motivating: cache-management and I/O threads must not share L3 with decode; thread placement is part of the cache policy.

## 2612.02487 Write, Return, Reserve - KV memory for multi-user CPU servers
- Returning unused KV to the OS raises concurrency, but throughput only improves while CPU has spare capacity: 1.17-1.26x below saturation, no detectable difference once saturated.
- At 16k context, 99.4% of the KV cache is never written during a ~100-token generation; stock's cap-sized unified cache reaches 0.60-0.65 of their throughput.
- Motivating for Rebar: on CPU, KV capacity is an admission lever, and the CPU (not KV memory) is the saturated resource; over-provisioning KV pages costs throughput.

## 2511.13676 T-SAR - ternary CPU ISA co-design
- Ternary LUT accesses are >75% of system memory requests, so SIMD sits underutilized. In-place SIMD ALU reorganization: 5.6-24.5x GEMM, 1.1-86.2x GEMV, at 3.2% power/1.4% area (simulated ISA, not commodity x86).
- Motivating: low-bit CPU inference is LUT/random-access bound, not multiply bound.

## 2512.06443 Vec-LUT - vector table lookup
- LUT lookups are random over hundreds of MiB, so memory bandwidth is only 40% utilized; the kernel avoids scalar LUT instructions and non-contiguous access.
- Motivating: data layout of the lookup table is the lever, not the table size.

## 2604.20913 FairyFuse - fused ternary kernels
- Roofline asymmetry: ternary compression moves memory-bound GEMV toward the compute ridge on bandwidth-limited CPUs (kernel speedup), with negligible benefit on bandwidth-rich GPUs.
- End-to-end 32.4 tok/s on one Xeon socket, near-lossless (PPL 5.52 vs 5.47 FP16). Fused 8-GEMV widely-linear kernel.
- Motivating: on CPU the win comes from fusing several GEMVs so each weight load feeds 8 rows; that is the same weight-reuse argument as register blocking.

## 2605.06485 Litespark - ternary SIMD framework
- BitNet b1.58: 18.15-97.46x throughput and ~6x memory reduction across x86/ARM vs dense baselines; multiplication-free conditional add/sub.
- Motivating: at 1.58 bits the arithmetic disappears and the kernel becomes a load/permute problem.

## 2612.21485 AVXMIKE - AVX-512 crypto (scanned, off-topic)
- Isogeny-based MIKE keygen/exchange with AVX-512; no LLM inference content. Kept for the AVX-512 availability contrast: Rebar's Zen3 host has no AVX-512.

## 2611.37426 GPUFreeLinScaleLLM - SIMD multicore memory hierarchy
- SIMD MVM exposes L2 prefetch timeliness as the multicore bottleneck; private L2 + 12-line-ahead/degree-1 prefetch reaches 3.2-3.4% demand misses to 16 cores, then bandwidth dominates.
- Up to 127.55x on 64 cores; AVX-512 within 1.2% of AVX2; memory-controller provisioning restores scaling.
- Motivating: prefetch distance/degree tuning is a cheap, measurable win for a matvec-dominated decoder; L2 miss rate is the metric.

## 2611.27997 MemVanta - memory-efficient GGUF CPU inference
- Peak RSS 3.98 GiB vs 7.59 GiB (-47.5%), but generation 1.52 vs 7.76 tok/s and prompt 3.15 vs 45.82 tok/s.
- Motivating: memory savings are not speed; a 5x throughput loss is the typical price when the working set is re-read or paged.

## 2601.14277 Which Quantization Should I Use?
- Unified llama.cpp quantization study on Llama-3.1-8B-Instruct: quality (reasoning/knowledge/IF/truthfulness), perplexity, model size, and CPU prefill/decode throughput for every scheme.
- Block-wise quantization turns global ranges into local block ranges; finer grouping improves quality at fixed nominal bit-width.
- Motivating: choose precision by measured CPU throughput *and* the quality battery, not by bit-width alone.

## 2612.26065 Bit-exact INT8 requantization
- Exact affine requantization with sparse corrections: 0.99% top-1 changes on a digit classifier, 80.2% of images affected by some code substitution; certified arithmetic cuts constraints ~19-20% without observed proving-time gain.
- Motivating: a precision change can be audited bit-exactly; use an exact checker before claiming parity.

## 2612.24159 The Compression Tax
- PTQ redistributes safety/fairness failures unevenly across groups and refusal behaviors; aggregate scores hide it. Llama/Qwen/Mistral BF16 vs 8/4-bit with bootstrap CIs.
- Motivating: the quality gate must be per-behavior and per-group, not a single average.

## 2611.36480 Ternix - ternary training + CPU deployment
- Shared scaling + joint distillation; CPU deployment uses compact weights, table lookup, dependency-aware parallel scheduling.
- Ternix-9B: 50.16% mean score (76.9% of BF16 teacher), 2.53 GB weights, 32.19 tok/s on Core Ultra 5, 51.85 tok/s on M6.
- Motivating: dependency-aware scheduling of table-lookup work is the CPU analogue of Rebar's band/dispatch schedule.
