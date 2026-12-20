# Papers read

Discovery: arXiv API, 24 queries, submitted 2025-11-01..2026-12-31 -> **1,352** unique papers. Screening: keyword/date scoring -> **73** high-relevance candidates. Reading: **68** papers at abstract level, of which **14** were read in full text. Web search engines were unresponsive during this scan, so discovery used the arXiv API directly.

Level: **A** = abstract (and metadata) read; **F** = full text read.

## CPU kernels, SIMD and low-bit inference

| ID | Date | Level | Title |
|---|---|---|---|
| 2511.13676 | 2025-11-17 | A | T-SAR: A Full-Stack Co-design for CPU-Only Ternary LLM Inference via In-Place SIMD ALU Reorganization |
| 2512.06443 | 2025-12-06 | A | Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices |
| 2612.08817 | 2026-12-05 | F | RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs |
| 2605.06485 | 2026-05-07 | A | Litespark Inference For CPUs: Ultra-Fast SIMD Framework for Ternary (1.58-bit) Language Models |
| 2604.20913 | 2026-04-22 | F | FairyFuse: Multiplication-Free LLM Inference on CPUs via Fused Ternary Kernels |
| 2607.14618 | 2026-07-16 | A | PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference |
| 2609.16338 | 2026-09-14 | A | Breaking the 1.58-bit Barrier for Ternary LLMs |
| 2611.17526 | 2026-11-12 | A | User-Schedulable Approximations for Quantized Tensor Programs |
| 2609.24274 | 2026-09-21 | A | vla.simd: Efficient CPU Inference for Language-Conditioned Manipulation |
| 2612.21485 | 2026-12-14 | A | AVXMIKE: Accelerating MIKE with AVX-512 on x86 Processors |
| 2612.04381 | 2026-11-29 | A | GFortran and ifx SIMD Performance on Intel Tiger Lake |
| 2612.21880 | 2026-12-14 | A | Improving Global SIMD Packing for Static Kernels with Irregular Memory Accesses |
| 2612.21258 | 2026-12-14 | A | KernelFuser: Automating Kernel Fusion with LLM Agents |

## Memory bandwidth, threading, NUMA and layout

| ID | Date | Level | Title |
|---|---|---|---|
| 2611.07105 | 2026-11-04 | F | NUMA-Torch: Compiler-Driven NUMA-Aware LLM Prefill on Multi-Socket CPUs |
| 2612.28865 | 2026-12-17 | A | autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing |
| 2611.37426 | 2026-11-27 | F | GPUFREELINSCALELLM: Architecting Memory Hierarchy for Scalable LLM Inference on SIMD Multicores |
| 2609.07862 | 2026-09-07 | A | Parallelizing the Factorial Space: Multi-Core OpenMP Scaling and Scalable SIMD Acceleration of the Steinhaus-Johnson-Trotter Algorithm via Dual-Lane AVX2 Execution |
| 2603.09216 | 2026-03-10 | A | PIM-SHERPA: Software Method for On-device LLM Inference by Resolving PIM Memory Attribute and Layout Inconsistencies |
| 2602.05540 | 2026-02-05 | A | Taking the Leap: Efficient and Reliable Fine-Grained NUMA Migration in User-space |
| 2612.17562 | 2026-12-10 | A | Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement |

## Quantization, precision and quality

| ID | Date | Level | Title |
|---|---|---|---|
| 2611.27997 | 2026-08-25 | A | MemVanta: Memory-Efficient CPU Inference for Quantized GGUF Language Models |
| 2611.36480 | 2026-11-26 | A | Ternix: Learning and Deploying Ternary Language Models with Shared Scaling |
| 2601.14277 | 2026-01-11 | F | Which Quantization Should I Use? A Unified Evaluation of llama.cpp Quantization on Llama-3.1-8B-Instruct |
| 2612.26065 | 2026-12-16 | A | Bit-Exact INT8 Requantization with Sparse Corrections |
| 2612.24159 | 2026-12-15 | F | The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models |

## Speculative decoding, batching and scheduling

| ID | Date | Level | Title |
|---|---|---|---|
| 2610.28671 | 2026-10-17 | F | Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation |
| 2607.03876 | 2026-07-04 | A | AdaptiveSD A Stability-Aware, Runtime-Adaptive Speculative Decoding Framework with Multi-Policy Orchestration for CPU-Constrained LLM Inference |
| 2605.26558 | 2026-05-26 | A | Cassandra: Enabling Reasoning LLMs at Edge via Self-Speculative Decoding |
| 2605.16786 | 2026-05-16 | A | Lever: Speculative LLM Inference on Smartphones |
| 2512.22420 | 2025-12-27 | A | Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving |
| 2609.33184 | 2026-09-27 | A | Resource-Efficient Speculative Decoding for Long-Context LLM Serving |
| 2612.01605 | 2026-12-01 | F | Prompt-Based Speculative Decoding for Grammatical Error Correction |
| 2612.13901 | 2026-12-08 | A | ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum |
| 2609.38386 | 2026-09-29 | A | Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits |
| 2610.39216 | 2026-10-29 | A | PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference |
| 2612.14893 | 2026-12-09 | A | Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving |
| 2612.26085 | 2026-12-16 | A | EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving |
| 2612.17776 | 2026-12-10 | A | Premix: Towards Optimal Caching for Hybrid LLM Serving |
| 2612.26609 | 2026-12-16 | A | PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving |
| 2612.22271 | 2026-12-14 | A | Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving |
| 2612.21567 | 2026-12-14 | A | ConServe: Decoupled Prefill-Decode Power Management as Load-Adaptive Orchestrator for High Throughput LLM Serving |
| 2611.37708 | 2026-11-27 | A | ServeCast: Predicting LLM Serving Throughput and Latency Across Models from Microbenchmarks |

## KV cache, prefix caching and memory budgeting

| ID | Date | Level | Title |
|---|---|---|---|
| 2606.04511 | 2026-06-03 | A | SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference |
| 2511.14510 | 2025-11-18 | A | LiteCache: A Query Similarity-Driven, GPU-Centric KVCache Subsystem for Efficient LLM Inference |
| 2611.23035 | 2026-11-17 | A | Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with Unchanged Attention Kernels |
| 2609.26828 | 2026-09-20 | A | Bridging LLM Serving and CXL-SSDs with Chunk-Aware KV Cache Management |
| 2612.29390 | 2026-12-17 | F | Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving |
| 2612.28038 | 2026-12-17 | A | Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents |
| 2612.02487 | 2026-11-27 | F | Write, Return, Reserve: KV Memory for Multi-User CPU LLM Servers under a Memory Budget |
| 2609.01338 | 2026-09-01 | A | mzCache: On-Device LLM Memory Management under Multitasking |

## Sparsity, early exit and pruning

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.10178 | 2026-12-07 | F | Prefill Does Not Need the Full FFN |
| 2610.07606 | 2026-10-06 | A | VALSE: Vertical Adaptive Layer Skipping for Efficient Inference in Large Language Models |
| 2609.37062 | 2026-09-29 | F | vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains |
| 2609.17008 | 2026-09-15 | A | FlexEE: Self-Speculative and KV-Compatible Early Exiting for Offloading-Aware LLM Inference |
| 2612.14972 | 2026-12-09 | A | CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning |

## Architecture: attention variants, SSM and MoE

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.03155 | 2026-12-02 | A | Linear Attention Has Superlinear Capacity |
| 2611.38402 | 2026-11-28 | A | Direct access attention: associative recall at a fraction of the compute of softmax, linear attention and state-space models |
| 2612.09634 | 2026-12-06 | A | Depth Hybrid Attention |
| 2612.12529 | 2026-12-08 | A | Do Mixture-of-Experts Transformers Repair Routing Errors? |

## Edge, mobile and tiny-model inference

| ID | Date | Level | Title |
|---|---|---|---|
| 2603.15954 | 2026-03-16 | F | MobileLLM-Flash: Latency-Guided On-Device LLM Design for Industry Scale Deployment |
| 2605.27435 | 2026-05-22 | A | When NPUs Are Not Always Faster: A Stage-Level Analysis of Mobile LLM Inference |
| 2609.08307 | 2026-09-08 | A | A Measurement Study of LLM Inference Trade-offs Across Edge Continuum Hardware |
| 2604.09083 | 2026-04-10 | A | EdgeFlow: Fast Cold Starts for LLMs on Mobile Devices |
| 2607.05475 | 2026-07-06 | A | Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference |
| 2610.34717 | 2026-10-26 | A | VLA-HWBench: Where the Time Goes When VLA Models Run on Edge Hardware |
| 2612.05714 | 2026-12-03 | A | Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls |

## Other

| 2612.25709 | 2026-12-16 | A | ASA-Prune: Adaptive Frame Sampling and Token Allocation via Query-Frame Affinity for Video LLMs |
| 2612.28002 | 2026-12-17 | F | What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU |
