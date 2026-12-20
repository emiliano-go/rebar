# Papers read - novel storage systems

Scan date: 2026-12-20. Window: arXiv submissions 2025-12-20 to 2026-12-20
(last 12 months), 30 query formulations over storage, indexing, memory organs,
caching, compression, scheduling, concurrency, temporal/provenance stores and
byte-level models. Full metadata for every hit is in `papers-scan.tsv`
(1187 unique papers). The table below records the 288 papers
that were triaged into this note, 32 of them read deeply.

Depth: **full** = full HTML fetched and method/results read as a bounded digest;
**abs** = title/abstract/metadata only. Three deep selections (2612.20492,
2610.33770, 2612.25731) had no HTML available and stayed at abstract level, so
the honest count is 29 full-text + 3 abstract = 32 deep selections.

## Deep notes

| arXiv | Name | Mechanism | Key number | Relevance |
|---|---|---|---|---|
| 2611.41404 | Timevault | RCU-based B+ tree that exposes RCU's internal versions as MVCC; Multi-Version RCU + speculative traversal locking. | 2-4x and up to 160x throughput, up to 3 orders lower tail latency (96-core EPYC). | Temporal version index exists, but it indexes MVCC snapshots, not authority/derivation. |
| 2612.07772 | Plasmod | Agent-native DB: events materialized into typed canonical objects with relations and versions; indexes are derived projections. | Recall@10 0.954 at 23.4k batch QPS vs 4.36k for System-A (5.36x); p95 write 64-149 ms vs 819-923 ms. | Confirms derived-index architecture; no temporal authority frontier. |
| 2611.41382 | CRT | Deterministic zero-LLM conflict middleware: provenance validation, oscillation detection, per-path locking, evidence arbitration, abstain when indistinguishable. | Incorrect overwrites -67.8% (QACC) and -45.3% (MSM) vs LWW; 1.8-1.9x latency vs serial store. | Policy layer; my AFI supplies the time-indexed data structure under such a policy. |
| 2612.04831 | LongMemOS | Deterministic Rust memory OS: zero-LLM write path, 32 KiB chunks, monotonic seq, SHA-256, supersedes chains, async consolidation. | LME-S 95.40%, LoCoMo 86.61%; CR-SH 91.00% but CR-MH 10.00%. | Authority chains without an interval index; CR-MH failure is exactly where authority must travel. |
| 2611.41223 | Olympia KG statement | Agent memory as a decision problem over information; provenance, consistency, least privilege; memory maintenance mirrors cache admission/eviction. | 11 shared principles, no benchmark. | Frames validity/authority as first-class; motivates AFI and RBPC. |
| 2612.20492 | Policy-Gated GraphRAG | (Abstract only; no HTML.) Policy-gated verifiable inference over graph retrieval. | - | Governance angle; not used quantitatively. |
| 2610.33770 | Synchronized Rebuilds | (Abstract only; no HTML.) Concurrent inserts in learned indexes trigger synchronized rebuilds. | - | Motivates amortized/rebuild-aware update bounds. |
| 2605.03640 | skd-tree | Sliced kd-tree: many splitters per node, SIMD-friendly, B+ tree-like nodes, heavy/outlier leaves; dynamic update algorithm. | 1.5-2x range and kNN over runner-up; several times faster updates; +17-30% memory vs kd-tree. | Shows multi-dimensional stabbing can be cache-friendly; AFI stays 1-D time plus key chains. |
| 2611.28502 | Shoonya | In-process SLM for graph DBs: schema-epoch prefix cache over copy-on-write PagedKvArena, catalog logit masking, MVCC gate. | Warm TTFT improved 1.x-x with zero DDL invalidation; INT8 RSS. | Prefix cache must be epoch-invalidated by schema changes: a validity dimension RBPC needs. |
| 2611.34762 | TASK Memory | Memory object = text + activation steering + knowledge edit; address gates prompt, weights, activations. | Version confusion: 53% assert the superseded value when both versions remain stored; Type I falls to <=1.5% with steering. | Strong evidence that keeping both versions without an authority decision is harmful; AFI's frontier is the fix. |
| 2511.15557 | B+ANN | Disk ANN: cluster vectors into blocks, B+ tree variant over blocks, hybrid edge/block traversal. | Recall-10 99.8% in <9 ms; 19.23% fewer cache misses; 24x less memory/build than DiskANN. | Vector index as a page-oriented tree; CPQI shares the page-local candidate idea. |
| 2505.17152 | LSM-Vec | Decoupled HNSW-in-LSM graph layer + paged vector store; tree sketches route queries; HNSW-based reordering. | Up to 6.2x less memory, 7.6x less disk, 15x fewer bytes/insert than FreshDiskANN/SPFresh; p99 2.3-3.8x lower. | LSM of immutable runs for vector search; CPQI's occupied-code trie is the analogous compact projection. |
| 2612.07423 | EdgeVDB | 324 KB embedded vector DB: HNSW + BM25 + entity graph + object store; documents a neighbour-trimming pitfall. | 0.994 recall@10 at 0.48-0.72 ms over 57,638 vectors, 1.7-2.3x faster than hnswlib/zvec. | Shows the budget for an on-device index; CPQI targets the same footprint with a certificate. |
| 2612.20425 | Clearline | Dynamic ANNS on non-coherent CXL: separate exact single-owner metadata from mutable neighbour hints; validate only final k results; on-access refresh. | 88% update / 91% search throughput of local DRAM; P99 within 1.14x; <60 ms remote visibility; 0 invalid results in 63.56M. | Temporary inconsistency is tolerable if returned results are validated: same principle as CPQI's certificate. |
| 2611.22159 | Pelorus | Hyperbolic ANN: warped-product graph, exact radial/conformal scalars in a 32-byte header, polar quantization, tangent-cone residual codes. | At 1T: 1.4k-1.9k QPS at ~99.7% recall on Cohere-1M; 24T higher. | Quantization with a geometric error decomposition; CPQI's per-subspace residual bound is the Euclidean analogue. |
| 2611.35522 | RedMem-Store | Virtual collection per user over shared storage; access-aware layout, user-batched updates, in-collection hybrid retrieval. | P99 ~1 ms at 400M users; 5-25x lower latency than Qdrant; >90% hardware cost reduction. | Memory stores are dominated by layout and I/O, not index theory: supports byte-budget thinking. |
| 2612.24477 | CXL-PCM | Characterizes CXL-PCM vs DDR-DRAM/DDR-PCM/CXL-DRAM; persist-barrier semantics change on CXL. | CXL-PCM alone keeps 18.6% of DDR-DRAM; TPP tiering recovers up to 82.2%. | Tiering: the memory hierarchy is a scheduling problem; RBPC's rent-or-buy applies. |
| 2602.23571 | OceanBase Bacchus | LSM over object storage with shared append-only PALF log service; stateless compute; shared block cache; compaction offload. | 59% OLTP / 89% OLAP storage cost reduction; TPC-H 100G 48.5% faster than StarRocks. | Append-only log as the durability substrate; COAL builds adjudication on top of it. |
| 2612.11419 | Residency Is Not Enough | Measures prefix-cache losses from rewrites vs eviction on production agent traces; history stabilizer + residency scheduler. | Prefill per call -40% (stabilizer), combined -52% vs elision; hit rate 34%->86% under pressure with residency. | Rewrites break reuse even with unlimited cache: RBPC must price rewrite-aware keys. |
| 2612.29390 | Prefix-Cache Thrashing | Proves the stability threshold equals all-miss capacity regardless of hit cost; FCFS+LRU collapses above it; capping restores hits. | Median latency 20.8-35.4x worse, uncached prefill 9.5-25.9x in collapse (30/30 runs); recovery boundary 1.0055x all-miss rate. | Gives RBPC its hard capacity constraint and a provable admission cap. |
| 2612.14019 | KVBytePack | Diagnoses byte-level prompt-cache breaks (7 codes) and models byte-exact KV compression with byte-plane transforms. | Hit rate 0%->75.8-86.9% after deterministic fixes; bytesplit+zstd lifts BF16 KV compression to ~2.5x median. | Byte-level addressing survives serialization churn: direct support for BAM. |
| 2612.27765 | AOD | Continuation-aware KV compression: append-observational distortion, compositional fidelity for quantized attention states. | ~1.x-2x lower held-out KL than current-output-error allocation at matched bytes; 4x pre-decode KV reduction. | Compression objective should be future-observable, not current error: CPQI's per-code residual is the same shift. |
| 2612.13771 | Async Attention | Delays attention output by one token/step so attention overlaps with later layers; CPU sparse attention over offloaded KV. | 0.3pp average accuracy drop; 1.9-4.9x dense GPU, 3.3-7.5x sparse GPU, 52-124x sparse CPU. | Scheduling: latency can be hidden by reordering work, a theme RBPC/COAL share. |
| 2612.09588 | MFlashKV | Model-storage co-design: trained 2-layer lookahead, learned index compression, shared page-aligned KV, exact-LRU pool, GPU-driven transport. | 1.x-2x higher throughput than Janus at 48-52% lower TPOT; batch 50.7 requests/rank. | Index compression + shared pages + cache planner = the storage stack CPQI targets. |
| 2612.26528 | SinkLoop | Recurrent-depth LMs: pin sink positions at full depth, map background KV to deeper loops via pre-RoPE scale/shift, lazily deepen 10% of tokens. | 63-68% of prefix KV and prefill FLOPs removed; matches full-depth LongBench multi-hop F1 within CI. | Attention-sink structure constrains what can be evicted; RBPC needs sink-aware retention. |
| 2611.05255 | DeepMem | Byte-level multiscale causal architecture: invertible subband transform, lossless carrier + detail sidebands, fast-weight memory at the bottleneck. | Beats matched byte-level Transformer BPB on FineWeb-Edu/PG19; ~x fewer counted FLOPs for bottleneck refinement. | Byte-level memory organs can be hierarchical; BAM's byte spans fit this view. |
| 2611.26427 | MemFolder | Structure-guided folding: RecordFolder consolidates compatible records via entity/semantic affinity + temporal chaining; ContextFolder compresses encodings with verification feedback. | 50% fewer records retains 99.0% of Mem0 performance; 30% retention gives 1.88-5.34x speedups. | Consolidation must preserve evidence; AFI keeps versions instead of folding them away. |
| 2612.08451 | EffiMem | Multimodal memory controller jointly choosing representation fidelity and rewrite boundaries from predicted decision loss and serving cost; shared suffix reconstruction. | 61-87% execution-time reduction at matched or better quality. | Fidelity is a per-item budget decision, the same control RBPC makes for cache residency. |
| 2612.01725 | EMMA | Emotion-disentangled memory: affective vs contextual routes, hot pool + long-term vector DB, homeostatic capacity bound. | >10% gains in emotional recall/alignment/consistency; removing homeostatic control drops anti-hallucination rate to 41.20%. | Capacity control reduces hallucination: bounded stores are a correctness property, not just cost. |
| 2612.25731 | O-MoE | (Abstract only; no HTML.) Oblivious MoE in confidential inference. | - | Scheduling/obliviousness angle; not used quantitatively. |
| 2611.14459 | Text encoding | Compares 16 encodings for byte-level LMs; proposes Aether script-specific encoding with UTF-8 fallback. | Chinese/Korean benefit significantly from compressive encodings; Georgian/Tamil insensitive. | Byte-level address space choice matters, and it is language-dependent: BAM keeps raw bytes. |
| 2611.39489 | Byte-clock distillation | Offline cross-tokenizer hidden-state distillation on a shared UTF-8 byte clock at zero teacher VRAM. | PCA-truncated INT4 logits lower GPT-2 PPL vs CE-only; byte260 student studied. | A tokenizer-independent byte clock is a viable common address space: supports BAM. |

## Triage table

| # | arXiv | Title | Date | Theme | Depth | Use |
|---|---|---|---|---|---|---|
| 1 | 2612.26609 | PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Ser... | 2026-12-16 | T8 | abs |  |
| 2 | 2608.07520 | KumbhDoot: A Scale-Ready, LLM-Bounded Architecture for Mass-Gathering Public-Serv... | 2026-07-06 | T8 | abs |  |
| 3 | 2611.25078 | Twindex: Index Cache Offloading with Coarse-to-Fine Selection for Long-Context Sp... | 2026-11-18 | T8 | abs |  |
| 4 | 2601.04757 | Structural Indexing of Relational Databases for the Evaluation of Free-Connex Acy... | 2026-01-08 | T8 | abs |  |
| 5 | 2610.22985 | Prism Attention: Proposal-Refined Index Sharing Mechanism for Efficient LLMs Infe... | 2026-10-16 | T8 | abs |  |
| 6 | 2612.02762 | SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention | 2026-12-01 | T8 | abs |  |
| 7 | 2610.05303 | ASCENT: Online Test-Time Training of Long-Horizon Agents via Self-Distillation of... | 2026-10-04 | T8 | abs |  |
| 8 | 2611.32256 | RoboDemo: Reconciling Demonstration Intent and Execution Progress for Long-Horizo... | 2026-11-24 | T8 | abs |  |
| 9 | 2612.24193 | UniVIA: A Unified Video Intelligence Architecture for Offline Understanding and D... | 2026-12-15 | T8 | abs |  |
| 10 | 2512.22280 | Valori: A Deterministic Memory Substrate for AI Systems | 2025-12-25 | T8 | abs |  |
| 11 | 2608.26292 | On Scope Classification and Current Knowledge-Editing Benchmarks: A Negative Resu... | 2026-08-26 | T8 | abs |  |
| 12 | 2610.05659 | Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory | 2026-10-05 | T8 | abs |  |
| 13 | 2610.15185 | DeltaNet-PC: Test-Time Memory Without Backpropagation Through Time | 2026-10-10 | T8 | abs |  |
| 14 | 2610.40454 | Glance: The Generator Is Its Own Reranker | 2026-10-29 | T8 | abs |  |
| 15 | 2611.02508 | AttentionIndex: Accelerating Learned Sparse Attention with a Causal Inverted-File... | 2026-11-02 | T8 | abs |  |
| 16 | 2611.04313 | Coarse Semantic Blocks for Efficient Training-Free Sparse Attention | 2026-11-03 | T8 | abs |  |
| 17 | 2611.12374 | TANSAR: Editable and Attributable Correlation Matrix Memories under Correlated Ke... | 2026-11-09 | T8 | abs |  |
| 18 | 2611.21608 | Latent Lattice Language Models | 2026-11-16 | T8 | abs |  |
| 19 | 2611.33977 | Cache Replacement in Direct-Access Cloud OLAP-An Experimental Comparison and Prac... | 2026-11-25 | T8 | abs |  |
| 20 | 2612.23341 | How Far Must Gradients Travel in Fast-Weight Language Models? | 2026-12-14 | T8 | abs |  |
| 21 | 2612.25051 | External-Memory BFS, Shortest Paths, and DFS in Near-Optimal I/Os | 2026-12-15 | T8 | abs |  |
| 22 | 2612.26137 | TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion L... | 2026-12-16 | T8 | abs |  |
| 23 | 2612.27785 | Your Cache Leaves a Trail: Prompt Leakage through CPU-GPU KV-Cache Management | 2026-12-17 | T8 | abs |  |
| 24 | 2612.28909 | EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing | 2026-12-17 | T8 | abs |  |
| 25 | 2511.16691 | Reproducibility Report: Test-Time Training on Nearest Neighbors for Large Languag... | 2025-11-16 | T8 | abs |  |
| 26 | 2601.19165 | Educational Database Prototype: the Simplest of All | 2026-01-27 | T8 | abs |  |
| 27 | 2606.14668 | When to Write and When to Suppress: Route-Specialized Dual Adapters for Memory-As... | 2026-06-12 | T8 | abs |  |
| 28 | 2607.26455 | ForgetBench: Benchmarking Forgetting Dynamics of Long-Term Parametric Memory in L... | 2026-07-29 | T8 | abs |  |
| 29 | 2610.05484 | Universal Test-Time Training | 2026-10-04 | T8 | abs |  |
| 30 | 2610.42147 | Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention | 2026-10-30 | T8 | abs |  |
| 31 | 2610.41688 | When the Past Shapes Action: Understanding Embodied Memory | 2026-10-30 | T8 | abs |  |
| 32 | 2611.01077 | Multi-Turn Semantic Caching for Low-Cost LLM Serving | 2026-10-31 | T8 | abs |  |

## Cross-paper observations from the deep set

1. **Authority is a time-indexed data structure, not a score.** LongMemOS (91.00% CR-SH vs 10.00% CR-MH),
   TASK Memory (53% stale assertions when both versions remain stored), CRT (deterministic arbitration)
   and Timevault (MVCC B+ tree) all converge: the hard part is resolving *which version is current*
   and propagating that decision, which is exactly AFI's query.
2. **Compression needs a continuation-aware error budget.** AOD shows current-output error misallocates
   bits; CPQI's per-code residual bound is the same insight on the retrieval side: the certificate
   must bound the error of the item, not of the average.
3. **Caches need admission control, not just replacement.** Prefix-Cache Thrashing proves the stability
   threshold is all-miss capacity regardless of hit cost; Residency Is Not Enough shows rewrites break
   reuse even with unlimited cache. Together they define RBPC's two loss terms.
4. **The storage stack, not the index math, dominates at production scale.** RedMem-Store (P99 1 ms at
   400M users), LSM-Vec (6.2x memory), Clearline (CXL) and MFlashKV all win by layout, sharing and
   admission rather than by a better distance function.
5. **The byte is the stable address.** KVBytePack (0%->86.9% hit rate after byte-level fixes), DeepMem
   (lossless byte carrier), the encoding study and byte-clock distillation all point at byte spans as
   the address space that survives tokenizer and serialization churn - the premise of BAM.
