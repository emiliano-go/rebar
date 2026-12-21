# Papers read

Discovery: arXiv API, 51 queries (export.arxiv.org), no date filter at query time -> **1917 unique papers** (1156 submitted 2025-12..2026-12; the rest foundational). Screening: title/abstract keyword bucket. Reading: **1917 at abstract level** (all metadata harvested), **36 at full text** (arXiv HTML/ar5iv, saved under `data/fulltext/`). Every row below is recorded; full abstracts live in `data/arxiv-scan.jsonl`.

Level: **A** = abstract + metadata read; **F** = full text read.

## Full-text reads (36)

| ID | Date | Title |
|---|---|---|
| 2511.13676 |  | (from prior inference-speed scan; title in sources.md) |
| 2511.14510 |  | (from prior inference-speed scan; title in sources.md) |
| 2512.06443 | 2025-12-06 | Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices |
| 2512.22420 | 2025-12-27 | Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving |
| 2601.14277 |  | (from prior inference-speed scan; title in sources.md) |
| 2604.20913 | 2026-04-22 | FairyFuse: Multiplication-Free LLM Inference on CPUs via Fused Ternary Kernels |
| 2605.06485 |  | (from prior inference-speed scan; title in sources.md) |
| 2605.16786 | 2026-05-16 | Lever: Speculative LLM Inference on Smartphones |
| 2605.26558 | 2026-05-26 | Cassandra: Enabling Reasoning LLMs at Edge via Self-Speculative Decoding |
| 2609.01338 |  | (from prior inference-speed scan; title in sources.md) |
| 2609.17008 | 2026-09-15 | FlexEE: Self-Speculative and KV-Compatible Early Exiting for Offloading-Aware LLM Inference |
| 2609.26828 | 2026-09-20 | Bridging LLM Serving and CXL-SSDs with Chunk-Aware KV Cache Management |
| 2609.33184 | 2026-09-27 | Resource-Efficient Speculative Decoding for Long-Context LLM Serving |
| 2609.37062 | 2026-09-29 | vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains |
| 2609.38386 | 2026-09-29 | Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits |
| 2610.07606 | 2026-10-06 | VALSE: Vertical Adaptive Layer Skipping for Efficient Inference in Large Language Models |
| 2610.28671 |  | (from prior inference-speed scan; title in sources.md) |
| 2610.39216 | 2026-10-29 | PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference |
| 2611.23035 | 2026-11-17 | Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with Unchanged Attention Kernels |
| 2611.27997 |  | (from prior inference-speed scan; title in sources.md) |
| 2611.36480 |  | (from prior inference-speed scan; title in sources.md) |
| 2611.37426 | 2026-11-27 | GPUFREELINSCALELLM: Architecting Memory Hierarchy for Scalable LLM Inference on SIMD Multicores |
| 2611.37708 | 2026-11-27 | ServeCast: Predicting LLM Serving Throughput and Latency Across Models from Microbenchmarks |
| 2612.01605 | 2026-12-01 | Prompt-Based Speculative Decoding for Grammatical Error Correction |
| 2612.02487 | 2026-11-27 | Write, Return, Reserve: KV Memory for Multi-User CPU LLM Servers under a Memory Budget |
| 2612.08817 |  | (from prior inference-speed scan; title in sources.md) |
| 2612.09634 |  | (from prior inference-speed scan; title in sources.md) |
| 2612.10178 | 2026-12-07 | Prefill Does Not Need the Full FFN |
| 2612.14893 | 2026-12-09 | Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving |
| 2612.17776 |  | (from prior inference-speed scan; title in sources.md) |
| 2612.21485 |  | (from prior inference-speed scan; title in sources.md) |
| 2612.24159 |  | (from prior inference-speed scan; title in sources.md) |
| 2612.26065 |  | (from prior inference-speed scan; title in sources.md) |
| 2612.26085 | 2026-12-16 | EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving |
| 2612.28038 | 2026-12-17 | Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents |
| 2612.29390 | 2026-12-17 | Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving |

Full-text digests: `data/digests/<id>.md`; per-paper notes: `data/deep-notes.md`.

## All papers by topic (1917)

### speculative decoding / draft models (574)

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.28261 | 2026-12-17 | A | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding |
| 2612.28142 | 2026-12-17 | A | Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models |
| 2612.26609 | 2026-12-16 | A | PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving |
| 2612.26350 | 2026-12-16 | A | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.25280 | 2026-12-15 | A | Zero Entropy Speculative Decoding |
| 2612.24012 | 2026-12-15 | A | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters |
| 2612.22688 | 2026-12-14 | A | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading |
| 2612.22271 | 2026-12-14 | A | Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving |
| 2612.21200 | 2026-12-13 | A | Medusa: Towards Personalizing Tumor-Treating Field Treatments using Flexible Waveguides |
| 2612.20507 | 2026-12-13 | A | LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity |
| 2612.19754 | 2026-12-12 | A | When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE |
| 2612.16102 | 2026-12-10 | A | Don't Waste Tokens: Relaxed Resampling Speculative Decoding (RRSD) for Autoregressive Image Generation |
| 2612.16914 | 2026-12-10 | A | StackEvolve: How Much Faster Can AI Make State-of-the-Art LLM Systems? |
| 2612.14213 | 2026-12-09 | A | TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference |
| 2612.13901 | 2026-12-08 | A | ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum |
| 2612.12290 | 2026-12-08 | A | textGrain: Entropy-Calibrated Watermarking for Language Model Text |
| 2612.11575 | 2026-12-07 | A | SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors |
| 2612.08874 | 2026-12-05 | A | LoopTransX: Lossless Acceleration of Looped Transformer Decoding on Mobile NPUs |
| 2612.08211 | 2026-12-04 | A | SPIRIT: Speed-Driven Online Adaptation for Self-Speculative Decoding |
| 2612.06192 | 2026-12-03 | A | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2612.04814 | 2026-12-03 | A | DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR |
| 2612.05672 | 2026-12-03 | A | Beyond the Drafting Boundary: Bi-Grained Self-Speculative Decoding via Verifier-Aligned Draft Subnets |
| 2612.05572 | 2026-12-03 | A | LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs |
| 2612.03418 | 2026-12-02 | A | LoopD: Diffusion Drafting for Looped Language Models |
| 2612.01605 | 2026-12-01 | F | Prompt-Based Speculative Decoding for Grammatical Error Correction |
| 2612.00644 | 2026-12-01 | A | SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding |
| 2612.00989 | 2026-12-01 | A | Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers |
| 2612.01990 | 2026-12-01 | A | RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding |
| 2612.00081 | 2026-11-30 | A | When to Speculate, When to Learn: Workload-Aware Control for Online Self-Evolving Speculative Decoding |
| 2611.40037 | 2026-11-29 | A | Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers |
| 2611.38572 | 2026-11-28 | A | AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding |
| 2611.37426 | 2026-11-27 | F | GPUFREELINSCALELLM: Architecting Memory Hierarchy for Scalable LLM Inference on SIMD Multicores |
| 2611.36009 | 2026-11-26 | A | Speculative Action Generation for World Action Models |
| 2611.36028 | 2026-11-26 | A | qSink: Hiding QEC Decoder Latency through Conditional-Correction Sinking |
| 2611.34010 | 2026-11-25 | A | Asymmetric Speculative Decoding: Unlocking In-Context Learning in Draft Models |
| 2611.33896 | 2026-11-25 | A | Looped Models are Fast Multi-Token Predictors |
| 2611.34492 | 2026-11-25 | A | FlyingStart: Learned Cross-Token Warm Starts for Fixed-Point Decoding in Recurrent-Depth Language Models |
| 2611.31966 | 2026-11-24 | A | On the Information Loss of Multi-Token Prediction: Origin and Solution |
| 2611.30704 | 2026-11-23 | A | Speculate in the Right Order: Efficient Self-Speculative Decoding for Autoregressive Image Generation |
| 2611.30205 | 2026-11-23 | A | PackLoop: Row-Packed Self-Speculative Decoding for Looped Language Models under Concurrency |
| 2611.29663 | 2026-11-22 | A | Exact on Paper: Which LLM Serving Shortcuts Flip Graded Answers, Measured Against the Noise of Reordering the Same Requests |
| 2611.28550 | 2026-11-21 | A | CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE |
| 2611.28349 | 2026-11-20 | A | Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs |
| 2611.28227 | 2026-11-20 | A | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25413 | 2026-11-19 | A | WAMotor: Accelerating World Action Models via Speculative Inference under Dual Nonuniform Denoising Dynamics |
| 2611.25813 | 2026-11-19 | A | Efficient and Robust Drafting with Multi-Token Prediction |
| 2611.24301 | 2026-11-18 | A | LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers |
| 2611.19896 | 2026-11-15 | A | LoopSkim: Lossless Multi-Depth Speculative Decoding for Looped Language Models |
| 2611.19649 | 2026-11-14 | A | LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers |
| 2611.18459 | 2026-11-13 | A | Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation |
| 2611.18482 | 2026-11-13 | A | MMFlash: Faster Speculative Decoding for Vision-Language Models |
| 2611.12464 | 2026-11-09 | A | Phrase-Level Speculative Decoding on a Frozen Target |
| 2611.11098 | 2026-11-08 | A | Efficient VLA Inference via Retrieval-Based Speculation and Hardware Acceleration |
| 2611.10162 | 2026-11-06 | A | M5-TTS: A Mini-Scale Multilingual and Multi-Dialect Text-to-Speech Language Model with Multi-Token Prediction |
| 2611.08669 | 2026-11-05 | A | ChainFlow: Few-Step Latent Flow Matching for Speculative Decoding |
| 2611.07542 | 2026-11-05 | A | FlashOffloading: Low-Latency KV Cache Offloading for Long-Context LLM Serving |
| 2611.08092 | 2026-11-05 | A | Gabor Gabor: E-Gaborformer, a Strictly Causal Speech Recognizer with Gabor-Dictionary Convolutions and Delta-Rule Memory |
| 2611.06982 | 2026-11-04 | A | Decode Before You Hear: Speculative Listening for Chunk-Interleaved Full-Duplex Speech Language Models |
| 2611.05611 | 2026-11-03 | A | Hybrid Spark: Adaptive Speculative Decoding That Lets the Content Choose the Drafter |
| 2611.04042 | 2026-11-02 | A | Testing Processor Contracts in Speculative Decoding Engines |
| 2611.00588 | 2026-10-31 | A | TVP: TV is Almost All You Need for Speculative Decoding |
| 2610.38331 | 2026-10-28 | A | Multi-Token Prediction Done Right |
| 2610.34959 | 2026-10-26 | A | GUIFlow: Temporal Redundancy-Aware Incremental Inference for GUI Agents |
| 2610.35957 | 2026-10-25 | A | Distributed LLM Inference via Communication-Efficient Speculative Decoding |
| 2610.34103 | 2026-10-25 | A | T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding |
| 2610.34436 | 2026-10-25 | A | Recency Is the Wrong Axis: A Negative Result on Windowed Deepest-Plane KV Caching in Looped Language Models |
| 2610.33379 | 2026-10-24 | A | One Call Ahead: Packed Self-Speculative Decoding with Diffusion Drafting |
| 2612.27245 | 2026-10-24 | A | In STeP: Speculative Tensor Parallelism for Concurrent Heterogeneous Inference of LLMs |
| 2610.33368 | 2026-10-23 | A | Multiple Importance Sampling for Guided Speculative Inference |
| 2610.31098 | 2026-10-22 | A | RIFT: KV Cache Compression for Draft Models with Complementary Compressibility Training |
| 2610.31439 | 2026-10-22 | A | Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale |
| 2610.29210 | 2026-10-21 | A | Understanding Target Probability Reuse in Speculative Decoding |
| 2610.29527 | 2026-10-21 | A | RCSD: Reinforcement and Continual Learning for Domain-Specific Speculative Decoding |
| 2610.28559 | 2026-10-20 | A | Large Flow Language Models |
| 2610.28619 | 2026-10-20 | A | Adaptive Multi-Token Prediction: How far should we go? |
| 2610.28500 | 2026-10-20 | A | BitMTP: When Multi-Token Prediction Meets Low-Bit Large Language Models |
| 2611.31256 | 2026-10-19 | A | Directly Maximizing On-policy Expected Accepted Length for Speculative Decoding |
| 2610.25004 | 2026-10-18 | A | UpLoop: Upcycling Large Language Models with Gated Loop |
| 2610.24766 | 2026-10-17 | A | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction |
| 2610.23787 | 2026-10-16 | A | DLite: History-free Speculative Decoding for Agentic AI |
| 2610.22877 | 2026-10-16 | A | BS-Spec: BFP-Based Bit-Sharing for Self-Speculative LLM Decoding with LUT-Driven Mixed-Precision Acceleration |
| 2610.21436 | 2026-10-15 | A | HyCo: Hybrid Drafting for Cost-Efficient Mobile-Cloud Speculative Decoding |
| 2610.21594 | 2026-10-15 | A | LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models |
| 2610.20556 | 2026-10-14 | A | Speculative Sampling in Interactive Video Generation |
| 2610.18735 | 2026-10-13 | A | SP$^2$ec: Adaptive Self-Speculative Decoding for Vision-Language Models |
| 2610.15864 | 2026-10-11 | A | Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction |
| 2610.15417 | 2026-10-11 | A | SpecFit: Not All Draft Tokens Cost the Same in Offloaded MoE Inference |
| 2610.13202 | 2026-10-09 | A | S$^3$R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding |
| 2610.13506 | 2026-10-09 | A | Lossless Inference Acceleration for ASR via EAGLE-Style Speculative Decoding |
| 2610.10929 | 2026-10-07 | A | Speedbumps: Rejection Attacks on Speculative Decoding |
| 2610.10411 | 2026-10-07 | A | Training Parallel Speculative Draft Models by Directly Minimizing Expected Decoding Rounds |
| 2610.08678 | 2026-10-06 | A | Secure Speculative Decoding for Large Language Models |
| 2610.07659 | 2026-10-06 | A | DLoop: Looped Speculative Decoding |
| 2610.07780 | 2026-10-06 | A | APEX: Speculate smarter, not deeper |
| 2610.06031 | 2026-10-05 | A | LightMTP: Lightweight Latent Multi-Token Prediction |
| 2610.05106 | 2026-10-04 | A | SharpDraft: Accelerating Long-Context Speculative Decoding with Cardinality-Aware Query Scaling |
| 2610.02800 | 2026-10-02 | A | BitNest: Bit-Nested Speculative Decoding for Memory-Efficient LLM Inference Acceleration |
| 2610.00888 | 2026-10-01 | A | Match the Distribution, Not the Compute: Post-Training Multi-Token Prediction Heads |
| 2610.00894 | 2026-10-01 | A | Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models |
| 2610.01950 | 2026-10-01 | A | MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference |
| 2610.02251 | 2026-09-30 | A | Rank-Aware Speculative Sampling for Diffusion Draft Trees |
| 2609.39600 | 2026-09-30 | A | GroundAnything: Reconciling Parallel Decoding with Precise Visual Grounding at Flash Speed |
| 2609.36860 | 2026-09-29 | A | IronLLM: Forging Compact Edge-Native Language Models for Real-Time Embodied Intelligence |
| 2609.36590 | 2026-09-29 | A | SEED: Self-Speculative Decoding via Implicit Encoder-Decoder |
| 2609.35188 | 2026-09-28 | A | Beneath the Tokens: A Performance Engineering Study of Multi-Token Prediction in GPU-Accelerated LLM Inference |
| 2609.36357 | 2026-09-28 | A | HyperZip: Efficient Data Compression through Personalized Diffusion LLMs with Hypernetworks |
| 2609.34538 | 2026-09-28 | A | Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers |
| 2609.34388 | 2026-09-28 | A | Reciprocal Guidance: Orchestrating Draft and Verify Budgets for Advancing the Diffusion-AR Self-Speculation Frontier |
| 2609.33184 | 2026-09-27 | F | Resource-Efficient Speculative Decoding for Long-Context LLM Serving |
| 2609.29032 | 2026-09-24 | A | Paging the Experts: A Reproducible Characterization of Flash-Backed MoE Inference on iPhone |
| 2609.27396 | 2026-09-23 | A | When Parallel Drafter Meets Parallel Speculative Decoding |
| 2609.28230 | 2026-09-23 | A | A Unified Framework and Dataset for Oriented Object Visual Grounding in Remote Sensing |
| 2609.26638 | 2026-09-22 | A | Diffusion Drafts, AR Verifies: Accelerating Document OCR with Self-Speculative Decoding |
| 2609.24150 | 2026-09-21 | A | Acceptance-Aware Draft Model Training for Speculative Decoding |
| 2609.25379 | 2026-09-21 | A | Narrowband Voice Communication Using Streaming Neural Compression |
| 2609.23033 | 2026-09-19 | A | WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models |
| 2609.21858 | 2026-09-18 | A | Watermarkable Multi-Draft Speculative Sampling via Poisson Processes |
| 2609.21704 | 2026-09-18 | A | SpecQuant: Speculative Decoding with Multi-Parent Quantization for Adaptive LLM Inference |
| 2609.21709 | 2026-09-18 | A | SignGPT: Toward LLM-Mediated Sign Language Interaction through Gloss-Free Translation and Generation |
| 2609.20186 | 2026-09-17 | A | To Copy or Not to Copy: Controlling Speculative Decoding via Intrinsic Model Signals |
| 2609.18005 | 2026-09-16 | A | A Calibrated Instrument for Measuring How Inference Optimizations Affect Output Quality |
| 2609.17943 | 2026-09-16 | A | ASPIRE: Asynchronous Batched Self-Speculative Decoding for Long-Context LLM Inference |
| 2609.17691 | 2026-09-15 | A | Accelerating Diffusion Sampling via Speculative Draft Trees |
| 2609.17008 | 2026-09-15 | F | FlexEE: Self-Speculative and KV-Compatible Early Exiting for Offloading-Aware LLM Inference |
| 2609.16491 | 2026-09-15 | A | PipeSwift: Revisiting Pipeline Parallelism for Large-Scale Completion-Oriented Agentic LLM Serving |
| 2609.17184 | 2026-09-15 | A | LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers |
| 2609.17863 | 2026-09-15 | A | The Inference Engineering Pareto Atlas: Which Optimizations Dominate the Cost, Quality, and Latency Frontier? |
| 2609.11799 | 2026-09-10 | A | SpecGuard: Inference-Time Backdoor Detection For Free |
| 2609.07129 | 2026-09-07 | A | Line-Coupled Language Model |
| 2609.05275 | 2026-09-04 | A | Don't Drop Dropout: Optimizing Layer Sparsity for Efficient LLM Training and Inference |
| 2609.01068 | 2026-09-01 | A | OUTLETS: Output-Length Prediction from Speculative Decoding Backbones |
| 2608.28229 | 2026-08-28 | A | Stay Within Your Bounds: Distance-Guided Decoding for Guaranteed Context-Free Grammar Compliance |
| 2608.28846 | 2026-08-28 | A | A rigor-matched audit of periodic-step layer skipping for efficient llm inference: conflayers versus swift, with a supplemental analysis of trained ro |
| 2609.22156 | 2026-08-26 | A | The Limits of Speculation: Bounding Speculative Decoding in Mixture-of-Experts |
| 2608.24004 | 2026-08-25 | A | AgentSpec: Speculative Decoding for Batch Inference of LLM Agents |
| 2608.24411 | 2026-08-25 | A | ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping |
| 2608.21240 | 2026-08-21 | A | SPICE: Speculative Prefetching with Low-Rank Expert Surrogates and Heterogeneous Orchestration for MoE Inference Acceleration |
| 2608.15454 | 2026-08-16 | A | Dynamic Multi-Byte Prediction With Hierarchical Language Models |
| 2609.26100 | 2026-08-15 | A | TSS: Target-Side Sparsification for Speculative Decoding in Domain-Specific Large Language Models |
| 2608.15018 | 2026-08-15 | A | S2-MoE: Enabling Efficient Self-Speculative Decoding for Mixture-of-Experts on Edge Devices |
| 2608.13076 | 2026-08-13 | A | SPADE: Speculative Decoding for Precise and Low Cost Distributed Edge Cloud Inference |
| 2608.08725 | 2026-08-09 | A | WA-SpecDec: World-Aware Speculative Decoding for Vision-Language-Action Models |
| 2608.08097 | 2026-08-08 | A | OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching |
| 2608.08145 | 2026-08-08 | A | On the (Intuitionistic) Logic of Next-Token Prediction |
| 2608.05806 | 2026-08-06 | A | Hierarchical Latent Prediction for Language Models |
| 2608.05643 | 2026-08-06 | A | Refining Over Resampling: Test-Time Self-Correction for LLM Reasoning |
| 2608.05448 | 2026-08-05 | A | DBLAST: Dependent Block Drafting for Stochastic Speculative Decoding |
| 2608.03447 | 2026-08-04 | A | Approximate Speculative Decoding |
| 2608.03199 | 2026-08-04 | A | SieveIVF: Threshold-Aware IVF Execution for Large-Scale Training Data Deduplication |
| 2608.03624 | 2026-08-04 | A | LoopMTP: A looped transformer guided by latent multi-token prediction |
| 2608.00434 | 2026-08-01 | A | AdaMTP: An Adaptive Training Paradigm for Multi-Token Prediction |
| 2608.00881 | 2026-08-01 | A | AOSpec: Action and Observation Co-Speculation for Low-Latency Agent Serving |
| 2607.29279 | 2026-07-31 | A | ParaASR: Multi-Token Prediction for Fast and Long-Context LLM-Based Speech Recognition |
| 2607.28150 | 2026-07-30 | A | SmartGen: Seamless Disaggregated LLM Inference with Selective KV Cache Transfer |
| 2607.27735 | 2026-07-30 | A | A Sparse Glimpse of the Whole: Train-Free Self-Speculative Decoding |
| 2607.24434 | 2026-07-27 | A | DraftExpert: Expansion-Aware Self-Speculative Decoding for End-Device MoE Inference |
| 2607.20723 | 2026-07-22 | A | Leaky Language Models: Stealing Architecture and Inference Optimizations via Per-Token Timing |
| 2607.18839 | 2026-07-21 | A | HPD-Parsing: Hierarchical Parallel Document Parsing |
| 2607.16673 | 2026-07-18 | A | SpecLA: Efficient Speculative Decoding for Linear-Attention Models |
| 2607.11131 | 2026-07-13 | A | TIGER: Text-Conditioned Visual Gated Routing with Acceptance Alignment for Multimodal Speculative Decoding |
| 2607.08690 | 2026-07-09 | A | A Practical Investigation of Training-free Relaxed Speculative Decoding |
| 2607.05722 | 2026-07-07 | A | Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding |
| 2607.04068 | 2026-07-05 | A | UniSGR: Unified Framework for Semantic ID Generation and Ranking |
| 2607.03876 | 2026-07-04 | A | AdaptiveSD A Stability-Aware, Runtime-Adaptive Speculative Decoding Framework with Multi-Policy Orchestration for CPU-Constrained LLM Inference |
| 2609.02897 | 2026-07-03 | A | Margins, Not Windows: Training-Free Per-Step Lossy Speculative Decoding |
| 2607.03333 | 2026-07-03 | A | SPORK: Self-Speculative Forking to Accelerate Agentic LLM Inference |
| 2607.02119 | 2026-07-02 | A | An Efficient vLLM-Based Inference Pipeline for Unified Audio Understanding and Generation |
| 2606.30944 | 2026-06-29 | A | Preserving Speech-to-Text LLM Capabilities in Speech-to-Speech Generation |
| 2606.29223 | 2026-06-28 | A | Depth Exploration for LLM Decoding |
| 2606.28127 | 2026-06-26 | A | From Tokens to States: LLMs as a Special Case of World Models and the Continuous Path Beyond |
| 2606.27550 | 2026-06-25 | A | EntMTP: Accelerating LLM Inference with Entropy Guided Multi Token Prediction |
| 2606.24447 | 2026-06-23 | A | P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling |
| 2606.25097 | 2026-06-23 | A | Speculative Decoding at Temperature Zero: A Scoped Safety-Invariance Screen with a 48,072-Sample Expansion |
| 2607.22634 | 2026-06-20 | A | PRESTO: Prefix-Aligned Tree Drafting for Diffusion Speculative Decoding |
| 2606.21633 | 2026-06-19 | A | HERALD: High-Throughput Block Diffusion LLM Inference via CPU-GPU Cooperative KV Cache Retrieval |
| 2608.20359 | 2026-06-17 | A | Self-Speculation for Faster Reasoning Models |
| 2606.18967 | 2026-06-17 | A | EfficientRollout: System-Aware Self-Speculative Decoding for RL Rollouts |
| 2606.13426 | 2026-06-11 | A | Accelerating Speculative Diffusions via Block Verification |
| 2606.13862 | 2026-06-11 | A | SuperThoughts: Reasoning Tokens in Superposition |
| 2606.04446 | 2026-06-03 | A | D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models |
| 2606.04511 | 2026-06-03 | A | SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference |
| 2606.03113 | 2026-06-02 | A | Experience-Driven Dynamic Exits for LLMs with Reinforcement Learning |
| 2606.02455 | 2026-06-01 | A | Speculative Sampling For Faster Molecular Dynamics |
| 2605.30852 | 2026-05-29 | A | Speculative Pipeline Decoding: Higher-Accuracy Drafting with Hidden Latency via Pipeline Parallelism |
| 2605.30580 | 2026-05-28 | A | Speculative Decoding and the Curse of Multilinguality |
| 2605.29343 | 2026-05-28 | A | Draft-OPD: On-Policy Distillation for Speculative Draft Models |
| 2605.28184 | 2026-05-27 | A | Joint Training of Multi-Token Prediction in Reinforcement Learning via Optimal Coefficient Calibration |
| 2605.27971 | 2026-05-27 | A | Semantic Flow Regularization: Teaching LLMs to Generate Diverse Yet Coherent Responses |
| 2605.26558 | 2026-05-26 | F | Cassandra: Enabling Reasoning LLMs at Edge via Self-Speculative Decoding |
| 2605.27744 | 2026-05-26 | A | A Policy-Driven Runtime Layer for Agentic LLM Serving |
| 2605.27255 | 2026-05-26 | A | Pair-In, Pair-Out: Latent Multi-Token Prediction for Efficient LLMs |
| 2607.20475 | 2026-05-24 | A | SonicSampler: Unified Tile-Aware Kernels for LLM Sampling and Speculative Verification |
| 2605.23057 | 2026-05-21 | A | RequestRouter: Request-Boundary Routing for Efficient Single-GPU LLM Inference |
| 2605.20022 | 2026-05-19 | A | FlexDraft: Flexible Speculative Decoding via Attention Tuning and Bonus-Guided Calibration |
| 2605.19321 | 2026-05-19 | A | Exploring and Developing a Pre-Model Safeguard with Draft Models |
| 2605.17842 | 2026-05-18 | A | SNLP: Layer-Parallel Inference via Structured Newton Corrections |
| 2606.20591 | 2026-05-17 | A | Delay-Adaptive Speculation Control for Low-Latency Edge-Cloud LLM Inference |
| 2605.17613 | 2026-05-17 | A | VeriCache: Turning Lossy KV Cache into Lossless LLM Inference |
| 2605.16786 | 2026-05-16 | F | Lever: Speculative LLM Inference on Smartphones |
| 2605.15051 | 2026-05-14 | A | An Interpretable Latency Model for Speculative Decoding in LLM Serving |
| 2605.14005 | 2026-05-13 | A | Mistletoe: Stealthy Acceleration-Collapse Attacks on Speculative Decoding |
| 2605.13778 | 2026-05-13 | A | Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs |
| 2605.12456 | 2026-05-12 | A | TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection |
| 2605.11567 | 2026-05-12 | A | Dynamic Execution Commitment of Vision-Language-Action Models |
| 2605.10124 | 2026-05-11 | A | GELATO: Generative Entropy- and Lyapunov-based Adaptive Token Offloading for Device-Edge Speculative LLM Inference |
| 2605.11186 | 2026-05-11 | A | CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration |
| 2605.10380 | 2026-05-11 | A | Agent-X: Full Pipeline Acceleration of On-device AI Agents |
| 2605.09329 | 2026-05-10 | A | Test-Time Speculation |
| 2605.08632 | 2026-05-09 | A | PARD-2: Target-Aligned Parallel Draft Model for Dual-Mode Speculative Decoding |
| 2605.07698 | 2026-05-08 | A | Future Validity is the Missing Statistic: From Impossibility to $Φ$-Estimation for Grammar-Faithful Speculative Decoding |
| 2605.04263 | 2026-05-05 | A | Parallel Prefix Verification for Speculative Generation |
| 2605.01106 | 2026-05-01 | A | Component-Aware Self-Speculative Decoding in Hybrid Language Models |
| 2605.00342 | 2026-05-01 | A | Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding |
| 2604.27747 | 2026-04-30 | A | Position-Aware Drafting for Inference Acceleration in LLM-Based Generative List-Wise Recommendation |
| 2604.26779 | 2026-04-29 | A | Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding |
| 2604.22312 | 2026-04-24 | A | Guess-Verify-Refine: Data-Aware Top-K for Sparse-Attention Decoding on Blackwell via Temporal Correlation |
| 2604.20503 | 2026-04-22 | A | FASER: Fine-Grained Phase Management for Speculative Decoding in Dynamic LLM Serving |
| 2604.18170 | 2026-04-20 | A | Copy-as-Decode: Grammar-Constrained Parallel Prefill for LLM Editing |
| 2604.18655 | 2026-04-20 | A | Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM |
| 2604.15672 | 2026-04-17 | A | Faster LLM Inference via Sequential Monte Carlo |
| 2604.14682 | 2026-04-16 | A | Acceptance Dynamics Across Cognitive Domains in Speculative Decoding |
| 2604.14612 | 2026-04-16 | A | ConfLayers: Adaptive Confidence-based Layer Skipping for Self-Speculative Decoding |
| 2604.14889 | 2026-04-16 | A | MemoSight: Unifying Context Compression and Multi Token Prediction for Reasoning Acceleration |
| 2604.14626 | 2026-04-16 | A | ELMoE-3D: Leveraging Intrinsic Elasticity of MoE for Hybrid-Bonding-Enabled Self-Speculative Decoding in On-Premises Serving |
| 2604.12989 | 2026-04-14 | A | Accelerating Speculative Decoding with Block Diffusion Draft Trees |
| 2604.12247 | 2026-04-14 | A | SpecBound: Adaptive Bounded Self-Speculation with Layer-wise Confidence Calibration |
| 2604.11912 | 2026-04-13 | A | How Transformers Learn to Plan via Multi-Token Prediction |
| 2604.10152 | 2026-04-11 | A | SpecMoE: A Fast and Efficient Mixture-of-Experts Inference via Self-Assisted Speculative Decoding |
| 2604.08964 | 2026-04-10 | A | Breaking Block Boundaries: Anchor-based History-stable Decoding for Diffusion Large Language Models |
| 2604.09731 | 2026-04-09 | A | SMART: When is it Actually Worth Expanding a Speculative Tree? |
| 2604.07622 | 2026-04-08 | A | DIVERSED: Relaxed Speculative Decoding via Dynamic Ensemble Verification |
| 2605.26444 | 2026-04-08 | A | NanoSpec: Accelerating Speculative Decoding using Minimalist In-Context Vocabularies |
| 2604.06155 | 2026-04-07 | A | Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement |
| 2604.04987 | 2026-04-05 | A | Cactus: Accelerating Auto-Regressive Decoding with Constrained Acceptance Speculative Sampling |
| 2603.27027 | 2026-03-27 | A | TAPS: Task Aware Proposal Distributions for Speculative Sampling |
| 2603.25702 | 2026-03-26 | A | S2D2: Fast Decoding for Diffusion LLMs via Training-Free Self-Speculation |
| 2603.23911 | 2026-03-25 | A | Self-Distillation for Multi-Token Prediction |
| 2604.16368 | 2026-03-22 | A | Cross-Family Speculative Decoding for Polish Language Models on Apple~Silicon: An Empirical Evaluation of Bielik~11B with UAG-Extended MLX-LM |
| 2603.18567 | 2026-03-19 | A | SpecForge: A Flexible and Efficient Open-Source Training Framework for Speculative Decoding |
| 2603.17942 | 2026-03-18 | A | Efficient Training-Free Multi-Token Prediction via Embedding-Space Probing |
| 2603.16104 | 2026-03-17 | A | Efficient LLM Serving for Agentic Workflows: A Data Systems Perspective |
| 2603.14989 | 2026-03-16 | A | MMSpec: Benchmarking Speculative Decoding for Vision-Language Models |
| 2603.10910 | 2026-03-11 | A | GLM-OCR Technical Report |
| 2603.11243 | 2026-03-11 | A | Self-Speculative Decoding for LLM-based ASR with CTC Encoder Drafts |
| 2603.09527 | 2026-03-10 | A | Efficiently Aligning Draft Models via Parameter- and Data-Efficient Adaptation |
| 2603.08899 | 2026-03-09 | A | ConFu: Contemplate the Future for Better Speculative Sampling |
| 2603.08088 | 2026-03-09 | A | EAGLE-Pangu: Accelerator-Safe Tree Speculative Decoding on Ascend NPUs |
| 2603.19289 | 2026-03-09 | A | Speculating Experts Accelerates Inference for Mixture-of-Experts |
| 2603.05210 | 2026-03-05 | A | Balancing Coverage and Draft Latency in Vocabulary Trimming for Faster Speculative Decoding |
| 2603.03251 | 2026-03-03 | A | Speculative Speculative Decoding |
| 2603.02631 | 2026-03-03 | A | Cross-Family Speculative Prefill: Training-Free Long-Context Compression with Small Draft Models |
| 2603.01399 | 2026-03-02 | A | Quasar: Quantized Self-Speculative Acceleration for Rapid Inference via Memory-Efficient Verification |
| 2603.00364 | 2026-02-27 | A | Distribution-Aware Companding Quantization of Large Language Models |
| 2603.18016 | 2026-02-24 | A | MineDraft: A Framework for Batch Parallel Speculative Decoding |
| 2602.19638 | 2026-02-23 | A | MEDUSA I. Tracing magnetic field structures in tidal arms of the dwarf-dwarf merger NGC 1487 |
| 2602.20217 | 2026-02-23 | A | KnapSpec: Self-Speculative Decoding via Adaptive Layer Selection as a Knapsack Problem |
| 2602.18931 | 2026-02-21 | A | WANSpec: Leveraging Global Compute Capacity for LLM Inference |
| 2602.16961 | 2026-02-18 | A | Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling |
| 2602.16760 | 2026-02-18 | A | Privacy-Aware Split Inference with Speculative Decoding for Large Language Models over Wide-Area Networks |
| 2602.16052 | 2026-02-17 | A | MoE-Spec: Expert Budgeting for Efficient Speculative Decoding |
| 2602.15318 | 2026-02-17 | A | Sparrow: Text-Anchored Window Attention with Visual-Semantic Glimpsing for Speculative Decoding in Video LLMs |
| 2602.13836 | 2026-02-14 | A | Speculative Decoding with a Speculative Vocabulary |
| 2603.09983 | 2026-02-12 | A | MoE-SpAc: Efficient MoE Inference Based on Speculative Activation Utility in Heterogeneous Edge Scenarios |
| 2604.09562 | 2026-02-11 | A | StreamServe: Adaptive Speculative Flows for Low-Latency Disaggregated LLM Serving |
| 2602.09113 | 2026-02-09 | A | Benchmarking the Energy Savings with Speculative Decoding Strategies |
| 2602.08060 | 2026-02-08 | A | Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices |
| 2602.07223 | 2026-02-06 | A | Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention |
| 2602.07265 | 2026-02-06 | A | XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference |
| 2602.06036 | 2026-02-05 | A | DFlash: Block Diffusion for Flash Speculative Decoding |
| 2602.05145 | 2026-02-05 | A | TIDE: Temporal Incremental Draft Engine for Self-Improving LLM Inference |
| 2602.06019 | 2026-02-05 | A | Multi-Token Prediction via Self-Distillation |
| 2602.05774 | 2026-02-05 | A | Variational Speculative Decoding: Rethinking Draft Training from Token Likelihood to Sequence Acceptance |
| 2602.03769 | 2026-02-03 | A | Reasoning with Latent Tokens in Diffusion Language Models |
| 2602.01762 | 2026-02-02 | A | PRISM: Parametrically Refactoring Inference for Speculative Sampling Draft Models |
| 2602.21224 | 2026-02-02 | A | Make Every Draft Count: Hidden State based Speculative Decoding |
| 2602.01428 | 2026-02-01 | A | Improving the Trade-off Between Watermark Strength and Speculative Sampling Efficiency for Language Models |
| 2602.01469 | 2026-02-01 | A | P-EAGLE: Parallel-Drafting EAGLE with Scalable Training |
| 2602.00509 | 2026-01-31 | A | PROBE: Co-Balancing Computation and Communication in MoE Inference via Real-Time Predictive Prefetching |
| 2601.21622 | 2026-01-29 | A | StarSD: One-for-Many Speculative Decoding |
| 2601.21744 | 2026-01-29 | A | Temporal Guidance for Large Language Models |
| 2601.19278 | 2026-01-27 | A | DART: Diffusion-Inspired Speculative Decoding for Fast LLM Inference |
| 2601.18902 | 2026-01-26 | A | Flatter Tokens are More Valuable for Speculative Draft Model Training |
| 2601.12212 | 2026-01-18 | A | Speculative Sampling with Reinforcement Learning |
| 2601.11652 | 2026-01-15 | A | WISP: Waste- and Interference-Suppressed Distributed Speculative LLM Serving at the Edge via Dynamic Drafting and SLO-Aware Batching |
| 2601.09212 | 2026-01-14 | A | Annealed Relaxation of Speculative Decoding for Faster Autoregressive Image Generation |
| 2601.08273 | 2026-01-13 | A | HIPPO: Accelerating Video Large Language Models Inference via Holistic-aware Parallel Speculative Decoding |
| 2601.07353 | 2026-01-12 | A | TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees |
| 2601.05724 | 2026-01-09 | A | Overcoming Joint Intractability with Lossless Hierarchical Speculative Decoding |
| 2601.05524 | 2026-01-09 | A | Double: Breaking the Acceleration Limit via Double Retrieval Speculative Parallelism |
| 2601.05149 | 2026-01-08 | A | Multi-Scale Local Speculative Decoding for Image Generation |
| 2601.19915 | 2026-01-07 | A | Modeling Next-Token Prediction as Left-Nested Intuitionistic Implication |
| 2601.11580 | 2025-12-31 | A | Speculative Decoding: Performance or Illusion? |
| 2512.23765 | 2025-12-29 | A | Entropy-Aware Token Rejection for Improving Speculative Decoding |
| 2512.23858 | 2025-12-29 | A | Yggdrasil: Bridging Dynamic Speculation and Static Runtime for Latency-Optimal Tree-Based LLM Decoding |
| 2512.22420 | 2025-12-27 | F | Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving |
| 2512.21911 | 2025-12-26 | A | Accelerate Speculative Decoding with Sparse Computation in Verification |
| 2512.20573 | 2025-12-23 | A | Fail Fast, Win Big: Rethinking the Drafting Strategy in Speculative Decoding via Diffusion LLMs |
| 2512.17657 | 2025-12-19 | A | Peeking Into The Future For Contextual Biasing |
| 2512.16273 | 2025-12-18 | A | Fast Collaborative Inference via Distributed Speculative Decoding |
| 2512.15705 | 2025-12-17 | A | Batched Early-Exit LLM Inference Done Right with DREX |
| 2512.14069 | 2025-12-16 | A | RADAR: Accelerate Large Language Model Inference With RL-Based Dynamic Draft Trees |
| 2512.11280 | 2025-12-12 | A | AdaSD: Adaptive Speculative Decoding for Efficient Language Model Inference |
| 2512.09963 | 2025-12-10 | A | GoodSpeed: Optimizing Fair Goodput with Adaptive Speculative Decoding in Distributed Edge Inference |
| 2512.07503 | 2025-12-08 | A | SJD++: Improved Speculative Jacobi Decoding for Training-free Acceleration of Discrete Auto-regressive Text-to-Image Generation |
| 2512.05597 | 2025-12-05 | A | Fast SceneScript: Fast and Accurate Language-Based 3D Scene Understanding via Multi-Token Prediction |
| 2512.02337 | 2025-12-02 | A | SpecPV: Improving Self-Speculative Decoding for Long-Context Generation via Partial Verification |
| 2512.01278 | 2025-12-01 | A | Accelerating Large-Scale Reasoning Model Inference with Sparse Self-Speculative Decoding |
| 2512.00719 | 2025-11-30 | A | SIMPLE: Disaggregating Sampling from GPU Inference into a Decision Plane for Faster Distributed LLM Serving |
| 2511.20340 | 2025-11-25 | A | Scaling LLM Speculative Decoding: Non-Autoregressive Forecasting in Large-Batch Scenarios |
| 2511.20390 | 2025-11-25 | A | FREE: Uncertainty-Aware Autoregression for Parallel Diffusion Transformers |
| 2511.19257 | 2025-11-24 | A | Medusa: Cross-Modal Transferable Adversarial Attacks on Multimodal Medical Retrieval-Augmented Generation |
| 2511.16289 | 2025-11-20 | A | Medusa: Detecting and Removing Failures for Scalable Quantum Computing |
| 2511.15898 | 2025-11-19 | A | Global Resolution: Optimal Multi-Draft Speculative Sampling via Convex Minimization |
| 2511.14102 | 2025-11-18 | A | Specter: Fast MoE Inference via Quantization-Enabled Multi-Step Speculative Offloading |
| 2511.11733 | 2025-11-13 | A | Speculative Decoding in Decentralized LLM Inference: Turning Communication Latency into Computation Throughput |
| 2511.10232 | 2025-11-13 | A | VocalNet-M2: Advancing Low-Latency Spoken Language Modeling via Integrated Multi-Codebook Tokenization and Multi-Token Prediction |
| 2511.11698 | 2025-11-12 | A | Moirai 2.0: When Less Is More for Time Series Forecasting |
| 2511.05963 | 2025-11-08 | A | Next-Latent Prediction Transformers Learn Compact World Models |
| 2511.01695 | 2025-11-03 | A | Collaborative Large Language Model Inference via Resource-Aware Parallel Speculative Decoding |
| 2511.01282 | 2025-11-03 | A | When, What, and How: Rethinking Retrieval-Enhanced Speculative Decoding |
| 2510.27641 | 2025-10-31 | A | SpecAttn: Speculating Sparse Attention |
| 2510.26527 | 2025-10-30 | A | Polybasic Speculative Decoding Through a Theoretical Perspective |
| 2510.26843 | 2025-10-30 | A | CAS-Spec: Cascade Adaptive Self-Speculative Decoding for On-the-Fly Lossless Inference Acceleration of LLMs |
| 2510.25220 | 2025-10-29 | A | GReF: A Unified Generative Framework for Efficient Reranking via Ordered Multi-token Prediction |
| 2510.22641 | 2025-10-26 | A | FastVLM: Self-Speculative Decoding for Fast Vision-Language Model Inference |
| 2510.20280 | 2025-10-23 | A | Context-level Language Modeling by Learning Predictive Context Embeddings |
| 2510.19705 | 2025-10-22 | A | Fast Inference via Hierarchical Speculative Decoding |
| 2510.20064 | 2025-10-22 | A | Not-a-Bandit: Provably No-Regret Drafter Selection in Speculative Decoding for LLMs |
| 2510.20031 | 2025-10-22 | A | Speculative Sampling for Parametric Temporal Point Processes |
| 2510.15545 | 2025-10-17 | A | TokenTiming: A Dynamic Alignment Method for Universal Speculative Decoding Model Pairs |
| 2510.15312 | 2025-10-17 | A | Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution |
| 2510.14751 | 2025-10-16 | A | Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries |
| 2510.13161 | 2025-10-15 | A | Mirror Speculative Decoding: Breaking the Serial Barrier in LLM Inference |
| 2510.12966 | 2025-10-14 | A | 3-Model Speculative Decoding |
| 2510.13876 | 2025-10-13 | A | What Layers When: Learning to Skip Compute in LLMs with Residual Gates |
| 2510.13847 | 2025-10-11 | A | DynaSpec: Context-aware Dynamic Speculative Sampling for Large-Vocabulary Language Models |
| 2510.10003 | 2025-10-11 | A | MTP-S2UT: Enhancing Speech-to-Speech Translation Quality with Multi-token Prediction |
| 2510.10302 | 2025-10-11 | A | SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference |
| 2510.05421 | 2025-10-06 | A | Draft, Verify, and Improve: Toward Training-Aware Speculative Decoding |
| 2510.04147 | 2025-10-05 | A | Self Speculative Decoding for Diffusion Large Language Models |
| 2510.03929 | 2025-10-04 | A | Self-Speculative Masked Diffusions |
| 2510.02851 | 2025-10-03 | A | Action Deviation-Aware Inference for Low-Latency Wireless Robots |
| 2510.02128 | 2025-10-02 | A | The Disparate Impacts of Speculative Decoding |
| 2510.02212 | 2025-10-02 | A | DiFFPO: Training Diffusion LLMs to Reason Fast and Furious via Reinforcement Learning |
| 2510.01336 | 2025-10-01 | A | HiSpec: Hierarchical Speculative Decoding for LLMs |
| 2509.24435 | 2025-09-29 | A | Alternatives To Next Token Prediction In Text Generation -- A Survey |
| 2509.23186 | 2025-09-27 | A | Understanding and Enhancing the Planning Capability of Language Models via Multi-Token Prediction |
| 2509.21740 | 2025-09-26 | A | Self-Speculative Biased Decoding for Faster Re-Translation |
| 2509.21689 | 2025-09-25 | A | SpecMER: Fast Protein Generation with K-mer Guided Speculative Decoding |
| 2509.19873 | 2025-09-24 | A | SpecMamba: Accelerating Mamba Inference on FPGA with Speculative Decoding |
| 2509.20416 | 2025-09-24 | A | FastEagle: Cascaded Drafting for Accelerating Speculative Decoding |
| 2509.19368 | 2025-09-19 | A | Pipeline Parallelism is All You Need for Optimized Early-Exit Based Self-Speculative Decoding |
| 2509.13848 | 2025-09-17 | A | SpecDiff: Accelerating Diffusion Model Inference with Self-Speculation |
| 2509.18362 | 2025-09-16 | A | FastMTP: Accelerating LLM Inference with Enhanced Multi-Token Prediction |
| 2509.11628 | 2025-09-15 | A | SpeCa: Accelerating Diffusion Transformers with Speculative Feature Caching |
| 2509.11815 | 2025-09-15 | A | SpecVLM: Fast Speculative Decoding in Vision-Language Models |
| 2509.05614 | 2025-09-06 | A | SpecPrune-VLA: Accelerating Vision-Language-Action Models via Action-Aware Self-Speculative Pruning |
| 2509.04576 | 2025-09-04 | A | Communication-Efficient Collaborative LLM Inference via Distributed Speculative Decoding |
| 2508.21706 | 2025-08-29 | A | Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with Speculative Decoding |
| 2508.20559 | 2025-08-28 | A | Leveraging Generative Models for Real-Time Query-Driven Text Summarization in Large-Scale Web Search |
| 2508.19228 | 2025-08-26 | A | Predicting the Order of Upcoming Tokens Improves Language Modeling |
| 2508.17739 | 2025-08-25 | A | Speculative Safety-Aware Decoding |
| 2508.17467 | 2025-08-24 | A | MoE-Inference-Bench: Performance Evaluation of Mixture of Expert Large Language and Vision Models |
| 2508.15371 | 2025-08-21 | A | Confidence-Modulated Speculative Decoding for Large Language Models |
| 2508.15044 | 2025-08-20 | A | Reward-Shifted Speculative Sampling Is An Efficient Test-Time Weak-to-Strong Aligner |
| 2508.11189 | 2025-08-15 | A | Novel Parasitic Dual-Scale Modeling for Efficient and Accurate Multilingual Speech Translation |
| 2508.10123 | 2025-08-13 | A | Nested-ReFT: Efficient Reinforcement Learning for Large Language Model Fine-Tuning via Off-Policy Rollouts |
| 2508.09072 | 2025-08-12 | A | READER: Retrieval-Assisted Drafter for Efficient LLM Inference |
| 2508.08192 | 2025-08-11 | A | Efficient Speculative Decoding for Llama at Scale: Challenges and Solutions |
| 2508.07227 | 2025-08-10 | A | LP-Spec: Leveraging LPDDR PIM for Efficient LLM Mobile Speculative Inference with Architecture-Dataflow Co-Optimization |
| 2508.06262 | 2025-08-08 | A | Llasa+: Free Lunch for Accelerated and Streaming Llama-Based Speech Synthesis |
| 2508.04462 | 2025-08-06 | A | CARD: A Cache-Assisted Parallel Speculative Decoding Framework via Query-and-Correct Paradigm for Accelerating LLM Inference |
| 2507.15130 | 2025-07-20 | A | Enhancing Visual Planning with Auxiliary Tasks and Multi-token Prediction |
| 2507.11851 | 2025-07-16 | A | Your LLM Knows the Future: Uncovering Its Multi-Token Prediction Potential |
| 2507.09955 | 2025-07-14 | A | DeepSeek: Paradigm Shifts and Technical Evolution in Large AI Models |
| 2506.22694 | 2025-06-28 | A | VOCABTRIM: Vocabulary Pruning for Efficient Speculative Decoding in LLMs |
| 2506.22023 | 2025-06-27 | A | Robust and Efficient Autoregressive Speech Synthesis with Dynamic Chunk-wise Prediction Policy |
| 2506.22396 | 2025-06-27 | A | QuickSilver -- Speeding up LLM Inference through Dynamic Token Halting, KV Skipping, Contextual Token Fusion, and Adaptive Matryoshka Quantization |
| 2506.15051 | 2025-06-18 | A | Sequential Policy Gradient for Adaptive Hyperparameter Optimization |
| 2506.14158 | 2025-06-17 | A | S$^4$C: Speculative Sampling with Syntactic and Semantic Coherence for Efficient Inference of Large Language Models |
| 2506.17296 | 2025-06-17 | A | Semantic uncertainty in advanced decoding methods for LLM generation |
| 2506.12537 | 2025-06-14 | A | What Makes a Good Speech Tokenizer for LLM-Centric Speech Generation? A Systematic Study |
| 2506.11309 | 2025-06-12 | A | SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding |
| 2506.09990 | 2025-06-11 | A | Chain-of-Action: Trajectory Autoregressive Modeling for Robotic Manipulation |
| 2506.09556 | 2025-06-11 | A | MEDUSA: A Multimodal Deep Fusion Multi-Stage Training Framework for Speech Emotion Recognition in Naturalistic Conditions |
| 2506.08373 | 2025-06-10 | A | Draft-based Approximate Inference for LLMs |
| 2506.08980 | 2025-06-10 | A | AdaDec: A Uncertainty-Guided Lookahead Decoding Framework for LLM-Based Code Generation |
| 2506.07900 | 2025-06-09 | A | MiniCPM4: Ultra-Efficient LLMs on End Devices |
| 2506.06854 | 2025-06-07 | A | DONUT: A Decoder-Only Model for Trajectory Prediction |
| 2506.05781 | 2025-06-06 | A | Generating Long Semantic IDs in Parallel for Recommendation |
| 2506.04708 | 2025-06-05 | A | Accelerated Test-Time Scaling with Model-Free Speculative Sampling |
| 2506.05632 | 2025-06-05 | A | List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression |
| 2506.04118 | 2025-06-04 | A | Guided Speculative Inference for Efficient Test-Time Alignment of LLMs |
| 2506.03566 | 2025-06-04 | A | POSS: Position Specialist Generates Better Draft for Speculative Decoding |
| 2506.03206 | 2025-06-02 | A | Out-of-Vocabulary Sampling Boosts Speculative Decoding |
| 2506.01380 | 2025-06-02 | A | Playing with Transformer at 30+ FPS via Next-Frame Diffusion |
| 2506.01206 | 2025-06-01 | A | Mamba Drafters for Speculative Decoding |
| 2505.24544 | 2025-05-30 | A | Cross-Attention Speculative Decoding |
| 2505.24584 | 2025-05-30 | A | AutoChemSchematic AI: Agentic Physics-Aware Automation for Chemical Manufacturing Scale-Up |
| 2505.24196 | 2025-05-30 | A | CLaSp: In-Context Layer Skip for Self-Speculative Decoding |
| 2505.23219 | 2025-05-29 | A | Ghidorah: Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism |
| 2505.22179 | 2025-05-28 | A | Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design |
| 2505.22757 | 2025-05-28 | A | Pre-Training Curriculum for Multi-Token Prediction in Language Models |
| 2505.22135 | 2025-05-28 | A | RAD: Redundancy-Aware Distillation for Hybrid Models via Self-Speculative Decoding |
| 2505.20776 | 2025-05-27 | A | SpecExtend: A Drop-in Enhancement for Speculative Decoding of Long Sequences |
| 2505.21594 | 2025-05-27 | A | Fast and Cost-effective Speculative Edge-Cloud Decoding with Early Exits |
| 2505.19634 | 2025-05-26 | A | Faster and Better LLMs via Latency-Aware Test-Time Scaling |
| 2505.19201 | 2025-05-25 | A | DREAM: Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimodal Speculative Decoding |
| 2505.20334 | 2025-05-24 | A | Lookahead Q-Cache: Achieving More Consistent KV Cache Eviction via Pseudo Query |
| 2505.17505 | 2025-05-23 | A | L-MTP: Leap Multi-Token Prediction Beyond Adjacent Context for Large Language Models |
| 2505.17549 | 2025-05-23 | A | EGA-V2: An End-to-end Generative Framework for Industrial Advertising |
| 2505.20316 | 2025-05-23 | A | Reinforcement Speculative Decoding for Fast Ranking |
| 2505.16162 | 2025-05-22 | A | KNN-SSD: Enabling Dynamic Self-Speculative Decoding via Nearest Neighbor Layer Set Optimization |
| 2505.15141 | 2025-05-21 | A | BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms |
| 2505.15380 | 2025-05-21 | A | Accelerating Autoregressive Speech Synthesis Inference With Speech Speculative Decoding |
| 2505.14260 | 2025-05-20 | A | Speculative Decoding Reimagined for Multimodal Large Language Models |
| 2505.13254 | 2025-05-19 | A | HeteroSpec: Leveraging Contextual Heterogeneity for Efficient Speculative Decoding |
| 2505.12728 | 2025-05-19 | A | SpecFLASH: A Latent-Guided Semi-autoregressive Speculative Decoding Framework for Efficient Multimodal Generation |
| 2505.13204 | 2025-05-19 | A | Alignment-Augmented Speculative Decoding with Alignment Sampling and Conditional Verification |
| 2506.01986 | 2025-05-16 | A | SpecMemo: Speculative Decoding is in Your Pocket |
| 2505.10259 | 2025-05-15 | A | SpecOffload: Unlocking Latent GPU Capacity for LLM Inference on Resource-Constrained Devices |
| 2505.10518 | 2025-05-15 | A | Multi-Token Prediction Needs Registers |
| 2505.08600 | 2025-05-13 | A | Automatic Task Detection and Heterogeneous LLM Speculative Decoding |
| 2504.18583 | 2025-04-23 | A | PARD: Accelerating LLM Inference with Low-Cost PARallel Draft Model Adaptation |
| 2504.15475 | 2025-04-21 | A | Speculative Sampling via Exponential Races |
| 2504.08850 | 2025-04-11 | A | SpecEE: Accelerating Large Language Model Inference with Speculative Early Exiting |
| 2504.07433 | 2025-04-10 | A | From Token to Line: Enhancing Code Generation with a Long-Term Perspective |
| 2504.06419 | 2025-04-08 | A | SPIRe: Boosting LLM Inference Throughput with Speculative Decoding |
| 2504.05598 | 2025-04-08 | A | DEL: Context-Aware Dynamic Exit Layer for Efficient Self-Speculative Decoding |
| 2504.04104 | 2025-04-05 | A | SpecPipe: Accelerating Pipeline Parallelism-based LLM Inference with Speculative Decoding |
| 2504.08784 | 2025-04-05 | A | SLOs-Serve: Optimized Serving of Multi-SLO LLMs |
| 2504.04060 | 2025-04-05 | A | VocalNet: Speech LLM with Multi-Token Prediction for Faster and High-Quality Generation |
| 2504.03159 | 2025-04-04 | A | Beyond the Next Token: Towards Prompt-Robust Zero-Shot Classification via Efficient Multi-Token Prediction |
| 2504.00030 | 2025-03-28 | A | Token-Driven GammaTune: Adaptive Calibration for Enhanced Speculative Decoding |
| 2503.21801 | 2025-03-24 | A | Efficient Joint Prediction of Multiple Future Tokens |
| 2503.14075 | 2025-03-18 | A | Growing a Multi-head Twig via Distillation and Reinforcement Learning to Accelerate Large Vision-Language Models |
| 2503.13565 | 2025-03-17 | A | ML-SpecQD: Multi-Level Speculative Decoding with Quantized Drafts |
| 2503.11486 | 2025-03-14 | A | A Review of DeepSeek Models' Key Innovative Techniques |
| 2503.10325 | 2025-03-13 | A | Collaborative Speculative Inference for Efficient LLM Inference Serving |
| 2503.07807 | 2025-03-10 | A | Training Domain Draft Models for Speculative Decoding: Best Practices and Insights |
| 2503.07154 | 2025-03-10 | A | Ideas in Inference-time Scaling can Benefit Generative Pre-training Algorithms |
| 2503.05330 | 2025-03-07 | A | Speculative Decoding for Multi-Sample Inference |
| 2503.03434 | 2025-03-05 | A | RASD: Retrieval-Augmented Speculative Decoding |
| 2503.04845 | 2025-03-05 | A | Medusa 84 SiH -- A novel high Selectivity Electron Beam Resist for Diamond Quantum Technologies |
| 2503.01840 | 2025-03-03 | A | EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test |
| 2503.00491 | 2025-03-01 | A | Tutorial Proposal: Speculative Decoding for Efficient LLM Inference |
| 2502.20704 | 2025-02-28 | A | Fuzzy Speculative Decoding for a Tunable Accuracy-Runtime Tradeoff |
| 2502.20330 | 2025-02-27 | A | RAPID: Long-Context Inference with Retrieval-Augmented Speculative Decoding |
| 2503.04784 | 2025-02-27 | A | KunlunBaize: LLM with Multi-Scale Convolution and Multi-Token Prediction Under TransformerX Framework |
| 2502.16880 | 2025-02-24 | A | CORAL: Learning Consistent Representations across Multi-step Training with Lighter Speculative Drafter |
| 2502.15197 | 2025-02-21 | A | TETRIS: Optimal Draft Token Selection for Batch Speculative Decoding |
| 2502.15572 | 2025-02-21 | A | DReSD: Dense Retrieval for Speculative Decoding |
| 2502.14856 | 2025-02-20 | A | FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling |
| 2502.13652 | 2025-02-19 | A | C2T: A Classifier-Based Tree Construction Method in Speculative Decoding |
| 2502.11018 | 2025-02-16 | A | GRIFFIN: Effective Token Alignment for Faster Speculative Decoding |
| 2502.09419 | 2025-02-13 | A | On multi-token prediction for efficient LLM inference |
| 2502.07864 | 2025-02-11 | A | TransMLA: Multi-Head Latent Attention Is All You Need |
| 2502.06282 | 2025-02-10 | A | Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE |
| 2502.10424 | 2025-02-05 | A | QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache |
| 2502.02040 | 2025-02-04 | A | M2R2: Mixture of Multi-Rate Residuals for Efficient Transformer Inference |
| 2502.02493 | 2025-02-04 | A | EasySpec: Layer-Parallel Speculative Decoding for Efficient Multi-GPU Utilization |
| 2502.01090 | 2025-02-03 | A | Classic4Children: Adapting Chinese Literary Classics for Children with Large Language Model |
| 2501.19309 | 2025-01-31 | A | Judge Decoding: Faster Speculative Sampling Requires Going Beyond Model Alignment |
| 2501.12162 | 2025-01-21 | A | AdaServe: Accelerating Multi-SLO LLM Serving with SLO-Customized Speculative Decoding |
| 2501.05370 | 2025-01-09 | A | Accelerated Diffusion Models via Speculative Sampling |
| 2412.18934 | 2024-12-25 | A | Dovetail: A CPU/GPU Heterogeneous Speculative Decoding for LLM inference |
| 2412.12226 | 2024-12-16 | A | Apollo-Forecast: Overcoming Aliasing and Inference Speed Challenges in Language Models for Time Series Forecasting |
| 2412.10208 | 2024-12-13 | A | Efficient Generative Modeling with Residual Vector Quantization-Based Tokens |
| 2412.00061 | 2024-11-25 | A | Speculative Decoding with CTC-based Draft Model for LLM Inference Acceleration |
| 2411.13157 | 2024-11-20 | A | Closer Look at Efficient Inference Methods: A Survey of Speculative Decoding |
| 2411.10666 | 2024-11-16 | A | SAM Decoding: Speculative Decoding via Suffix Automaton |
| 2411.05894 | 2024-11-08 | A | SSSD: Simply-Scalable Speculative Decoding |
| 2411.04975 | 2024-11-07 | A | SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications |
| 2411.01076 | 2024-11-01 | A | When Speculation Spills Secrets: Side Channels via Speculative Decoding In LLMs |
| 2411.00841 | 2024-10-30 | A | A Theoretical Perspective for Speculative Decoding Algorithm |
| 2411.00853 | 2024-10-30 | A | Accelerated AI Inference via Dynamic Execution Methods |
| 2410.20418 | 2024-10-27 | A | Inevitable Trade-off between Watermark Strength and Speculative Sampling Efficiency for Language Models |
| 2410.18234 | 2024-10-23 | A | Multi-Draft Speculative Sampling: Canonical Decomposition and Theoretical Limits |
| 2410.17765 | 2024-10-23 | A | Faster Language Models with Better Multi-Token Prediction Using Tensor Decomposition |
| 2410.18160 | 2024-10-23 | A | Future Token Prediction -- Causal Language Modelling with Per-Token Semantic State Vector for Multi-Token Prediction |
| 2410.17375 | 2024-10-22 | A | AMUSD: Asynchronous Multi-Device Speculative Decoding for LLM Acceleration |
| 2410.17175 | 2024-10-22 | A | Remote Timing Attacks on Efficient Language Model Inference |
| 2410.13839 | 2024-10-17 | A | Accelerating Codec-based Speech Synthesis with Multi-Token Prediction and Speculative Decoding |
| 2410.10141 | 2024-10-14 | A | Temperature-Centric Investigation of Speculative Decoding with Knowledge Distillation |
| 2410.06916 | 2024-10-09 | A | SWIFT: On-the-Fly Self-Speculative Decoding for LLM Inference Acceleration |
| 2410.05589 | 2024-10-08 | A | ParallelSpec: Parallel Drafter for Efficient Speculative Decoding |
| 2410.05165 | 2024-10-07 | A | Efficient Inference for Large Language Model-based Generative Recommendation |
| 2410.03355 | 2024-10-04 | A | LANTERN: Accelerating Visual Autoregressive Models with Relaxed Speculative Decoding |
| 2410.03804 | 2024-10-04 | A | Mixture of Attentions For Speculative Decoding |
| 2410.10846 | 2024-10-01 | A | Duo-LLM: A Framework for Studying Adaptive Computation in Large Language Models |
| 2410.01028 | 2024-10-01 | A | Draft on the Fly: Adaptive Self-Speculative Decoding using Cosine Similarity |
| 2409.15869 | 2024-09-24 | A | Whisper in Medusa's Ear: Multi-head Efficient Decoding for Transformer-based ASR |
| 2409.10644 | 2024-09-16 | A | Improving Multi-candidate Speculative Decoding |
| 2409.08148 | 2024-09-12 | A | Faster Speech-LLaMA Inference with Multi-token Prediction |
| 2409.00142 | 2024-08-30 | A | Dynamic Depth Decoding: Faster Speculative Decoding for LLMs |
| 2408.15766 | 2024-08-28 | A | Learning Harmonized Representations for Speculative Sampling |
| 2408.15562 | 2024-08-28 | A | Boosting Lossless Speculative Decoding via Feature Sampling and Partial Alignment Distillation |
| 2408.11049 | 2024-08-20 | A | MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding |
| 2408.08470 | 2024-08-16 | A | Context-Aware Assistant Selection for Improved Inference Acceleration with Large Language Models |
| 2408.11850 | 2024-08-13 | A | PEARL: Parallel Speculative Decoding with Adaptive Draft Length |
| 2408.00264 | 2024-08-01 | A | Clover-2: Accurate Inference for Regressive Lightweight Speculative Decoding |
| 2407.21082 | 2024-07-30 | A | Accelerating Large Language Model Inference with Self-Supervised Early Exits |
| 2407.16207 | 2024-07-23 | A | Graph-Structured Speculative Decoding |
| 2407.11798 | 2024-07-16 | A | PipeInfer: Accelerating LLM Inference using Asynchronous Pipelined Speculation |
| 2407.06590 | 2024-07-09 | A | Revolutionizing Battery Disassembly: The Design and Implementation of a Battery Disassembly Autonomous Mobile Manipulator Robot(BEAM-1) |
| 2407.01955 | 2024-07-02 | A | S2D: Sorted Speculative Decoding For More Efficient Deployment of Nested Large Language Models |
| 2406.16858 | 2024-06-24 | A | EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees |
| 2406.16758 | 2024-06-24 | A | Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters |
| 2406.14066 | 2024-06-20 | A | TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput |
| 2406.11016 | 2024-06-16 | A | Optimized Speculative Sampling for GPU Hardware Accelerators |
| 2406.03853 | 2024-06-06 | A | Speculative Decoding via Early-exiting for Faster LLM Inference with Thompson Sampling Control Mechanism |
| 2406.02532 | 2024-06-04 | A | SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices |
| 2406.01698 | 2024-06-03 | A | Demystifying AI Platform Design for Distributed Inference of Next-Generation LLM models |
| 2405.20314 | 2024-05-30 | A | S3D: A Simple and Cost-Effective Self-Speculative Decoding Scheme for Low-Memory GPUs |
| 2405.19261 | 2024-05-29 | A | Faster Cascades via Speculative Decoding |
| 2405.13019 | 2024-05-15 | A | A Comprehensive Survey of Accelerated Generation Techniques in Large Language Models |
| 2405.00888 | 2024-05-01 | A | DynaMo: Accelerating Language Model Inference with Dynamic Multi-Token Sampling |
| 2404.19737 | 2024-04-30 | A | Better & Faster Large Language Models via Multi-token Prediction |
| 2404.18911 | 2024-04-29 | A | Kangaroo: Lossless Self-Speculative Decoding via Double Early Exiting |
| 2404.16710 | 2024-04-25 | A | LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding |
| 2404.15778 | 2024-04-24 | A | BASS: Batched Attention-optimized Speculative Sampling |
| 2404.12022 | 2024-04-18 | A | Parallel Decoding via Hidden Transfer for Lossless Large Language Model Acceleration |
| 2404.08856 | 2024-04-13 | A | On Speculative Decoding for Multimodal Large Language Models |
| 2404.08509 | 2024-04-12 | A | Efficient Interactive LLM Serving with Proxy Model-based Sequence Length Prediction |
| 2403.10444 | 2024-03-15 | A | Block Verification Accelerates Speculative Decoding |
| 2403.00858 | 2024-02-29 | A | Direct Alignment of Draft Model for Speculative Decoding with Chat-Fine-Tuned LLMs |
| 2402.15758 | 2024-02-24 | A | Chimera: A Lossless Decoding Method for Accelerating Large Language Models Inference by Fusing all Tokens |
| 2402.13720 | 2024-02-21 | A | Ouroboros: Generating Longer Drafts Phrase by Phrase for Faster Speculative Decoding |
| 2402.11131 | 2024-02-16 | A | Speculative Streaming: Fast LLM Inference without Auxiliary Models |
| 2402.05109 | 2024-02-07 | A | Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding |
| 2402.02057 | 2024-02-03 | A | Break the Sequential Dependency of LLM Inference Using Lookahead Decoding |
| 2402.01528 | 2024-02-02 | A | Decoding Speculative Decoding |
| 2401.15077 | 2024-01-26 | A | EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty |
| 2401.10774 | 2024-01-19 | A | Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads |
| 2401.07851 | 2024-01-15 | A | Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding |
| 2401.06706 | 2024-01-12 | A | Multi-Candidate Speculative Decoding |
| 2311.14479 | 2023-11-24 | A | Controlled Text Generation via Language Model Arithmetic |
| 2311.13581 | 2023-11-22 | A | PaSS: Parallel Speculative Sampling |
| 2311.08252 | 2023-11-14 | A | REST: Retrieval-Based Speculative Decoding |
| 2311.04951 | 2023-11-08 | A | Leveraging Speculative Sampling and KV-Cache Optimizations Together for Generative AI using OpenVINO |
| 2310.15141 | 2023-10-23 | A | SpecTr: Fast Speculative Decoding via Optimal Transport |
| 2310.08461 | 2023-10-12 | A | DistillSpec: Improving Speculative Decoding via Knowledge Distillation |
| 2310.07177 | 2023-10-11 | A | Online Speculative Decoding |
| 2310.05507 | 2023-10-09 | A | MEDUSA: Scalable Biometric Sensing in the Wild through Distributed MIMO Radars |
| 2309.10299 | 2023-09-19 | A | Using fine-tuning and min lookahead beam search to improve Whisper |
| 2309.08168 | 2023-09-15 | A | Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding |
| 2309.00255 | 2023-09-01 | A | SortedNet: A Scalable and Generalized Framework for Training Modular Deep Neural Networks |
| 2308.04623 | 2023-08-08 | A | Accelerating LLM Inference with Staged Speculative Decoding |
| 2302.01318 | 2023-02-02 | A | Accelerating Large Language Model Decoding with Speculative Sampling |
| 2212.09561 | 2022-12-19 | A | Large Language Models are Better Reasoners with Self-Verification |
| 2212.05433 | 2022-12-11 | A | Beyond circular-arc graphs -- recognizing lollipop graphs and medusa graphs |
| 2204.05698 | 2022-04-12 | A | Medusa: Universal Feature Learning via Attentional Multitasking |
| 2203.16487 | 2022-03-30 | A | Speculative Decoding: Exploiting Speculative Execution for Accelerating Seq2seq Generation |
| 2202.06689 | 2022-02-14 | A | CodeFill: Multi-token Code Completion by Jointly Learning from Structure and Naming Sequences |
| 2110.06063 | 2021-10-12 | A | MEDUSA: Multi-scale Encoder-Decoder Self-Attention Deep Neural Network Architecture for Medical Image Analysis |
| 2012.08529 | 2020-12-15 | A | MEDUSA: Minkowski functionals estimated from Delaunay tessellations of the three-dimensional large-scale structure |
| 2010.08318 | 2020-10-16 | A | Multi-task Learning of Negation and Speculation for Targeted Sentiment Classification |
| 1912.13282 | 2019-12-31 | A | Medusa: A C++ Library for solving PDEs using Strong Form Mesh-Free methods |
| 1812.04312 | 2018-12-11 | A | Status of the MEDUSAE post-processing method to detect circumstellar objects in high-contrast multispectral images |
| 1712.04030 | 2017-12-11 | A | Major impact from a minor merger - The extraordinary hot molecular gas flow in the Eye of the NGC 4194 Medusa galaxy |
| 1604.03302 | 2016-04-12 | A | Homotopy equivalence between Voronoi medusa and Delaunay medusa |
| 1511.07185 | 2015-11-23 | A | Medusa: An Efficient Cloud Fault-Tolerant MapReduce |
| 1407.8347 | 2014-07-31 | A | Molecular tendrils feeding star formation in the Eye of the Medusa - The Medusa merger in high resolution 12CO 2-1 maps |
| 1404.1562 | 2014-04-06 | A | Ionized Gas Kinematics at High Resolution IV: Star Formation and a Rotating Core in the Medusa (NGC 4194) |
| 1209.5434 | 2012-09-24 | A | The Medusa of Spatial Sorting: 3D Kinetic Alpha Complexes and Implementation |
| 1102.5047 | 2011-02-24 | A | The Medusa Algorithm for Polynomial Matings |
| 1008.2095 | 2010-08-12 | A | 13CO 1-0 imaging of the Medusa merger, NGC4194 |
| 1008.0422 | 2010-08-02 | A | Chronology of star formation and disk evolution in the Eagle Nebula |
| 0808.3883 | 2008-08-28 | A | Stars and gas in the Medusa merger |
| 0601240 | 2006-01-11 | A | MEDUSA - New Model of Internet Topology Using k-shell Decomposition |
| 0508637 | 2005-08-30 | A | Sub-arcsecond imaging of the radio continuum and neutral hydrogen in the Medusa merger |
| 0108083 | 2001-08-06 | A | Gas properties in the Medusa minor merger - comparing with ULIRGs |
| 0103416 | 2001-03-26 | A | A Molecular Tidal Tail in the Medusa Minor Merger |
| 0008233 | 2000-08-16 | A | Complex molecular gas structure in the Medusa merger |

### KV cache, prefix caching, paged attention (428)

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.28038 | 2026-12-17 | F | Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents |
| 2612.29390 | 2026-12-17 | F | Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving |
| 2612.25912 | 2026-12-16 | A | RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution |
| 2612.23651 | 2026-12-15 | A | DP-Prefix: Differentially Private Prefix Cache Sharing on LLM Serving Systems |
| 2612.24686 | 2026-12-15 | A | Asymmetric Optical Broadcast Memory: Slow Fiber for Fast Prefill |
| 2612.24258 | 2026-12-15 | A | Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes |
| 2612.25352 | 2026-12-15 | A | Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills |
| 2612.23653 | 2026-12-15 | A | Beyond Voting: Learning Internal Correction from Answer Competition |
| 2612.22714 | 2026-12-14 | A | DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving |
| 2612.20623 | 2026-12-13 | A | Clocked HRM: A Two-Timescale Hierarchical Reasoning Model |
| 2612.19499 | 2026-12-11 | A | Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness |
| 2612.18060 | 2026-12-11 | A | Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision |
| 2612.16243 | 2026-12-10 | A | KVCC: Compiling KV Cache Optimizations into Production Inference Engines |
| 2612.17080 | 2026-12-10 | A | LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers |
| 2612.15740 | 2026-12-09 | A | SuBitKV: Sub-Bit KV Cache Compression for Autoregressive Video Generation |
| 2612.14893 | 2026-12-09 | F | Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving |
| 2612.15197 | 2026-12-09 | A | UnifiedSparse: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving |
| 2612.13607 | 2026-12-08 | A | TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale |
| 2612.14019 | 2026-12-08 | A | KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression |
| 2612.14014 | 2026-12-08 | A | BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts |
| 2612.10955 | 2026-12-07 | A | CrossReplay: Prefix Caching Across Hybrid Language Models |
| 2612.11196 | 2026-12-07 | A | SALT: Fail-Fast Session Admission for Prefix-Cached LLM Serving under Overload |
| 2612.12029 | 2026-12-07 | A | Rearchitecting the KV Cache for On-CPU LLM Serving |
| 2612.10291 | 2026-12-07 | A | AI Token Economics: A Cross-Layer Cost Model for LLM Inference on GPU, Optical, and CXL Memory Infrastructure |
| 2612.11674 | 2026-12-07 | A | Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill |
| 2612.05158 | 2026-12-03 | A | Semantic Token Ordering for Faithful Video Diffusion Acceleration |
| 2612.06553 | 2026-12-03 | A | Ranking Beyond Retrieval: Bounded Personalization, LLM Reranking and Exact-Name Resolution for Enterprise MCP Tool Discovery |
| 2612.03651 | 2026-12-02 | A | AutoCache: Agentic Search for LLM Prefix Cache Compression |
| 2612.00909 | 2026-12-01 | A | Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect on the Shared System Prompt |
| 2611.40264 | 2026-11-30 | A | PrefixChain: Compact Prefix Caching for Hybrid LLMs |
| 2612.02487 | 2026-11-27 | F | Write, Return, Reserve: KV Memory for Multi-User CPU LLM Servers under a Memory Budget |
| 2611.35764 | 2026-11-26 | A | RebaseKV: Hiding Prefill Latency in Multi-Agent LLMs via Optimistic Cache Alignment |
| 2611.32295 | 2026-11-24 | A | Norn: Context-Length-Aware Optimization of Weight and KV Cache Placement for Offloaded LLM Inference |
| 2611.32345 | 2026-11-24 | A | LRQ-Cache: Compressing Feature Caches in Video Diffusion via Low-Rank Approximation and Quantization |
| 2611.32634 | 2026-11-24 | A | ModelLess: A Serverless System for Multi-Tier LLM Inference on Shared GPUs |
| 2611.30027 | 2026-11-23 | A | Faster than FP8 Without FP4 Hardware: 4-bit KV-Cache Decoding on Hopper GPUs |
| 2611.29877 | 2026-11-23 | A | Towards Agentic Video Corpus Moment Retrieval |
| 2611.29709 | 2026-11-22 | A | Cache the Knowledge, Not Just the Prompt: Dynamic Datalog as the Action Language for LLM Agents |
| 2611.26020 | 2026-11-19 | A | FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models |
| 2611.23035 | 2026-11-17 | F | Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with Unchanged Attention Kernels |
| 2611.22238 | 2026-11-17 | A | Context Has a Price: Adding and Removing Context for LLM Coding Agents under Prefix Caching |
| 2611.22243 | 2026-11-17 | A | From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block |
| 2611.20893 | 2026-11-16 | A | Disaggregated LLM Inference in Space: A Communication Feasibility Study |
| 2611.15372 | 2026-11-11 | A | LLMRunner: Closed Workload Model Performance Testing Framework for LLM Servings |
| 2611.15130 | 2026-11-11 | A | Read Once, Answer Many: Parallel Prompting for Shared-Context LLM Inference |
| 2611.13412 | 2026-11-10 | A | Bursts That Outlast Themselves: Persistent Degradation in Prefix-Cached Agent Serving |
| 2611.11761 | 2026-11-09 | A | BridgeKV: Large-Model Prefill and Small-Model Decoding for LLM Inference via KV Cache Translation |
| 2611.13176 | 2026-11-09 | A | SHADOWPREFILL: Keeping Your Next Model Warm for Per-Step Model Routing in Agentic LLM Serving |
| 2611.11319 | 2026-11-08 | A | Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference |
| 2611.10756 | 2026-11-07 | A | Mirage: Provable Defense Against LLM KV Cache Timing Side Channels with Topology-Aware Isolation |
| 2611.08902 | 2026-11-06 | A | Inside the Trap: A Renewal Law for Prefix-Cache Collapse in LLM Agent Serving |
| 2611.09474 | 2026-11-06 | A | Nebula: Distributed Position-Independent Caching for LLM Serving |
| 2611.09715 | 2026-11-06 | A | Intent-Aware Caching for Efficient LLM Serving |
| 2611.08321 | 2026-11-05 | A | ControlAnything: Generative UI and On-Demand Device Integration for Mixed-Reality Hand Interaction by a Coding Agent |
| 2611.04807 | 2026-11-03 | A | Asymptotic Optimality of $cμ$-Rule for LLM Inference Scheduling under Memory Constraint |
| 2611.02601 | 2026-11-02 | A | Parallelism-Aligned Pruning and Round-Aware Context Reuse for On-Device Multimodal Agents |
| 2611.00391 | 2026-10-30 | A | Rethinking KV Cache Eviction for Agentic LLM Serving |
| 2610.41480 | 2026-10-30 | A | KV-Cache Patching: Tracing How and Where Fine-Tuned Behaviors Arise |
| 2610.41508 | 2026-10-30 | A | HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads |
| 2610.41160 | 2026-10-30 | A | ARK: Avoiding Routing Collisions for KV Cache Transfer in Disaggregated LLM Inference |
| 2612.27295 | 2026-10-29 | A | HeteroKV: Request-Level KV Tiering Across Heterogeneous Memory for LLM Decode |
| 2610.38315 | 2026-10-28 | A | LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute |
| 2610.36355 | 2026-10-26 | A | WAKMan: Workload Aware KVCache Manager |
| 2610.34731 | 2026-10-26 | A | MCF: A Memory- and Communication-Aware Co-Designed Framework for Long-Context LLM Inference |
| 2610.34817 | 2026-10-26 | A | Silent and Costly: Characterizing and Detecting Prompt-Caching Mis-Integration in LLM Agents |
| 2610.33475 | 2026-10-24 | A | LLMs in Cloud: A Discussion on Architecture, Orchestration, and Inference |
| 2610.30791 | 2026-10-22 | A | Gandalf: Flash Shall Not Die! Increasing Flash Storage Lifetime for KV Cache Offloading in LLM Serving |
| 2610.25456 | 2026-10-18 | A | System X: An LLM Decision Model That Replies from Its Own KV Cache |
| 2610.24481 | 2026-10-17 | A | DuoLM: Fast and Effective Personalized Recommendation with Language Models |
| 2610.24499 | 2026-10-17 | A | TideKV: Delayed KV Eviction via Layer-Wise Chunked Prefill for Memory-Efficient Long-Context LLM Inference |
| 2610.23796 | 2026-10-16 | A | FuTransformer: FP8 prefill and INT4 decode for Llama-style inference on Hopper |
| 2610.21500 | 2026-10-15 | A | When the KV Cache Is Slower Than the GPU: Scaling Remote KV Tiers for Context-Parallel Prefill |
| 2610.21241 | 2026-10-15 | A | Range: Decoupling KV-Cache Reuse Granularity from Storage Work |
| 2610.18642 | 2026-10-13 | A | MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization |
| 2610.18444 | 2026-10-13 | A | An Optical KV Cache Network for Disaggregated LLM Serving |
| 2610.17795 | 2026-10-13 | A | Quota-Based Aging for Prediction-Guided Scheduling in LLM Serving |
| 2610.19292 | 2026-10-13 | A | Whose turn is it? Context-guided model routing for stateful agents |
| 2610.16890 | 2026-10-12 | A | FORGE: Procedural Weight Generation for Sparse MoE Inference |
| 2610.15324 | 2026-10-11 | A | TempoKV: Predictive KV Cache Quantization for Autoregressive Video Generation |
| 2610.15579 | 2026-10-11 | A | Approximation Algorithms for Dual-Memory Request Scheduling in Disaggregated LLM Inference |
| 2610.14688 | 2026-10-10 | A | Accelerating Cross-Model LLM Inference via Attention Map Reuse |
| 2610.13060 | 2026-10-09 | A | KV-Repurpose: A Testbed for Evaluating Non-Prefix KV-Cache Reuse |
| 2610.05833 | 2026-10-05 | A | Request Order Matters: Cache-History Sensitivity in Selective KV-Cache Reuse for Rolling Agents |
| 2612.22988 | 2026-10-04 | A | Episod: KV-Cache Affinity Routing for Distributed Multi-Turn LLM Serving |
| 2610.02815 | 2026-10-02 | A | iS-KV: Online Low-Rank KV Cache Compression via Block-Incremental SVD |
| 2609.39329 | 2026-09-30 | A | PatchKV: Weight-Space Compensation of KV Cache |
| 2609.39131 | 2026-09-30 | A | Characterizing High Bandwidth Flash for LLM Serving |
| 2609.38981 | 2026-09-30 | A | Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference |
| 2609.34060 | 2026-09-28 | A | KVCMAS: Efficient KV cache Correction for Shared Context in Multi-Agent Systems |
| 2609.34380 | 2026-09-28 | A | DPS: Dual-Mode Precision LLM Serving with Semi-Unified Memory |
| 2609.34117 | 2026-09-28 | A | SlimWise: Decoupling Expert Pruning Across Prefill and Decode for Efficient MoE Serving |
| 2609.34612 | 2026-09-28 | A | SPIMOE: Exploiting Hybrid Sparsity for Reasoning MoE Inference on Heterogeneous PIM Architectures |
| 2609.33477 | 2026-09-27 | A | Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs |
| 2609.33503 | 2026-09-27 | A | RelaxKV: Recomputation Guided by the Query with Sparse Context Attention for Efficient KV Cache Reuse |
| 2609.33812 | 2026-09-27 | A | Identical Runs, Different Results: Benchmarking AI Coding Agents on Open-Weight Models |
| 2609.32831 | 2026-09-26 | A | UniCache: Task- and Type-Aware KV Cache Compression for Unified Multimodal Models |
| 2609.32278 | 2026-09-26 | A | RR-Evict: Fine-Grained Prefix Cache Eviction beyond LRU for Agentic LLM Serving |
| 2609.32999 | 2026-09-26 | A | Tessera: Demand-Driven KV Cache Management for Retrieval-Augmented LLM Serving |
| 2609.32283 | 2026-09-26 | A | AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking |
| 2609.31415 | 2026-09-25 | A | Evaluating the accuracy of KV cache reuse techniques |
| 2609.31568 | 2026-09-25 | A | DeepEdu-F: A Framework for Efficient and Scalable Agentic LLMs in Vietnamese Education |
| 2609.30854 | 2026-09-25 | A | The KV Cache Is the New Memory Wall |
| 2609.28870 | 2026-09-24 | A | When Fancy Eviction Fails: Rethinking Cache Replacement For LLM Prefix Reuse |
| 2609.30017 | 2026-09-24 | A | Canopy: Exploiting Piecewise Smooth Tree Priors for Multi-Fidelity Bandits |
| 2609.29160 | 2026-09-24 | A | Cross-Model Autoscaling for Shared LLM Serving |
| 2609.28919 | 2026-09-24 | A | Harness Tokenomics: A Router for the Enterprise Agentic Control Plane |
| 2609.27746 | 2026-09-23 | A | The KV Cache Working Set: Online Capacity Planning for LLM Inference Systems |
| 2609.26425 | 2026-09-22 | A | QuantWM: Temporally Consistent 2-Bit KV Cache Quantization for Video World Models |
| 2609.25845 | 2026-09-22 | A | Visual Jev: Accurate and Efficient Decisions from Shared Visual Context |
| 2609.26763 | 2026-09-22 | A | SARA: SLO-Aware Resource Allocation for Disaggregated Agentic LLM Services |
| 2609.24639 | 2026-09-21 | A | Analytical Power-Aware Provisioning for Prefill-Decode Disaggregated AI Inference |
| 2609.26828 | 2026-09-20 | F | Bridging LLM Serving and CXL-SSDs with Chunk-Aware KV Cache Management |
| 2609.23790 | 2026-09-20 | A | Total Cost of Agency: Exact Attribution of Memory Injection Cost in Multi-Agent LLM Workflows |
| 2609.19657 | 2026-09-17 | A | PrefixBench-H100: Characterizing Prefix Reuse and Time-to-First-Token in H100 LLM Serving |
| 2609.16617 | 2026-09-15 | A | Divergence Timing and Cumulative Disagreement under KV-Cache Eviction |
| 2609.17193 | 2026-09-15 | A | End-to-End Latency-Minimizing and Load-Balanced Request Scheduling for Edge LLM Inference in Agentic AI Services |
| 2609.16161 | 2026-09-14 | A | LLM Inference in a Flash! |
| 2609.16206 | 2026-09-14 | A | Calibrate, Then Route: A Measured Study of Learned Request Routing for Disaggregated LLM Serving |
| 2609.11582 | 2026-09-10 | A | OmniKVQuant: KV Cache Quantization for Omni-LLMs |
| 2609.11744 | 2026-09-10 | A | Building py-kvcache: A Performance Characterization of External KV Caching for vLLM with NVMe SSDs |
| 2609.11392 | 2026-09-10 | A | PATTON: Enabling Commodity PIM for Production LLM Serving |
| 2609.10790 | 2026-09-09 | A | Composable CXL Memory as a Kubernetes-Native Shared Memory for LLM Serving |
| 2609.07175 | 2026-09-07 | A | Enabling High-Bandwidth Flash for Generative Recommendation Serving with Write-Aware KV Cache Policy |
| 2609.07966 | 2026-09-07 | A | MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference |
| 2609.06940 | 2026-09-07 | A | Unified AI Gateway: A Framework for Joint Model Routing and KV Cache Management |
| 2609.05707 | 2026-09-04 | A | Intra-Prompt Parallel Decoding for Common-Context Question Answering |
| 2609.04748 | 2026-09-04 | A | Same Request, Different Answer: Quantization Amplifies Cache-Induced Divergence in LLM Serving |
| 2609.03235 | 2026-09-03 | A | SGD-KV: Summarization Guided KV Cache Compression |
| 2609.03494 | 2026-09-03 | A | GrowPage: On-Demand KV Budgeting for Efficient LLM Reasoning Serving |
| 2609.02027 | 2026-09-02 | A | Improving Hit Ratios in LLM Serving: From Descriptive Characterization to Prescriptive Optimization |
| 2609.00891 | 2026-09-01 | A | CacheBridge: Efficient Cross-Model KV Transfer for Multi-Model LLM Serving |
| 2609.00749 | 2026-09-01 | A | ContextPipe: Database-Inspired Context Assembly for Long-Horizon Agents |
| 2608.30310 | 2026-08-31 | A | Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs |
| 2609.29621 | 2026-08-28 | A | AgenticCADedit: A Stateful, Tool-Mediated Agentic Approach to Multimodal 3D CAD Editing |
| 2608.26523 | 2026-08-27 | A | VPP: Virtual Pipeline Parallelism for Efficient Chunked Prefill in Long-Context LLM Inference |
| 2612.15521 | 2026-08-25 | A | ServiceDebt:Request-Shape-Aware Routing for Prefix-Cached Distributed LLM Serving |
| 2608.23992 | 2026-08-25 | A | Hybrid Semantic Tool Discovery for Enterprise MCP Gateway: Architecture and Implementation |
| 2608.23834 | 2026-08-24 | A | Minima-KV: Retention-Preserving KV Cache Compression with Mixed-Format Paged Attention |
| 2608.22708 | 2026-08-24 | A | CacheRouter: A Dual-Path Tool Routing Architecture with Cache-Preserving Main-Model Isolation for Long-Tail Tool Discovery |
| 2608.23658 | 2026-08-24 | A | Elastic KV Cache for LLM Serving:A Working Reclamation Mechanism, and Why Chunked Prefill Already Closes the Gap |
| 2608.21719 | 2026-08-22 | A | PowerSlider: Exploiting Phase Asymmetry for LLM Serving under Demand Response |
| 2608.19677 | 2026-08-20 | A | CacheRoute: Planned Prefix-Affinity Routing for Large-Scale LLM Serving |
| 2608.19662 | 2026-08-20 | A | ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents |
| 2608.19758 | 2026-08-20 | A | FlashPrefill V2: Block-Sparse Prefill Attention for Long-Context LLM Serving |
| 2608.19920 | 2026-08-20 | A | Learning how to Forget: Fine-tuning for Long-Context Sparse Attention |
| 2608.17485 | 2026-08-18 | A | KeyPooling: Measuring Where LLM API Relay Paths Collapse Prompt Cache Isolation |
| 2608.14333 | 2026-08-14 | A | Beyond Capacity: Scalable MoE LLM Inference via High-Bandwidth Flash with Direct GPU and HBM Paths |
| 2608.13127 | 2026-08-13 | A | Potential Applications of HBF in LLM Serving Systems |
| 2608.11745 | 2026-08-12 | A | LiveAnimate: Stable Long-Form Streaming Human Animation in Real-Time |
| 2610.28637 | 2026-08-10 | A | To Keep or Not to Keep: Learning KV Cache Retention in Disaggregated LLM Serving Systems |
| 2608.05483 | 2026-08-06 | A | PLoRA: An NDP-Enhanced Pooled-Memory System for Cost-Efficient Multi-LoRA Serving |
| 2608.06557 | 2026-08-06 | A | Cascade: Exploiting SLO-Aware latency budget for fair and high goodput LLM inference serving |
| 2608.04265 | 2026-08-04 | A | Strategic Evaluation of Planning Strategies for LLM Agents in Cyber-Physical Systems |
| 2608.03555 | 2026-08-04 | A | Heterogeneous LLM Serving with General-Purpose Processing-Near-Memory for Retrieval-Based Sparse Attention |
| 2608.01657 | 2026-08-03 | A | Preserving Admission Responsibility in Multi-Tenant Large Language Model Prefix Caches |
| 2608.01655 | 2026-08-03 | A | PrefixPlace: Provable Prefix Key-Value Placement for Large Language Model Serving under Heterogeneous Compute and Transfer Costs |
| 2608.01526 | 2026-08-02 | A | An Internet for the KV Cache: Rethinking Classical Infrastructure Boundaries in the LLM Inference Age |
| 2608.01126 | 2026-08-02 | A | Spatial Prefix Caching for Wireless Edge LLM Inference: A Stochastic-Geometry and Queueing Framework |
| 2608.00423 | 2026-08-01 | A | Diagnose Before You Compress: Prediction-Independent Bottleneck Witness Refinement for LLM Serving Traces |
| 2608.12385 | 2026-07-31 | A | Decode-Branch Transformers: Decoupling the Primary Prefill Path from Additional Decode Computation |
| 2607.28069 | 2026-07-30 | A | SemPIC: Learning Semantic Position-Independent KV Caches |
| 2607.23815 | 2026-07-26 | A | Kalypso: Relational LLM Serving |
| 2607.16892 | 2026-07-18 | A | Robust KV Cache Management for LLM Serving under Output Token Length Uncertainty |
| 2609.13161 | 2026-07-18 | A | PDD: Unleashing Economical and Flexible Heterogeneous LLM Inference via Cross-Datacenter Prefill-Decode Disaggregation |
| 2607.15516 | 2026-07-17 | A | Cache-Aware Prompt Compression:A Two-Tier Cost Model for LLM API Caching |
| 2607.11211 | 2026-07-13 | A | FastTPS: An Optimized Method for LLM Token Phase for AI accelerators |
| 2607.13080 | 2026-07-13 | A | Inference Economics of Enterprise Coding Agents: A Case Study of Cloud vs. On-Premise LLMs |
| 2607.09172 | 2026-07-10 | A | Attention to Detail: Evaluating Energy, Performance, and Accuracy Trade-offs Across vLLM Configurations |
| 2607.06906 | 2026-07-08 | A | The Harness Effect: How Orchestration Design Sets the Token Economics of Enterprise Agentic AI |
| 2607.04206 | 2026-07-05 | A | Sangam: Efficiently Serving Diffusion LLMs with the AR Stack |
| 2607.03948 | 2026-07-04 | A | Online Linear Programming for Multi-Objective Routing in LLM Serving |
| 2607.01617 | 2026-07-02 | A | 3DLS: A 3D Logic-Stacked Architecture for Disaggregated LLM Serving |
| 2607.02043 | 2026-07-02 | A | Towards Load-Aware Prefill Deflection for Disaggregated LLM Serving |
| 2607.01792 | 2026-07-02 | A | PARTREP: Learning What to Repeat for Decoder-only LLMs |
| 2607.01520 | 2026-07-01 | A | The risk of KV cache compression |
| 2607.00760 | 2026-07-01 | A | MosaicKV: Serving Long-Context LLMs with Dynamic Two-D KV Cache Sparsity |
| 2607.00466 | 2026-07-01 | A | ELDR: Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving |
| 2607.01299 | 2026-07-01 | A | HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving |
| 2606.29986 | 2026-06-29 | A | HBM Is Not All You Need: Efficient Disaggregated LLM Serving across Memory-heterogeneous Accelerators |
| 2606.28565 | 2026-06-26 | A | KernelSight-LM: A Kernel-Level LLM Inference Simulator |
| 2607.22648 | 2026-06-25 | A | PTStore (Prefix Tensor Store): Distributed Prefix Caching and Replication for High Throughput Inference Serving |
| 2606.24506 | 2026-06-23 | A | CrossPool: Efficient Multi-LLM Serving for Cold MoE Models through KV-Cache and Weight Disaggregation |
| 2606.23521 | 2026-06-22 | A | Concordia: JIT-Compiled Persistent-Kernel Checkpointing for Fault-Tolerant LLM Inference |
| 2606.21842 | 2026-06-20 | A | Agent-Assisted Side-Channel Attacks on Non-Prefix KV Cache in RAG |
| 2606.19667 | 2026-06-18 | A | CacheWeaver: Cache-Aware Evidence Ordering for Efficient Grounded RAG Inference |
| 2606.17787 | 2026-06-16 | A | LUMEN: Coordinated Failure Recovery for Distributed LLM Serving |
| 2606.16332 | 2026-06-15 | A | SMEPilot: Characterizing and Optimizing LLM Inference with Scalable Matrix Extensions |
| 2606.17016 | 2026-06-15 | A | TokenPilot: Cache-Efficient Context Management for LLM Agents |
| 2606.17107 | 2026-06-14 | A | Models Take Notes at Prefill: KV Cache Can Be Editable and Composable |
| 2606.17081 | 2026-06-11 | A | The Price of Anarchy in Disaggregated Inference |
| 2606.13361 | 2026-06-11 | A | Can I Buy Your KV Cache? |
| 2606.13126 | 2026-06-11 | A | MiniPIC: Flexible Position-Independent Caching in <100LOC |
| 2608.14575 | 2026-06-10 | A | HW-Router: Hardware-Aware Routing for Scalable Multi-LLM Serving |
| 2607.22586 | 2026-06-09 | A | MM-ShiftKV: Decode-Aware Prefill-Stage KV Selection for Multimodal Large Language Models |
| 2606.09937 | 2026-06-07 | A | RKSC: Reasoning-Aware KV Cache Sharing and Confident Early Exit for Multi-Step LLM Inference |
| 2606.08635 | 2026-06-07 | A | SpectrumKV: Per-Token Mixed-Precision KV Cache Transfer for Prefill-Decode Disaggregated LLM Serving |
| 2606.07248 | 2026-06-05 | A | Clairvoyant: Predictive Shortest-Job-First Admission for Serial LLM Inference |
| 2606.07665 | 2026-06-04 | A | AgentCompile: An LLM-Guided Compiler for Direct CUDA Inference |
| 2606.06256 | 2026-06-04 | A | RedKnot: Efficient Long-Context LLM Serving with Head-Aware KV Reuse and SegPagedAttention |
| 2606.06302 | 2026-06-04 | A | Tangram: Unlocking Non-Uniform KV Cache Compression for Efficient Multi-turn LLM Serving |
| 2606.04415 | 2026-06-03 | A | FlexNPU: Transparent NPU Virtualization for Dynamic LLM Prefill-Decode Co-location |
| 2606.03928 | 2026-06-02 | A | Value-Aware Stochastic KV Cache Eviction for Reasoning Models |
| 2606.03910 | 2026-06-02 | A | NetKV: Network-Aware Decode Instance Selection for Disaggregated LLM Inference |
| 2606.01839 | 2026-06-01 | A | Observation, Not Prediction: Conversation-Level Disaggregated Scheduling for Agentic Serving |
| 2606.01927 | 2026-06-01 | A | Scaling LLM Inference Beyond Amdahl`s Limits via Eliminating Non-Scalable Overheads |
| 2606.01065 | 2026-05-31 | A | Leyline: KV Cache Directives for Agentic Inference |
| 2605.30574 | 2026-05-28 | A | Probing the Prompt KV Cache: Where It Becomes Dispensable |
| 2605.30613 | 2026-05-28 | A | CacheProbe: Auditing Prompt Cache Isolation in Gateway APIs |
| 2605.28058 | 2026-05-27 | A | Prompting Is All You Need: Multi-view Prompting Large Language Models for Aspect-Based Sentiment Analysis |
| 2606.07571 | 2026-05-26 | A | Enabling KV Caching of Shared Prefix for Diffusion Language Models |
| 2605.25247 | 2026-05-24 | A | Kavier: Exploring Performance, Sustainability, and Efficiency of LLM Ecosystems under Inference through Cache-Aware Discrete-Event Simulation |
| 2605.24785 | 2026-05-24 | A | PANDO: Efficient Multimodal AI Agents via Online Skill Distillation |
| 2608.21362 | 2026-05-21 | A | KVBoost: Chunk-Level Key-Value Cache Reuse with Deviation-Guided Recomputation for Efficient Large Language Model Inference |
| 2607.20469 | 2026-05-21 | A | DecodeShare: Tracing the Shared Subspace of LLM Decode-Time Decisions |
| 2605.18739 | 2026-05-18 | A | LongLive-2.0: An NVFP4 Parallel Infrastructure for Long Video Generation |
| 2605.22850 | 2026-05-16 | A | ObjectCache: Layerwise Object-Storage Retrieval for KV Cache Reuse |
| 2605.16839 | 2026-05-16 | A | CompactAttention: Accelerating Chunked Prefill with Block-Union KV Selection |
| 2605.16479 | 2026-05-15 | A | Policy-Grounded Dynamic Facet Suggestions for Job Search |
| 2605.16637 | 2026-05-15 | A | HexAGenT: Efficient Agentic LLM Serving via Workflow- and Heterogeneity-Aware Scheduling |
| 2605.13784 | 2026-05-13 | A | Attention Once Is All You Need: Efficient Streaming Inference with Stateful Transformers |
| 2605.13734 | 2026-05-13 | A | KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving |
| 2605.18825 | 2026-05-12 | A | Not All Tokens Are Worth Caching: Learning Semantic-Aware Eviction for LLM Prefix Caches |
| 2605.11999 | 2026-05-12 | A | The Illusion of Power Capping in LLM Decode: A Phase-Aware Energy Characterisation Across Attention Architectures |
| 2605.09100 | 2026-05-09 | A | GRC: Unifying Reasoning-Driven Generation, Retrieval and Compression |
| 2605.07234 | 2026-05-08 | A | Reformulating KV Cache Eviction Problem for Long-Context LLM Inference |
| 2605.07443 | 2026-05-08 | A | RcLLM: Accelerating Generative Recommendation via Beyond-Prefix KV Caching |
| 2605.08478 | 2026-05-08 | A | When Independent Sampling Outperforms Agentic Reasoning |
| 2606.17059 | 2026-05-07 | A | Towards Distributed Inference of LLMs on a P2P Network |
| 2605.06105 | 2026-05-07 | A | Shallow Prefill, Deep Decoding: Efficient Long-Context Inference via Layer-Asymmetric KV Visibility |
| 2605.06225 | 2026-05-07 | A | Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs |
| 2605.03375 | 2026-05-05 | A | Tutti: Making SSD-Backed KV Cache Practical for Long-Context LLM Serving |
| 2605.02262 | 2026-05-04 | A | WindowQuant: Mixed-Precision KV Cache Quantization based on Window-Level Similarity for VLMs Inference Optimization |
| 2605.01708 | 2026-05-03 | A | SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving |
| 2605.01644 | 2026-05-02 | A | Toward a Principled Framework for Agent Safety Measurement |
| 2605.01280 | 2026-05-02 | A | Position: LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristics |
| 2605.00789 | 2026-05-01 | A | Make Your LVLM KV Cache More Lightweight |
| 2605.08134 | 2026-05-01 | A | DARE: Diffusion Language Model Activation Reuse for Efficient Inference |
| 2605.00528 | 2026-05-01 | A | SAGA: Workflow-Atomic Scheduling for AI Agent Inference on GPU Clusters |
| 2605.00616 | 2026-05-01 | A | LLM-Emu: Native Runtime Emulation of LLM Inference via Profile-Driven Sampling |
| 2604.26180 | 2026-04-28 | A | Evergreen: Efficient Claim Verification for Semantic Aggregates |
| 2604.24971 | 2026-04-27 | A | PolyKV: A Shared Asymmetrically-Compressed KV Cache Pool for Multi-Agent LLM Inference |
| 2604.18396 | 2026-04-20 | A | River-LLM: Large Language Model Seamless Exit Based on KV Share |
| 2604.17249 | 2026-04-19 | A | Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems |
| 2607.28633 | 2026-04-19 | A | Topology-Aware Data Movement for Disaggregated GPU Inference |
| 2604.17627 | 2026-04-19 | A | SLO-Guard: Crash-Aware, Budget-Consistent Autotuning for SLO-Constrained LLM Serving |
| 2605.05219 | 2026-04-17 | A | Sparse Prefix Caching for Hybrid and Recurrent LLM Serving |
| 2604.15464 | 2026-04-16 | A | Ragged Paged Attention: A High-Performance and Flexible LLM Inference Kernel for TPU |
| 2604.15039 | 2026-04-16 | A | Prefill-as-a-Service: KVCache of Next-Generation Models Could Go Cross-Datacenter |
| 2605.04075 | 2026-04-14 | A | RetentiveKV: State-Space Memory for Uncertainty-Aware Multimodal KV Cache Eviction |
| 2604.12301 | 2026-04-14 | A | Local-Splitter: A Measurement Study of Seven Tactics for Reducing Cloud LLM Token Usage on Coding-Agent Workloads |
| 2604.10539 | 2026-04-12 | A | IceCache: Memory-efficient KV-cache Management for Long-Sequence LLMs |
| 2604.10235 | 2026-04-11 | A | CodeComp: Structural KV Cache Compression for Agentic Coding |
| 2604.08075 | 2026-04-09 | A | Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving |
| 2604.07609 | 2026-04-08 | A | Blink: CPU-Free LLM Inference by Delegating the Serving Stack to GPU and SmartNIC |
| 2604.03143 | 2026-04-03 | A | TokenDance: Scaling Multi-Agent LLM Serving via Collective KV Cache Sharing |
| 2603.28372 | 2026-03-30 | A | Fairness Scheduling for Coded Caching in Multi-AP Wireless Local Area Networks |
| 2603.28018 | 2026-03-30 | A | Low-Latency Edge LLM Handover via Joint KV Cache Transfer and Token Prefill |
| 2605.00831 | 2026-03-26 | A | GhostServe: A Lightweight Checkpointing System in the Shadow for Fault-Tolerant LLM Serving |
| 2603.21576 | 2026-03-23 | A | PRISM: Breaking the O(n) Memory Wall in Long-Context LLM Inference via O(1) Photonic Block Selection |
| 2603.21257 | 2026-03-22 | A | CALVO: Improve Serving Efficiency for LLM Inferences with Intense Network Demands |
| 2603.20397 | 2026-03-20 | A | KV Cache Optimization Strategies for Scalable and Efficient LLM Inference |
| 2603.14371 | 2026-03-15 | A | OxyGen: Unified KV Cache Management for VLA Inference under Multi-Task Parallelism |
| 2604.09613 | 2026-03-13 | A | Token-Budget-Aware Pool Routing for Cost-Efficient LLM Inference |
| 2603.12707 | 2026-03-13 | A | Cost-Efficient Multimodal LLM Inference via Cross-Tier GPU Heterogeneity |
| 2603.10726 | 2026-03-11 | A | CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-Tenant LLM Serving Systems |
| 2603.04797 | 2026-03-05 | A | Hardware-Software Co-design for 3D-DRAM-based LLM Serving Accelerator |
| 2603.04814 | 2026-03-05 | A | Beyond the Context Window: A Cost-Performance Analysis of Fact-Based Memory vs. Long-Context LLMs for Persistent Agents |
| 2603.08743 | 2026-03-01 | A | Zipage: Maintain High Request Concurrency for LLM Reasoning through Compressed PagedAttention |
| 2603.13289 | 2026-02-28 | A | RelayCaching: Accelerating LLM Collaboration via Decoding KV Cache Reuse |
| 2603.10031 | 2026-02-27 | A | Architecture-Aware LLM Inference Optimization on AMD Instinct GPUs: A Comprehensive Benchmark and Deployment Study |
| 2602.22603 | 2026-02-26 | A | SideQuest: Model-Driven KV Cache Management for Long-Horizon Agentic Reasoning |
| 2602.22812 | 2026-02-26 | A | Accelerating Local LLMs on Resource-Constrained Edge Devices via Distributed Prompt Caching |
| 2602.22402 | 2026-02-25 | A | Contextual Memory Virtualisation: DAG-Based State Management and Structurally Lossless Trimming for LLM Agents |
| 2602.11470 | 2026-02-12 | A | Cachemir: Fully Homomorphic Encrypted Inference of Generative Large Language Model with KV Cache |
| 2602.11521 | 2026-02-12 | A | PAM: Processing Across Memory Hierarchy for Efficient KV-centric LLM Serving System |
| 2602.12029 | 2026-02-12 | A | PrefillShare: A Shared Prefill Module for KV Reuse in Multi-LLM Disaggregated Serving |
| 2602.09725 | 2026-02-10 | A | Efficient Remote KV Cache Reuse with GPU-native Video Codec |
| 2602.09323 | 2026-02-10 | A | LLM-CoOpt: A Co-Design and Optimization Framework for Efficient LLM Inference on Heterogeneous Platforms |
| 2603.03310 | 2026-02-08 | A | Entropic-Time Inference: Self-Organizing Large Language Model Decoding Beyond Attention |
| 2602.07878 | 2026-02-08 | A | Rethinking Latency Denial-of-Service: Attacking the LLM Serving Framework, Not the Model |
| 2602.06502 | 2026-02-06 | A | DualMap: Enabling Both Cache Affinity and Load Balancing for Distributed LLM Serving |
| 2601.21351 | 2026-01-29 | A | Analytical Provisioning for Attention-FFN Disaggregated LLM Serving under Stochastic Workloads |
| 2601.20309 | 2026-01-28 | A | SuperInfer: SLO-Aware Rotary Scheduling and Memory Management for LLM Inference on Superchips |
| 2601.19139 | 2026-01-27 | A | Native LLM and MLLM Inference at Scale on Apple Silicon |
| 2601.17917 | 2026-01-25 | A | Streaming-dLLM: Accelerating Diffusion LLMs via Suffix Pruning and Dynamic Decoding |
| 2601.17702 | 2026-01-25 | A | S$^3$-Attention:Attention-Aligned Endogenous Retrieval for Memory-Bounded Long-Context Inference |
| 2601.13631 | 2026-01-20 | A | ContiguousKV: Accelerating LLM Prefill with Granularity-Aligned KV Cache Management |
| 2601.11822 | 2026-01-16 | A | RAPID-Serve: Resource-efficient and Accelerated P/D Intra-GPU Disaggregation |
| 2601.07891 | 2026-01-12 | A | KVzap: Fast, Adaptive, and Faithful KV Cache Pruning |
| 2601.06007 | 2026-01-09 | A | Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks |
| 2601.04719 | 2026-01-08 | A | GPU-Accelerated INT8 Quantization for KV Cache Compression in Large Language Models |
| 2601.11590 | 2026-01-05 | A | EPD-Serve: A Flexible Multimodal EPD Disaggregation Inference Serving System On Ascend |
| 2601.02569 | 2026-01-05 | A | LoRA-Drop: Temporal LoRA Decoding for Efficient LLM Inference |
| 2601.10729 | 2026-01-05 | A | OrbitFlow: SLO-Aware Long-Context LLM Serving with Fine-Grained KV Cache Reconfiguration |
| 2512.21487 | 2025-12-25 | A | Efficient MoE Inference with Fine-Grained Scheduling of Disaggregated Expert Parallelism |
| 2512.18194 | 2025-12-20 | A | TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack-Scale |
| 2512.16650 | 2025-12-18 | A | Prefix Probing: Lightweight Harmful Content Detection for Large Language Models |
| 2512.14946 | 2025-12-16 | A | EVICPRESS: Joint KV-Cache Compression and Eviction for Efficient LLM Serving |
| 2512.12284 | 2025-12-13 | A | V-Rex: Real-Time Streaming Video LLM Acceleration via Dynamic KV Cache Retrieval |
| 2512.11550 | 2025-12-12 | A | PD-Swap: Prefill-Decode Logic Swapping for End-to-End LLM Inference on Edge FPGAs via Dynamic Partial Reconfiguration |
| 2512.09472 | 2025-12-10 | A | WarmServe: Enabling One-for-Many GPU Prewarming for Multi-LLM Serving |
| 2512.17917 | 2025-12-01 | A | KVReviver: Reversible KV Cache Compression with Sketch-Based Token Reconstruction |
| 2512.01953 | 2025-12-01 | A | KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference |
| 2512.00504 | 2025-11-29 | A | G-KV: Decoding-Time KV Cache Eviction with Global Attention |
| 2511.22481 | 2025-11-27 | A | OmniInfer: System-Wide Acceleration Techniques for Optimizing LLM Serving Throughput and Latency |
| 2511.16138 | 2025-11-20 | A | On 10x Better Scalability: KV Stores Scale Up KV Cache |
| 2511.16046 | 2025-11-20 | A | Train Short, Infer Long: Speech-LLM Enables Zero-Shot Streamable Joint ASR and Diarization on Long Audio |
| 2601.08833 | 2025-11-14 | A | Revisiting Disaggregated Large Language Model Serving for Performance and Energy Implications |
| 2511.07278 | 2025-11-10 | A | StreamKV: Streaming Video Question-Answering with Segment-based KV Cache Retrieval and Compression |
| 2511.06838 | 2025-11-10 | A | P3-LLM: An Integrated NPU-PIM Accelerator for Edge LLM Inference Using Hybrid Numerical Formats |
| 2511.04791 | 2025-11-06 | A | DuetServe: Harmonizing Prefill and Decode for LLM Serving via Adaptive GPU Multiplexing |
| 2511.03830 | 2025-11-05 | A | Divide, Cache, Conquer: Dichotomic Prompting for Efficient Multi-Label LLM-Based Classification |
| 2511.03092 | 2025-11-05 | A | SnapStream: Efficient Long Sequence Decoding on Dataflow Accelerators |
| 2510.26486 | 2025-10-30 | A | LINK-KG: LLM-Driven Coreference-Resolved Knowledge Graphs for Human Smuggling Networks |
| 2510.25600 | 2025-10-29 | A | PureKV: Plug-and-Play KV Cache Optimization with Spatial-Temporal Sparse Attention for Vision-Language Large Models |
| 2510.16040 | 2025-10-16 | A | Kelle: Co-design KV Caching and eDRAM for Efficient LLM Serving in Edge Computing |
| 2510.15152 | 2025-10-16 | A | Tail-Optimized Caching for LLM Inference |
| 2510.13223 | 2025-10-15 | A | BanaServe: Unified KV Cache and Dynamic Module Migration for Balancing Disaggregated LLM Serving in AI Infrastructure |
| 2511.05502 | 2025-10-09 | A | Production-Grade Local LLM Inference on Apple Silicon: A Comparative Study of MLX, MLC-LLM, Ollama, llama.cpp, and PyTorch MPS |
| 2510.09665 | 2025-10-08 | A | LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference |
| 2511.11581 | 2025-10-07 | A | The Anatomy of a Triton Attention Kernel |
| 2510.00231 | 2025-09-30 | A | The Pitfalls of KV Cache Compression |
| 2509.24626 | 2025-09-29 | A | SparseServe: Unlocking Parallelism for Dynamic Sparse Attention in Long-Context LLM Serving |
| 2509.24832 | 2025-09-29 | A | SemShareKV: Efficient KVCache Sharing for Semantically Similar Prompts via Token-Level LSH Matching |
| 2509.16857 | 2025-09-21 | A | ShadowServe: Interference-Free KV Cache Fetching for Distributed Prefix Caching |
| 2509.16495 | 2025-09-20 | A | Shift Parallelism: Low-Latency, High-Throughput LLM Inference for Dynamic Workloads |
| 2509.08315 | 2025-09-10 | A | EvolKV: Evolutionary KV Cache Compression for LLM Inference |
| 2509.06261 | 2025-09-08 | A | JigSLO: Solving the Resource Puzzle for Efficient Multi-LLM Serving |
| 2509.03377 | 2025-09-03 | A | TRACE: Unlocking Effective CXL Bandwidth via Lossless Compression and Precision Scaling |
| 2509.00105 | 2025-08-28 | A | AdaptCache: KV Cache Native Storage Hierarchy for Low-Delay and High-Quality Language Model Serving |
| 2508.18736 | 2025-08-26 | A | Rethinking Caching for LLM Serving Systems: Beyond Traditional Heuristics |
| 2508.17219 | 2025-08-24 | A | TokenLake: A Unified Segment-level Prefix Cache Pool for Fine-grained Elastic Long-Context LLM Serving |
| 2508.16134 | 2025-08-22 | A | CommonKV: Compressing KV Cache with Cross-layer Parameter Sharing |
| 2508.15881 | 2025-08-21 | A | TPLA: Tensor Parallel Latent Attention for Efficient Disaggregated Prefill and Decode Inference |
| 2508.14148 | 2025-08-19 | A | DPad: Efficient Diffusion Language Models with Suffix Dropout |
| 2508.13231 | 2025-08-17 | A | Accelerating LLM Inference via Dynamic KV Cache Placement in Heterogeneous Memory System |
| 2508.06133 | 2025-08-08 | A | LLM Serving Optimization with Variable Prefill and Decode Lengths |
| 2508.11661 | 2025-08-06 | A | Sparse Attention across Multiple-context KV Cache |
| 2508.03611 | 2025-08-05 | A | Astrolabe: Balancing Load in LLM Serving with Randomized Prediction-Guided Scheduling |
| 2507.21433 | 2025-07-29 | A | ReasonCache: Accelerating Large Reasoning Model Serving through KV Cache Sharing |
| 2508.00904 | 2025-07-29 | A | Forecasting LLM Inference Performance via Hardware-Agnostic Analytical Modeling |
| 2507.20984 | 2025-07-28 | A | SmallThinker: A Family of Efficient Large Language Models Natively Trained for Local Deployment |
| 2507.19823 | 2025-07-26 | A | HCAttention: Extreme KV Cache Compression via Heterogeneous Attention Computing for LLMs |
| 2507.20030 | 2025-07-26 | A | FAEDKV: Infinite-Window Fourier Transform for Unbiased KV Cache Compression |
| 2507.11507 | 2025-07-15 | A | Oneiros: KV Cache Optimization through Parameter Remapping for Multi-tenant LLM Serving |
| 2507.10069 | 2025-07-14 | A | ElasticMM: Efficient Multimodal LLMs Serving with Elastic Multimodal Parallelism |
| 2507.08523 | 2025-07-11 | A | InferLog: Accelerating LLM Inference for Online Log Parsing via ICL-oriented Prefix Caching |
| 2507.07400 | 2025-07-10 | A | KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows |
| 2507.06517 | 2025-07-09 | A | SpindleKV: A Novel KV Cache Reduction Method Balancing Both Shallow and Deep Layers |
| 2506.18879 | 2025-06-23 | A | CommVQ: Commutative Vector Quantization for KV Cache Compression |
| 2506.15155 | 2025-06-18 | A | eLLM: Elastic Memory Management Framework for Efficient LLM Serving |
| 2506.11418 | 2025-06-13 | A | CentroidKV: Efficient Long-Context LLM Inference via KV Cache Clustering |
| 2506.11498 | 2025-06-13 | A | Lag-Relative Sparse Attention In Long Context Training |
| 2506.07311 | 2025-06-08 | A | Paged Attention Meets FlexAttention: Unlocking Long-Context Efficiency in Deployed Inference |
| 2506.04642 | 2025-06-05 | A | TaDA: Training-free recipe for Decoding with Adaptive KV Cache Compression and Mean-centering |
| 2505.24133 | 2025-05-30 | A | R-KV: Redundancy-aware KV Cache Compression for Reasoning Models |
| 2506.02006 | 2025-05-24 | A | MorphServe: Efficient and Workload-Aware LLM Serving via Runtime Quantized Layer Swapping and KV Cache Resizing |
| 2505.16210 | 2025-05-22 | A | NQKV: A KV Cache Quantization Scheme Based on Normal Distribution Characteristics |
| 2506.06295 | 2025-05-17 | A | dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching |
| 2505.05772 | 2025-05-09 | A | Sparse Attention Remapping with Clustering for Efficient LLM Decoding on PIM |
| 2504.19867 | 2025-04-28 | A | semi-PD: Towards Efficient LLM Serving via Phase-Wise Disaggregated Computation and Unified Storage |
| 2504.14775 | 2025-04-21 | A | gLLM: Global Balanced Pipeline Parallelism System for Distributed LLM Serving with Token Throttling |
| 2504.12526 | 2025-04-16 | A | MOM: Memory-Efficient Offloaded Mini-Sequence Inference for Long Context Language Models |
| 2504.09936 | 2025-04-14 | A | KeepKV: Achieving Periodic Lossless KV Cache Compression for Efficient LLM Inference |
| 2504.09775 | 2025-04-14 | A | MIST: A Co-Design Framework for Heterogeneous, Multi-Stage LLM Inference |
| 2504.09590 | 2025-04-13 | A | Efficient LLM Serving on Hybrid Real-time and Best-effort Requests |
| 2504.06319 | 2025-04-08 | A | Accelerating LLM Inference Throughput via Asynchronous KV Cache Prefetching |
| 2504.03775 | 2025-04-03 | A | FlowKV: A Disaggregated Inference Framework with Low-Latency KV Cache Transfer and Load-Aware Scheduling |
| 2503.24358 | 2025-03-31 | A | SQuat: Subspace-orthogonal KV Cache Quantization |
| 2503.18869 | 2025-03-24 | A | Reimagining Memory Access for LLM Inference: Compression-Aware Memory Controller Design |
| 2503.17922 | 2025-03-23 | A | WindowKV: Task-Adaptive Group-Wise KV Cache Window Selection for Efficient LLM Inference |
| 2503.16257 | 2025-03-20 | A | Plug-and-Play 1.x-Bit KV Cache Quantization for Video Large Language Models |
| 2503.14647 | 2025-03-18 | A | Towards More Economical Context-Augmented LLM Generation by Reusing Stored KV Cache |
| 2503.16525 | 2025-03-17 | A | KVShare: An LLM Service System with Efficient and Effective Multi-Tenant KV Cache Reuse |
| 2502.17599 | 2025-02-24 | A | MEDA: Dynamic KV Cache Allocation for Efficient Multimodal Long-Context Inference |
| 2502.16002 | 2025-02-21 | A | KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse |
| 2502.15804 | 2025-02-19 | A | FairKV: Balancing Per-Head KV Cache for Fast Multi-GPU Inference |
| 2502.14051 | 2025-02-19 | A | RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression |
| 2502.07776 | 2025-02-11 | A | Auditing Prompt Caching in Language Model APIs |
| 2502.04077 | 2025-02-06 | A | AttentionPredictor: Temporal Patterns Matter for KV Cache Compression |
| 2502.03771 | 2025-02-06 | A | vCache: Verified Semantic Prompt Caching |
| 2502.15734 | 2025-02-05 | A | Cache-Craft: Managing Chunk-Caches for Efficient Retrieval-Augmented Generation |
| 2502.01068 | 2025-02-03 | A | FastKV: Decoupling of Context Reduction and KV Cache Compression for Prefill-Decoding Acceleration |
| 2501.14312 | 2025-01-24 | A | Locality-aware Fair Scheduling in LLM Serving |
| 2501.11779 | 2025-01-20 | A | Glinthawk: A Two-Tiered Architecture for Offline LLM Inference |
| 2501.06807 | 2025-01-12 | A | MPCache: MPC-Friendly KV Cache Eviction for Efficient Private LLM Inference |
| 2412.19442 | 2024-12-27 | A | A Survey on Large Language Model Acceleration based on KV Cache Management |
| 2501.05460 | 2024-12-25 | A | Efficiently Serving Large Multimodal Models Using EPD Disaggregation |
| 2412.14838 | 2024-12-19 | A | DynamicKV: Task-Aware Adaptive KV Cache Compression for Long Context LLMs |
| 2412.10319 | 2024-12-13 | A | SCBench: A KV Cache-Centric Analysis of Long-Context Methods |
| 2501.14743 | 2024-12-13 | A | KVDirect: Distributed Disaggregated LLM Inference |
| 2412.08585 | 2024-12-11 | A | TurboAttention: Efficient Attention Approximation For High Throughputs LLMs |
| 2412.05896 | 2024-12-08 | A | XKV: Personalized KV Cache Memory Reduction for Long-Context LLM Inference |
| 2412.05693 | 2024-12-07 | A | Batch-Max: Higher LLM Throughput using Larger Batch Sizes and KV Cache Compression |
| 2412.02252 | 2024-12-03 | A | Compressing KV Cache for Long-Context LLM Inference with Inter-Layer Attention Similarity |
| 2411.19379 | 2024-11-28 | A | Marconi: Prefix Caching for the Era of Hybrid LLMs |
| 2411.18077 | 2024-11-27 | A | MiniKV: Pushing the Limits of LLM Inference via 2-Bit Layer-Discriminative KV Cache |
| 2411.17089 | 2024-11-26 | A | KVPR: Efficient LLM Inference with I/O-Aware KV Cache Partial Recomputation |
| 2410.23317 | 2024-10-29 | A | VL-Cache: Sparsity and Modality-Aware KV Cache Compression for Vision-Language Model Inference Acceleration |
| 2410.18517 | 2024-10-24 | A | KVSharer: Efficient Inference via Layer-Wise Dissimilar KV Cache Sharing |
| 2410.16179 | 2024-10-21 | A | MagicPIG: LSH Sampling for Efficient LLM Generation |
| 2410.15252 | 2024-10-20 | A | Lossless KV Cache Compression to 2% |
| 2410.03065 | 2024-10-04 | A | Compute Or Load KV Cache? Why Not Both? |
| 2410.01805 | 2024-10-02 | A | Locret: Enhancing Eviction in Long-Context LLM Inference with Trained Retaining Heads on Consumer-Grade Devices |
| 2409.10593 | 2024-09-16 | A | CSKV: Training-Efficient Channel Shrinking for KV Cache in Long-Context Scenarios |
| 2408.05646 | 2024-08-10 | A | Eigen Attention: Attention in Low-Rank Space for KV Cache Compression |
| 2407.20272 | 2024-07-25 | A | An Efficient Inference Framework for Early-exit Large Language Models |
| 2407.15891 | 2024-07-22 | A | RazorAttention: Efficient KV Cache Compression Through Retrieval Heads |
| 2407.15309 | 2024-07-22 | A | vTensor: Flexible Virtual Tensor Management for Efficient LLM Serving |
| 2407.08454 | 2024-07-11 | A | Model Tells You Where to Merge: Adaptive KV Cache Merging for LLMs on Long-Context Tasks |
| 2406.02069 | 2024-06-04 | A | PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling |
| 2405.14256 | 2024-05-23 | A | ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification |
| 2405.12532 | 2024-05-21 | A | PyramidInfer: Pyramid KV Cache Compression for High-throughput LLM Inference |
| 2405.04532 | 2024-05-07 | A | QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving |
| 2404.03865 | 2024-04-05 | A | FFN-SkipLLM: A Hidden Gem for Autoregressive Decoding with Adaptive Feed Forward Skipping |
| 2403.04643 | 2024-03-07 | A | QAQ: Quality Adaptive Quantization for LLM KV Cache |
| 2402.02750 | 2024-02-05 | A | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache |
| 2402.01173 | 2024-02-02 | A | Efficient Prompt Caching via Embedding Similarity |
| 2401.17644 | 2024-01-31 | A | BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems |
| 2311.04934 | 2023-11-07 | A | Prompt Cache: Modular Attention Reuse for Low-Latency Inference |
| 2310.07240 | 2023-10-11 | A | CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving |
| 2310.01801 | 2023-10-03 | A | Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs |
| 2307.02628 | 2023-07-05 | A | SkipDecode: Autoregressive Skip Decoding with Batching and Caching for Efficient LLM Inference |
| 1005.5436 | 2010-05-29 | A | Client-to-Client Streaming Scheme for VOD Applications |
| 1002.1195 | 2010-02-05 | A | Stochastic Model Based Proxy Servers Architecture for VoD to Achieve Reduced Client Waiting Time |
| 1001.4135 | 2010-01-23 | A | An Adaptive Dynamic Replacement Approach for a Multicast based Popularity Aware Prefix Cache Memory System |
| 1001.3744 | 2010-01-21 | A | Multicast Transmission Prefix and Popularity Aware Interval Caching Based Admission Control Policy |
| 0910.1471 | 2009-10-08 | A | Prefix based Chaining Scheme for Streaming Popular Videos using Proxy servers in VoD |

### serving, batching, scheduling, admission (682)

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.29041 | 2026-12-17 | A | When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving |
| 2612.28002 | 2026-12-17 | A | What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU |
| 2612.28329 | 2026-12-17 | A | Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference |
| 2612.27657 | 2026-12-16 | A | Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models |
| 2612.26085 | 2026-12-16 | F | EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving |
| 2612.25958 | 2026-12-16 | A | Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation |
| 2612.27039 | 2026-12-16 | A | ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs |
| 2612.22935 | 2026-12-14 | A | BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching |
| 2612.21567 | 2026-12-14 | A | ConServe: Decoupled Prefill-Decode Power Management as Load-Adaptive Orchestrator for High Throughput LLM Serving |
| 2612.20920 | 2026-12-13 | A | CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models |
| 2612.20491 | 2026-12-13 | A | MORE-MoE: Memory-Optimized Route Expansion for Collaborative MoE Inference at the Edge |
| 2612.20271 | 2026-12-12 | A | Learning Libraries of Scheduling Heuristics with Verifiable Rewards |
| 2612.19598 | 2026-12-12 | A | Dédale: Exploring Spatiotemporal DVFS for Concurrent Workloads on Power-Limited GPUs |
| 2612.17900 | 2026-12-11 | A | Breaking the Wall: Unifying Heterogeneous Edge Accelerators into Pipeline Parallelism for Collaborative LLMs Fine-tuning |
| 2612.18491 | 2026-12-11 | A | Elements to Blocks: Extending RISC-V Vector Memory Operations for Efficient Indexed-Block Accesses |
| 2612.18795 | 2026-12-11 | A | KCert: A Verified Optimizing Compiler for GPU Kernels |
| 2612.16457 | 2026-12-10 | A | Unison: SLO-Driven Bandwidth Scheduling for Elastic LLM Serving |
| 2612.16928 | 2026-12-10 | A | Dual-Column Tensor Parallelism for MoE Inference |
| 2612.16088 | 2026-12-10 | A | Alcor: CPU-Assisted Hot-Expert Load Balancing for Distributed MoE Inference |
| 2612.16993 | 2026-12-10 | A | From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM |
| 2612.16084 | 2026-12-10 | A | APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving |
| 2612.14413 | 2026-12-09 | A | TimelyRT: Compiling LLM Serving Engines with Explicit Time |
| 2612.15731 | 2026-12-09 | A | HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference |
| 2612.14951 | 2026-12-09 | A | SmartNIC-Accelerated Object Access for Distributed NVMe Storage |
| 2612.12439 | 2026-12-08 | A | GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents |
| 2612.12960 | 2026-12-08 | A | Architecture-aware Kimi Delta Attention Inference on AMX CPUs |
| 2612.13120 | 2026-12-08 | A | vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics |
| 2612.12957 | 2026-12-08 | A | Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving |
| 2612.13878 | 2026-12-08 | A | Myla: Maximizing Yield on Lean Hardware for Resource-Constrained MoE Inference |
| 2612.10178 | 2026-12-07 | F | Prefill Does Not Need the Full FFN |
| 2612.10247 | 2026-12-07 | A | GPU-Initiated CPU Expert Offload on Intel GPUs: Device-Side Hand-off Pitfalls and the Exposed CPU Step |
| 2612.11328 | 2026-12-07 | A | Chameleon: Compute in HE, Re-encode via MPC for Private Transformer Inference |
| 2612.11421 | 2026-12-07 | A | MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training |
| 2612.10091 | 2026-12-06 | A | Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving |
| 2612.07221 | 2026-12-04 | A | DepthPivot: Moving the Prefill-Decode Boundary in LLM Serving |
| 2612.08359 | 2026-12-04 | A | Canonifier: Byzantine Fault-Tolerant, Deterministic LLM Inference Across Heterogeneous GPUs |
| 2612.05716 | 2026-12-03 | A | SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization |
| 2612.06571 | 2026-12-03 | A | Phase-Aware Orchestration for Generative AI Serving at the Wireless Edge |
| 2612.05245 | 2026-12-03 | A | Adaptive Synchronous Text Stream Refinement via Monotonic Latency-Aware Training |
| 2612.06203 | 2026-12-03 | A | Cost-Effective Maintenance of Requirements-Test Alignment via Quantized LLMs |
| 2612.03021 | 2026-12-02 | A | Multi-Signal Internal-State Online Quality Monitoring for LLM Serving |
| 2612.02983 | 2026-12-02 | A | PreLat: Prefill States as Latent Messages Between Model Families |
| 2612.04363 | 2026-12-02 | A | Lightning Context Parallel |
| 2612.04175 | 2026-12-02 | A | SoftmaxPIM: An HBM-Based PIM Architecture for Accelerating GeMV-Softmax Execution Pipeline |
| 2612.03685 | 2026-12-02 | A | Is High-Bandwidth Flash Cost-Effective? A Cross-Layer Analysis of When and Where It Pays Off in LLM Serving |
| 2612.03778 | 2026-12-02 | A | Where Self-Hosted Fine-Tuning Overtakes Frontier In-Context Learning: A Measured Crossover on a Bounded Classification Task |
| 2612.00673 | 2026-12-01 | A | RONDO: Segment-Level Continuous Batching for Multi-Tenant Flow-VLA Serving |
| 2612.01823 | 2026-12-01 | A | Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation |
| 2611.40668 | 2026-11-30 | A | Activation-Aware Balancing of Fused CPU and GPU Expert Execution for Offline MoE Inference |
| 2611.39201 | 2026-11-29 | A | NestMSQ: Nested Multi-State Quantization for Fast and Accurate LLM Prefill and Decoding |
| 2611.37708 | 2026-11-27 | F | ServeCast: Predicting LLM Serving Throughput and Latency Across Models from Microbenchmarks |
| 2611.36831 | 2026-11-27 | A | A2Optimizer: Accelerating Time-to-Efficiency of LLM Serving with Agents |
| 2611.36851 | 2026-11-27 | A | Presage: Server-Aware Configuration and Predictive Scheduling for LLM Agent Serving |
| 2611.36027 | 2026-11-26 | A | Fisher-Rao Geodesic Attention: Spherical and Hyperbolic Attention from Information Geometry |
| 2611.35524 | 2026-11-26 | A | Upright DRAM on Logic: Edge-Connected Memory Cubes for Bandwidth-Bound LLM Inference |
| 2611.33741 | 2026-11-25 | A | FlashProve-Next: Verifiable Inference for Production LLM APIs |
| 2611.32881 | 2026-11-24 | A | Scalable Placement for Disaggregated LLM Serving on Heterogeneous Edge Fleets |
| 2611.32807 | 2026-11-24 | A | From Grammar Deltas to Token Masks: Incremental Constrained Decoding under Runtime Grammar Evolution |
| 2611.32083 | 2026-11-24 | A | Inference-Aware Congestion Control for Distributed MoE Inference |
| 2611.31869 | 2026-11-24 | A | RankServe: Rank-Aware CPU-GPU Scheduling for Memory-Constrained MoE Serving |
| 2611.27233 | 2026-11-20 | A | LongCat Recall Sparse Attention: Co-Designing Key Organization and Retrieval for Long-Context Inference |
| 2611.27604 | 2026-11-20 | A | IsoMoE: Placement-Invariant Hybrid CPU-GPU MoE Inference with Lossless 12-bit Experts |
| 2611.26117 | 2026-11-19 | A | ChronoPatch: Black-Box Energy-Latency Attacks on Vision-Language Models |
| 2611.25091 | 2026-11-18 | A | Berth: SLO-Preserving GPU Sharing Without New Preemption |
| 2611.24085 | 2026-11-18 | A | LEDGE: An Efficient Simulator for Distributed LLM Serving on Heterogeneous Edge Devices |
| 2611.26657 | 2026-11-18 | A | BitPrefill: W1.58A4 Tensor-Core Acceleration for Compute-Bound LLM Prefill |
| 2611.23558 | 2026-11-17 | A | Towards Fair Resource Sharing in Agentic LLM Serving |
| 2611.20095 | 2026-11-15 | A | High-Throughput Serving of Nemotron 3.5 Transcribe with Regime-Aware Megakernels and Kernel Fusion |
| 2611.20119 | 2026-11-15 | A | CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs |
| 2611.21677 | 2026-11-14 | A | Chimera: A Configurable LLM Decode Accelerator Architecture with Compute-Memory-Floorplan Co-Design for HBM-Equipped Multi-Die FPGAs |
| 2611.19299 | 2026-11-14 | A | Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent |
| 2611.18392 | 2026-11-13 | A | VelServe: Taming Decode Jitters in LLM Inference with Tail-Calibrated Scheduling |
| 2611.17857 | 2026-11-13 | A | Fuse-All MoE Inference Kernel with Load Balancing on TPUs |
| 2611.16445 | 2026-11-12 | A | FPSRG: Heterogeneous User Simulation First-Person Post-Training and Multidimensional Semantic Response Grids |
| 2611.16661 | 2026-11-12 | A | Reducing Batch Makespan for LLM Agent Workloads through Inference-Environment Coordination |
| 2611.14904 | 2026-11-11 | A | SubGPU Pipelining: Intra-GPU Fine-Grained Spatial Parallelism for LLM Inference |
| 2611.13802 | 2026-11-10 | A | Scaling Shapley Energy Attribution to Large LLM Batches |
| 2611.13644 | 2026-11-10 | A | Tri-Stack-PIM: A Heterogeneous Multi-Die 3D-Integrated Processing-in-Memory Architecture for Efficient LLM Inference |
| 2611.14848 | 2026-11-10 | A | Tideway: Phase-Aware Tiered Memory Management for MoE Inference on Consumer Devices |
| 2611.14083 | 2026-11-10 | A | Sable: A Small-Field Sumcheck Argument for Bit-Exact Inference of Large Language Models |
| 2611.13630 | 2026-11-10 | A | Machine-learning decoders for fusion-based quantum computing in real time |
| 2611.14236 | 2026-11-10 | A | StaRSE: Compact Russian Sentence Embeddings with a Sign-Coded Static Encoder |
| 2611.13111 | 2026-11-09 | A | FusionQ: A Generic and Optimal Decoding Framework for Ultra-Low-Latency Quantum Error Correction |
| 2611.11910 | 2026-11-09 | A | Late but Valuable: Why Deadlines Change the Measured Value of LLM Reasoning |
| 2611.11533 | 2026-11-08 | A | Ostinato: Low-Latency CPU-GPU MoE Inference for Local Agents |
| 2611.10357 | 2026-11-07 | A | LEGIT: Live Eligibility Gating over Identifier Tries for Constrained Decoding of Heterogeneous Pages |
| 2611.10219 | 2026-11-06 | A | Multi-GPU MoE Inference with Adaptive Expert Offloading |
| 2611.08299 | 2026-11-05 | A | Should You Split Decode? Disaggregation Across Future Models and Accelerators |
| 2611.05991 | 2026-11-04 | A | A Controlled Experimental Evaluation of Configuration and Cache Architecture in LLM Serving Engines |
| 2611.07105 | 2026-11-04 | A | NUMA-Torch: Compiler-Driven NUMA-Aware LLM Prefill on Multi-Socket CPUs |
| 2611.06057 | 2026-11-04 | A | vExpert: Virtualizing Expert Storage for Adaptive Load Balancing in Distributed MoE Inference |
| 2611.04794 | 2026-11-03 | A | Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests |
| 2611.01859 | 2026-11-01 | A | Apto: Self-Adaptive CPU-GPU Hybrid MoE Inference on Shared PCs |
| 2611.01704 | 2026-11-01 | A | MatMoE: Matryoshka Mixture-of-Experts with Dynamic Mixed-Precision Quantization for Efficient Inference |
| 2611.02028 | 2026-11-01 | A | LARK: Lean-Assisted Reasoning for LLM-Generated GPU Kernels |
| 2611.00652 | 2026-10-31 | A | Inference First, Training Underneath: Layer-Granular LoRA Co-Serving with LayerLoom |
| 2611.01342 | 2026-10-31 | A | J-Anchor: Defending Against Prefill Attacks via J-Space Selective Refusal Restoration |
| 2610.41359 | 2026-10-30 | A | LEAP: Efficient LLM Inference Scheduling with Generalizable Length Prediction |
| 2610.40293 | 2026-10-29 | A | MAServeBench: Benchmarking Multi-Agent LLM Serving Systems with Hierarchical Collaboration Workloads |
| 2610.40541 | 2026-10-29 | A | On the Fundamental Limits of Prefill-Based Decoding Length Prediction |
| 2610.39216 | 2026-10-29 | F | PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference |
| 2610.39562 | 2026-10-29 | A | Raincheck: Deferred Multimodal Prefill for Efficient Multi-Turn MLLM Inference |
| 2610.40292 | 2026-10-29 | A | DolphinRouting: Cluster-Level Binary Routing for Disaggregated LLM Inference Serving |
| 2610.40039 | 2026-10-29 | A | How Far Are We From On-Device VLM Inference? A Measurement Study on Edge NPUs |
| 2610.40490 | 2026-10-29 | A | Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes |
| 2610.38809 | 2026-10-28 | A | Tiered Cache Blocking and In-Kernel Task Dispatch for Long-Context Prefill Attention on CPU |
| 2610.37989 | 2026-10-27 | A | GAUSS: A Workload-Aware Analytical and Monte-Carlo Simulator for LLM Inference Serving |
| 2610.37810 | 2026-10-27 | A | ConfluxServe: Reconciling Resource Utilization and Parallelism Efficiency across Prefill and Decode in LLM Serving |
| 2610.37307 | 2026-10-27 | A | EdgePace: Deadline- and Freshness-Aware LLM Scheduling on Unified-Memory Platforms |
| 2610.37442 | 2026-10-27 | A | CRISP: Co-designing Pruning and Scheduling for Efficient MoE Inference on Edge Servers |
| 2610.35509 | 2026-10-26 | A | Governing Enterprise AI Traffic at Scale: Design and Operation of a Policy-Driven, Multi-Vendor LLM Gateway on Envoy |
| 2610.33501 | 2026-10-24 | A | DualPace: Decoupled Scheduling and Cooperative GPU--CPU Decoding for LLM Serving |
| 2610.32638 | 2026-10-23 | A | InferSlice: A Reference Architecture for SLO-driven LLM Inference over a Telco Wide-Area Network |
| 2610.33318 | 2026-10-23 | A | A Deterministic Security Runtime for LLM Agents on MPI and Batch-Scheduled HPC Systems: Consensus-Governed, Hardware-Rooted Supervision of Every Rank |
| 2611.37983 | 2026-10-22 | A | Undercurrent: Production-Grade Activation Probing for Live LLM Inference |
| 2610.30664 | 2026-10-22 | A | Compiling Autoregressive LLM Control into Policy-Exact Parallel Inference for Hierarchical RAG |
| 2610.30923 | 2026-10-22 | A | Low-Latency MoE Inference in Space Data Centers: A Wireless-Power-Transfer Perspective |
| 2610.29489 | 2026-10-21 | A | Reorienting the Vector Axis: Restructuring FlashAttention for Long-Vector Processors |
| 2610.28867 | 2026-10-20 | A | Engineering Low-Latency, High-Throughput Quantum Decoders on NVIDIA GPUs |
| 2610.26131 | 2026-10-19 | A | A Hybrid GPU and Processing-Near-Memory Architecture with Shared DRAM for Efficient Prefill-Decode Disaggregation |
| 2610.25519 | 2026-10-18 | A | ATEST: Adaptive Resource-Aware Test-Time Scaling for LLM Inference |
| 2610.23534 | 2026-10-16 | A | From Billion-Scale to Million-Scale Language Models: Operational Capabilities for Embedded Post-Exploitation |
| 2610.23006 | 2026-10-16 | A | Efficient CPU-GPU collaborative MoE inference via Adaptive Expert Assignment |
| 2610.24328 | 2026-10-16 | A | SigmaTrace: Library-Agnostic Observability for CPU/GPU-Initiated RDMA Communication |
| 2610.23086 | 2026-10-16 | A | PairSight: Characterizing and Predicting Operator-Level Interference in GPU Sharing for DNN Inference |
| 2610.22435 | 2026-10-15 | A | TRACE: Transformer Residual Activation Codebook Encoding for Communication-efficient Distributed Edge Inference |
| 2610.21378 | 2026-10-15 | A | DPA-MoE: A Runtime Precision Control Framework for MoE Inference |
| 2610.19405 | 2026-10-14 | A | Scaling LLM Inference via Parallelism: Throughput-Latency Trade-off |
| 2610.16592 | 2026-10-12 | A | Prorsa: Unleashing the Potential of Prefill-Decode Disaggregation in Agentic Reinforcement Learning |
| 2610.17436 | 2026-10-12 | A | SchemaWeaver: Accelerating On-Device Mobile Agentic AI via Schema-Guided Parallel LLM Decoding |
| 2610.16924 | 2026-10-12 | A | FidLIF: Parallel Training of High-Fidelity Spiking Neurons with Exact BPTT |
| 2610.15899 | 2026-10-11 | A | Lightweight Scheduling Policies for Continuously Batched LLM Serving Across GPU Architectures |
| 2610.14571 | 2026-10-10 | A | Dissecting the Carbon-SLO Tension in Geo-Distributed LLM Serving |
| 2610.12242 | 2026-10-08 | A | TokenRouter: Efficient Serving System for Token-Level LLM Routing |
| 2610.09424 | 2026-10-07 | A | Democratizing MoE inference on commodity GPUs with CoMoE |
| 2610.07606 | 2026-10-06 | F | VALSE: Vertical Adaptive Layer Skipping for Efficient Inference in Large Language Models |
| 2610.08373 | 2026-10-06 | A | ECO: Energy-Oriented Configuration Optimization for Attention FFN Disaggregated LLM Serving |
| 2610.07443 | 2026-10-05 | A | A Shape-Adaptive Architecture with Disaggregated Quantization for Efficient LLM Serving |
| 2610.05748 | 2026-10-05 | A | MOLT: A Fine-Grained GPU Memory Sharing System for LLM Serving with Opportunistic Fine-Tuning |
| 2610.07219 | 2026-10-05 | A | Cascadia: Resident 975B MoE Inference on Eleven AI PCs |
| 2610.04959 | 2026-10-04 | A | AlphaPADI: Formulaic Alpha Discovery via Pool-Aware Hierarchical Discrete Diffusion |
| 2610.05062 | 2026-10-04 | A | Beyond LLM Serving: Characterizing Vision-Language-Action Workloads for Embodied AI System Design |
| 2610.05123 | 2026-10-04 | A | HiNa-MoE: High-Performance, Non-Intrusive MoE Inference on CPUs with Matrix Engines |
| 2610.04956 | 2026-10-04 | A | From Overloaded to Guaranteed: High-Throughput Multi-SLO Enforcement for LoRA-Assisted On-Premise LLM Deployment |
| 2610.06917 | 2026-10-02 | A | FluidPD: In-Place Elasticity for SLO-Aware Prefill-Decode Disaggregated LLM Serving |
| 2610.03457 | 2026-10-02 | A | Cross-Facility LLM Pre-training on HPC: Elastic Aggregation, Lease-Based Data Allocation, and Queue-Aware Placement |
| 2610.01784 | 2026-10-01 | A | ePACT: Energy-Performance-Aware Commitment Tracking for LLM Serving |
| 2610.01265 | 2026-10-01 | A | RapidMoE: Exploiting Cross-Asymmetry via Adaptive Residual Offloading for Large-Scale MoE Inference |
| 2610.02355 | 2026-10-01 | A | Why Does Adaptive Batching Help LLM Pretraining? A Perspective from Unbounded Variance |
| 2609.39869 | 2026-09-30 | A | GrammarRL: Effective Grammar-Constrained Decoding via Reinforcement Learning |
| 2609.38823 | 2026-09-30 | A | DecoMoE: Decoupling Visual Propagation and Expert Computation for Efficient Multimodal MoE Inference |
| 2609.40093 | 2026-09-30 | A | Efficient Expert-Parallel Communication on PCIe-Connected Consumer GPUs |
| 2609.40098 | 2026-09-30 | A | Pricing Time, Not Just Tokens: Latency-Aware Mechanism Design for LLM Inference |
| 2609.37062 | 2026-09-29 | F | vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains |
| 2609.38386 | 2026-09-29 | F | Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits |
| 2609.38090 | 2026-09-29 | A | Mira: Memory-Efficient MoE Inference Using Adaptive Caching and Predictive Expert Staging |
| 2609.35569 | 2026-09-28 | A | Beyond Energy: When Sustainability Dimensions Reshape LLM Serving Decisions |
| 2609.35158 | 2026-09-28 | A | PEARL: Adaptive Prefill-Decode Execution with Elasticity for Agentic Reinforcement Learning |
| 2609.34077 | 2026-09-28 | A | MaskCoFT: Masked Co-Adaptive Fine-Tuning for Memory-Efficient MoE Inference |
| 2609.34683 | 2026-09-28 | A | AgentPerfBench: A Benchmarking and Evaluation Suite for Inference Performance of Agentic LLMs |
| 2609.33443 | 2026-09-27 | A | Context Spanning: A Communication Framework for Full-Duplex Speech Models and External LLM Backends |
| 2609.33916 | 2026-09-27 | A | Validating Memory-Optimal Transformer Kernels on Real Hardware: From Formal Derivation to Measured Performance Across Two HPC Clusters |
| 2609.33224 | 2026-09-27 | A | PackServe: SLO-Aware Request Scheduling for Agentic LLM Serving at Scale |
| 2609.33385 | 2026-09-27 | A | OLED-MoE: Accelerating MoE-Based dLLM Inference via Inter-Iteration Locality-Aware Expert Offloading |
| 2609.33133 | 2026-09-27 | A | Splitting Prompt Prefill from Response Replay for Context-Parallel Long-Context LLM Post-Training |
| 2609.31551 | 2026-09-25 | A | EAServe: Encode-Aware Disaggregated Serving for Multimodal Large Language Models |
| 2609.26333 | 2026-09-22 | A | Disaggregated Quantization: Specializing LLM Prefill and Decode |
| 2609.27085 | 2026-09-22 | A | Crossflow: Prefill-Decode Elasticity for Agentic LLM Serving |
| 2609.23582 | 2026-09-20 | A | ARID: A Deployable Edge AI System for Structured Information Extraction from Industrial Maintenance Work Orders |
| 2609.23500 | 2026-09-20 | A | MadVfold: accelerating NLO event generation and reducing negative weights with SIMD vectorization and GPUs |
| 2609.23130 | 2026-09-19 | A | From Inference Engine to Inference Control Plane: Connecting vLLM, llm-d, and the Evolution of Efficient Distributed LLM Serving |
| 2609.18112 | 2026-09-16 | A | Token Latency Fairness: Performance Isolation for Multi-Tenant LLM Serving |
| 2609.18077 | 2026-09-16 | A | vidax: A Unified JAX Framework for Video Generative Models on Accelerator Meshes |
| 2609.19499 | 2026-09-16 | A | Sample Count Is Not Enough: Candidate-Generation Strategy Shapes the Energy and Performance of LLM Test-Time Scaling |
| 2609.16874 | 2026-09-15 | A | Accelerated Decoding of Centroid Positional Encoding for Instance Segmentation |
| 2609.15131 | 2026-09-14 | A | AdaVSkip: Adaptive Visual Token Skipping Across Layers For Efficient MLLMs Inference |
| 2609.14237 | 2026-09-13 | A | OpWeave: Flexible Operator Disaggregation for Heterogeneous LLM Serving |
| 2609.14507 | 2026-09-13 | A | Physically Partitioned KVCache Format for CPU--GPU Load Balancing in MoE Inference |
| 2609.12449 | 2026-09-11 | A | HeatCache: Thermal-aware Energy-efficient LLM Inference Scheduling for Chassis-level Liquid Cooling in Sustainable Edge Server Rooms |
| 2609.13592 | 2026-09-11 | A | BOOST: Concurrent Access to Host Memory and HBM to Accelerate LLM Inference |
| 2609.12584 | 2026-09-11 | A | Clustering-Based Balanced Sampling and Allocation with Data Parallelism for High-Performance Fine-Tuning |
| 2609.12471 | 2026-09-11 | A | AMDKernelVault: Large-Scale Datasets and Agentic Training for AMD GPU Kernel Optimization |
| 2609.11133 | 2026-09-10 | A | Phase-Decoupled, Model-Calibrated Power Control for Disaggregated LLM Serving |
| 2609.10812 | 2026-09-09 | A | ExaServe: Large-Scale LLM Serving on Exascale HPC Systems |
| 2609.07883 | 2026-09-07 | A | Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving |
| 2609.07306 | 2026-09-07 | A | RouteRelay: Event-Triggered Cross-Layer Route Reuse for Efficient Dynamic Sparse Attention |
| 2609.06674 | 2026-09-06 | A | Detokenization Leaks: Reconstructing Local LLM Outputs From Cache Traces |
| 2609.04778 | 2026-09-04 | A | Diffusion Language Models for Mobile Edge Agentic AI: Foundations, Applications, and Challenges |
| 2609.04774 | 2026-09-04 | A | Adaptive Context Parallelism for Production LLM Serving |
| 2609.04895 | 2026-09-04 | A | Cache-Aware Joint Router Adaptation for Memory-Efficient MoE Inference |
| 2609.02411 | 2026-09-02 | A | The Diagnosis a Reporter Leaves Unspoken: Surfacing Frozen Tumor Features for Brain-Tumor MRI Reporting |
| 2609.02109 | 2026-09-02 | A | MeanField Surrogate Modeling for Scalable Runtime Scheduling of Concurrent Heterogeneous AI Inference on Shared GPUs |
| 2609.00993 | 2026-09-01 | A | AInfer-PD: Communication-Safe In-Place Prefill-Decode Multiplexing for Distributed MoE Rollouts |
| 2609.00857 | 2026-09-01 | A | LLM Inference on IMC-NoC Architecture with Balanced Dataflow and Fine-Grained Parallelism |
| 2609.01024 | 2026-09-01 | A | PCoMoE: Shifting MoE Inference from Monolithic Expert Selection to Fine-Grained Path Composition |
| 2609.01212 | 2026-09-01 | A | Recent Developments in Transformer Inference Deployment on FPGA Platforms: A Survey |
| 2609.00407 | 2026-08-31 | A | DynaNDE: Dynamic Near-Data Expert Scheduling for Batched MoE Inference |
| 2608.30830 | 2026-08-31 | A | Adaptive KV Retention for LLM Agents at Human-Approval Timescales |
| 2608.29291 | 2026-08-29 | A | Accelerating Unified Multimodal Models with Core-Expansion Routing and Unified Computation Scheduling |
| 2608.25431 | 2026-08-26 | A | Here is a GIFT: Enforcing User Data Isolation in LLM Serving via GPU Information Flow Tracking |
| 2608.24650 | 2026-08-25 | A | Simthesizer: An Agent-Driven Simulation Framework for LLM Serving Systems |
| 2608.24938 | 2026-08-24 | A | ExFold: Unified Expert Folding for Training-Free MoE Prefill-Decode Acceleration |
| 2612.15515 | 2026-08-24 | A | Workload-Dependent Latency Benefits of Heterogeneous E/PD Disaggregation in Dynamo for Multimodal Inference |
| 2608.23034 | 2026-08-24 | A | ST$^2$U: Stateful Test-Time Unlearning via Restricted Knowledge Boundary Control |
| 2608.23841 | 2026-08-24 | A | Pipeline-Native Transformers: Co-Designing Model Architecture and CPU Inference for Bandwidth-Efficient Autoregressive Decode |
| 2608.21614 | 2026-08-21 | A | SAEM: Stage-Aware Expert Management for Memory-Efficient MoE Inference in Chain-of-Thought Reasoning |
| 2608.19659 | 2026-08-20 | A | FleetSieve: Decision-Critical Profiling for SLO-Aware LLM Fleet Configuration |
| 2608.17310 | 2026-08-18 | A | Agentic ESOpt: Fine-Tuning Long-Horizon LLM Agents with Minimal GPU Requirements |
| 2608.15171 | 2026-08-15 | A | P-PAS: Prefill-Pressure Adaptive Scheduling for Long-Context LLM Serving |
| 2608.15383 | 2026-08-15 | A | Every Expert Counts: ExactMoE for Memory-Efficient W4A16 Inference |
| 2608.14376 | 2026-08-14 | A | CoRun: Padding is Simple and Efficient for Deterministic LLM Inference |
| 2608.13499 | 2026-08-13 | A | OpScale: Operator-level Provisioning and Autoscaling for LLM Serving |
| 2608.11688 | 2026-08-12 | A | APEX: Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference |
| 2608.18149 | 2026-08-11 | A | TokenPowerSandbox: Evidence-Gated CPU-First Screening for Energy-Aware LLM Serving |
| 2608.08910 | 2026-08-09 | A | Tied Trit-Planes: Constraining PTQTP to a Uniform Nine-Level Quantizer, with a Persistent Folded Format for Disk-Streamed Mixture-of-Experts Serving |
| 2608.07964 | 2026-08-08 | A | EasyBalance: Cross-Layer Load Balancing in Distributed MoE Inference |
| 2608.07299 | 2026-08-07 | A | EliSeg: Verified Target Construction for Report-Grounded Abnormality Segmentation |
| 2608.06723 | 2026-08-07 | A | Multi-Level Modeling of Large Language Model Inference Latency and Energy via Hybrid Analytical--Machine-Learning Predictors |
| 2612.13719 | 2026-08-06 | A | MoEWeaver: Efficient and Accurate MoE Inference on Resource-Constrained Devices |
| 2608.02995 | 2026-08-04 | A | SparSEEty: Extracting Tokens from Sparsity-Exploiting LLM Serving Systems via Deterministic Side Channels |
| 2608.03036 | 2026-08-04 | A | Understanding Efficient LLM Serving: An Empirical Study of Frameworks, Optimizations Algorithms, and Real-World Adoption |
| 2608.03741 | 2026-08-04 | A | When Does Disaggregation Pay? Simulating Prefill--Decode--Attention--FFN Specialization for Agentic LLM Inference |
| 2608.03065 | 2026-08-04 | A | Efficient Grammar-Constrained Decoding via Parser Stack Classification |
| 2608.01891 | 2026-08-03 | A | Energy-Efficient LLM Serving via Disaggregated Attention--FFN and Flexible Frequency Scaling |
| 2608.02341 | 2026-08-03 | A | Broadcast Rate Limits in Wi-Fi: A Forgotten Bottleneck for Collaborative Edge LLM Inference |
| 2608.01250 | 2026-08-02 | A | Smoothing the Ramp, Not the Peak: Scheduling-Induced Power Dynamics of LLM Inference and Their Grid-Scale Consequences |
| 2608.00573 | 2026-08-01 | A | TrimMoE A communication aware and adaptive depth framework for distributed edge inference |
| 2609.26061 | 2026-08-01 | A | TopoCompress: Topology Aware Token Compression Algorithm for Distributed Edge MoE Inference |
| 2608.00577 | 2026-08-01 | A | HetRoute Heterogeneous and Cost-aware Collaborative Routing Framework for Distributed Edge MoE Inference |
| 2607.29678 | 2026-07-31 | A | TokTier: Exact Stateful CPU+GPU Tokenization for Agentic LLM Serving |
| 2609.13185 | 2026-07-31 | A | LLMs or Naive Bayes? Old Gems or New Ways |
| 2607.28848 | 2026-07-30 | A | DeltaServe: Host-Agnostic Co-Serving of Inference and Fine-Tuning for LLMs |
| 2607.26491 | 2026-07-29 | A | LLMET: Enabling Cross-Layer Evaluation of Emerging M3D Memories for Energy-Efficient LLM Serving |
| 2607.25498 | 2026-07-28 | A | Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous Platforms via Dynamic Operator Scheduling |
| 2607.24669 | 2026-07-27 | A | A Heterogeneous Neural Network Accelerator for End-to-End Multitask RF Signal Recognition |
| 2607.24876 | 2026-07-27 | A | Low-Latency Generative Semantic Communication via Channel-Realization Flow Matching |
| 2607.24609 | 2026-07-27 | A | Latency Decoupling in Low-Feedback Multi-User Networks via Overhearing-Driven NOMA |
| 2608.11226 | 2026-07-27 | A | Cutting AI Datacenter Energy with Reinforcement Learning: Measured Power Control of LLM Training from One GPU to the Fleet |
| 2607.23099 | 2026-07-25 | A | Decoding the Skew: Distribution-Aware MoE Inference with Adaptive Kernel Dispatch |
| 2607.23250 | 2026-07-25 | A | Libra: Taming Attention Workload Skew in Long-Context LLM Training with Bounded Sequence Pool |
| 2607.22785 | 2026-07-24 | A | FusionML: Prefill, Not Decode - Mechanism and Boundaries of CPU+GPU Co-Execution on Unified-Memory Apple Silicon |
| 2612.19040 | 2026-07-23 | A | Carbon-Aware Multi-Tier Quality Adaptation in LLM Routing on Heterogeneous Data Centres |
| 2607.19859 | 2026-07-22 | A | StellarTTS: Sparse Temporal Embedding for Low-Latency and Robust Speech Synthesis |
| 2607.22720 | 2026-07-21 | A | CausalGate: Causal Importance Distillation for Transformer Module Pruning |
| 2607.18002 | 2026-07-20 | A | ExpertPlex: A High-Goodput Disaggregated Serving System for MoE LLMs with Adaptive Persistent Kernels |
| 2607.18357 | 2026-07-20 | A | Decode-Time Grammars: Constrained LLM Generation over a Refinement Order of Grammar Fragments |
| 2607.17644 | 2026-07-20 | A | A Training-Memory Regression in MLA Sequence Parallelism: Why Megatron-Core Forbids Absorption, and LAGA -- a Communication-Efficient Fix |
| 2607.17154 | 2026-07-19 | A | OrderMoE: An expert similarity driven distributed edge MoE inference |
| 2607.17074 | 2026-07-19 | A | ThAME: 3D Memory-Enabled Heterogeneous Accelerator for LLM Mixture of Experts |
| 2607.17415 | 2026-07-19 | A | Transition-Aware Backend Dispatch for Edge LLM Inference |
| 2607.16473 | 2026-07-17 | A | Enabling Spatially Fine-Grained DVFS in Neural Processing Units for Energy-Efficient LLM Serving |
| 2607.16190 | 2026-07-17 | A | FVAttn: Adaptive Sparse Attention with Runtime Load Balancing for Video Generation |
| 2607.16100 | 2026-07-17 | A | Every Microsecond Matters: Achieving Near Speed-of-Light Latency in GPU Collectives |
| 2607.14568 | 2026-07-16 | A | A Modern Multimodal Assistant on a 6 GB 2011 GPU: Stage-Validated, All-GPU CUDA Inference for Fermi |
| 2607.14541 | 2026-07-16 | A | Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent |
| 2607.11089 | 2026-07-13 | A | OS-Pruner: Pruning Chains-of-Thought of Reasoning Models via Optimal Stopping |
| 2608.00026 | 2026-07-11 | A | JouleShare: Request-Level Energy Attribution for Batched LLM Serving |
| 2607.11951 | 2026-07-11 | A | GRID: Grammar-Railed Decoding for Enterprise SQL Generation |
| 2607.09403 | 2026-07-10 | A | Fictional Worldbuilding: Multi-Agent LLM Collaboration with Hierarchical Context Compression and Iterative Review |
| 2607.09957 | 2026-07-10 | A | Context-Aware Subtitle Translation on CPU: Deployment-Driven Training, Evaluation, and Latency Design |
| 2607.08930 | 2026-07-09 | A | BlockServe: Block-Grained Continuous Batching for High-Throughput Diffusion LLM Serving |
| 2607.07388 | 2026-07-08 | A | TF-Engram: A Train-Free Engram with SSD-Backed Memory for Large Language Models |
| 2607.05316 | 2026-07-06 | A | How Much is Left? LLMs Linearly Encode Their Remaining Output Length |
| 2607.04181 | 2026-07-05 | A | CoCoScale: Leveraging Layer-wise Scaling to Unlock the Potential of Online LLM Serving |
| 2608.13573 | 2026-07-03 | A | A Year in LLM Serving: Workload Evolution, Caching and Load-Balancing |
| 2608.27460 | 2026-07-01 | A | Accelerating LLM Inference via Vector Index Based Output Embeddings |
| 2606.31580 | 2026-06-30 | A | LASER: Load-Aware Serving with Early-Exit for Reasoning LLMs at the Edge |
| 2606.30391 | 2026-06-29 | A | Energy-Aware Scheduling for Serverless LLM Serving on Shared GPUs |
| 2606.30852 | 2026-06-29 | A | When Does Learning to Stop Help? Configuring Risk-Controlled Early Exit for Reasoning-Model Services |
| 2606.29982 | 2026-06-29 | A | Beyond Uniform Experts: Cost-Aware Expert Execution for Efficient Multi-Device MoE Inference |
| 2606.27743 | 2026-06-26 | A | End-to-End Dynamic Sparsity for Resource-Adaptive LLM Inference |
| 2606.26666 | 2026-06-25 | A | PersistentKV: Page-Aware Decode Scheduling for Long-Context LLM Serving on Commodity GPUs |
| 2606.24031 | 2026-06-23 | A | A 35B Hybrid-Attention Mixture-of-Experts Model on a 6GB 2011 GPU: Hand-Written 4-bit CUDA Inference for Fermi |
| 2606.22541 | 2026-06-21 | A | ASAP: A Disaggregated and Asynchronous Inference System for MoE Prefill |
| 2608.20370 | 2026-06-19 | A | Benchmarking LLM Serving Systems for Agentic AI Workloads with XPerf |
| 2608.14586 | 2026-06-19 | A | Efficient Block-Layer Parallel Inference for Vision-Language-Action on Hybrid Architectures |
| 2606.20513 | 2026-06-18 | A | Approximating optimal decoding of quantum LDPC codes with narrow frontiers |
| 2606.19989 | 2026-06-18 | A | Online Dynamic Batching with Formal Guarantees for LLM Training |
| 2606.18600 | 2026-06-17 | A | ShuntServe: Cost-Efficient LLM Serving on Heterogeneous Spot GPU Clusters |
| 2606.19004 | 2026-06-17 | A | Spotlight: Synergizing Seed Exploration and Spot GPUs for DiT RL Post-Training |
| 2606.16264 | 2026-06-15 | A | Tropical: Enhancing SLO Attainment in Disaggregated LLM Serving via SLO-Aware Multiplexing |
| 2606.15555 | 2026-06-14 | A | Service-Induced Congestion in Memory-Constrained LLM Serving |
| 2606.17104 | 2026-06-14 | A | Prefill/Decode-Aware Evaluation of LLM Inference on Emerging AI Accelerators |
| 2606.15177 | 2026-06-13 | A | Coordinated Scheduling for MoE LLM Serving |
| 2606.17090 | 2026-06-12 | A | ANEForge: Python for direct computation on the Apple Neural Engine |
| 2608.00008 | 2026-06-12 | A | Energy Efficiency of Locally Deployed LLMs: A Preliminary Quantitative GPU Power Benchmark on Consumer Hardware |
| 2607.22595 | 2026-06-11 | A | OrigaMI: An LLM Serving System with First-Class Interpretability Apps |
| 2606.11916 | 2026-06-10 | A | Characterizing Software Aging in GPU-Based LLM Serving Systems |
| 2606.11817 | 2026-06-10 | A | Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code |
| 2606.10537 | 2026-06-09 | A | Prefilling-dLLM: Predictive Prefilling for Long-Context Inference in Diffusion Language Models |
| 2606.10493 | 2026-06-09 | A | Achieving Cloud-Grade SLOs for Local Mixture-of-Experts Inference through CPU-GPU Hybrid Design |
| 2606.09061 | 2026-06-08 | A | Fairness-Aware and Latency-Controllable Scheduling for Chunked-Prefill LLM Serving |
| 2606.05933 | 2026-06-04 | A | Beyond Greedy Chunking: SLO-Aware Sliding-Window Scheduling for LLM Inference |
| 2606.11244 | 2026-06-04 | A | SPEAR: A System for Post-Quantization Error-Adaptive Recovery Enabling Efficient Low-Bit LLM Serving |
| 2606.04847 | 2026-06-03 | A | MusaCoder: Native GPU Kernel Generation with Full-Stack Training on Moore Threads GPU |
| 2606.02982 | 2026-06-02 | A | DriftSched: Adaptive QoS-Aware Scheduling under Runtime Token Drift for Multi-Tenant GPU Inference |
| 2606.01513 | 2026-06-01 | A | Compliance-Scored Best-of-N Guardrail Orchestration for Multimodal Document Generation in Payments Dispute Defense |
| 2606.01968 | 2026-06-01 | A | Implementation and Optimization of HQC Decoding on NPU-Integrated Devices |
| 2606.02836 | 2026-06-01 | A | Fast Transformer Inference on ARM-Based HMPSoCs |
| 2606.00516 | 2026-05-30 | A | Threshold-Based Exclusive Batching for LLM Inference |
| 2605.28302 | 2026-05-27 | A | How Far Can Disaggregation Go? A Design-Space Exploration of Attention-FFN Disaggregation for Efficient MoE LLM Serving |
| 2605.27763 | 2026-05-26 | A | A Paired Testing Protocol for Batch-Conditioned Refusal Robustness in LLM Serving |
| 2609.05425 | 2026-05-26 | A | Measurement-Driven Diagnosis and Mitigation of Host-CPU Co-location Interference in Single-GPU LLM Serving on a Multi-GPU Server |
| 2605.27081 | 2026-05-26 | A | ReMoE: Boosting Expert Reuse through Router Fine-Tuning in Memory-Constrained MoE LLM Inference |
| 2605.25655 | 2026-05-25 | A | Bandwidth-Aware LLM Inference on Heterogeneous Many-Core Supercomputers |
| 2605.25682 | 2026-05-25 | A | Profiling-Driven Adaptive Distributed Transformer Inference on Embedded Edge Deployment |
| 2605.23902 | 2026-05-22 | A | PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion |
| 2605.21427 | 2026-05-20 | A | PALS: Power-Aware LLM Serving for Mixture-of-Experts Models |
| 2605.19481 | 2026-05-19 | A | C2CServe: Leveraging NVLink-C2C for Elastic Serverless LLM Serving on MIG |
| 2605.20179 | 2026-05-19 | A | TIDE: Efficient and Lossless MoE Diffusion LLM Inference with I/O-aware Expert Offload |
| 2605.20315 | 2026-05-19 | A | Mix-Quant: Quantized Prefilling, Precise Decoding for Agentic LLMs |
| 2605.17909 | 2026-05-18 | A | Ethical Hyper-Velocity (EHV): A Hardware-Rooted Zero-Trust Runtime Enforcement Architecture for Agentic AI Systems |
| 2605.17889 | 2026-05-18 | A | CoX-MoE: Coalesced Expert Execution for High-Throughput MoE Inference with AMX-Enabled CPU-GPU Co-Execution |
| 2605.16184 | 2026-05-15 | A | Runtime-Orchestrated Second-Order Optimization for Scalable LLM Training |
| 2605.14217 | 2026-05-14 | A | PreFT: Prefill-only finetuning for efficient inference |
| 2605.14062 | 2026-05-13 | A | Know When To Fold 'Em: Token-Efficient LLM Synthetic Data Generation via Multi-Stage In-Flight Rejection |
| 2605.11537 | 2026-05-12 | A | Fast MoE Inference via Predictive Prefetching and Expert Replication |
| 2605.11335 | 2026-05-11 | A | ChunkFlow: Communication-Aware Chunked Prefetching for Layerwise Offloading in Distributed Diffusion Transformer Inference |
| 2605.10670 | 2026-05-11 | A | Surviving Partial Rank Failures in Wide Expert-Parallel MoE Inference |
| 2605.10501 | 2026-05-11 | A | Accelerating Compound LLM Training Workloads with Maestro |
| 2605.18796 | 2026-05-11 | A | UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing |
| 2605.08835 | 2026-05-09 | A | SynerDiff: Synergetic Continuous Batching for Fast and Parallel Diffusion Model Inference |
| 2605.08696 | 2026-05-09 | A | Structured Recurrent Mixers for Massively Parallelized Sequence Generation |
| 2605.08962 | 2026-05-09 | A | MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production |
| 2605.08301 | 2026-05-08 | A | Priming: Hybrid State Space Models From Pre-trained Transformers |
| 2605.06221 | 2026-05-07 | A | UniPrefill: Universal Long-Context Prefill Acceleration via Block-wise Dynamic Sparsification |
| 2605.06068 | 2026-05-07 | A | VibeServe: Can AI Agents Build Bespoke LLM Serving Systems? |
| 2605.06055 | 2026-05-07 | A | Relay Buffer Independent Communication over Pooled HBM for Efficient MoE Inference on Ascend |
| 2605.05330 | 2026-05-06 | A | Graph Normalization: Fast Binarizing Dynamics for Differentiable MWIS |
| 2605.05514 | 2026-05-06 | A | When Semantic Communication Meets Queueing: Cross-Layer Latency and Task Fidelity Optimization |
| 2605.02329 | 2026-05-04 | A | Taming Request Imbalance: SLO-Aware Scheduling for Disaggregated LLM Inference |
| 2605.02794 | 2026-05-04 | A | Edge-Efficient Image Restoration: Transformer Distillation into State-Space Models |
| 2605.02960 | 2026-05-03 | A | ZeRO-Prefill: Zero Redundancy Overheads in MoE Prefill Serving |
| 2606.20577 | 2026-05-03 | A | Human-Less LLM Serving: Quantifying the Human Tax on Throughput |
| 2605.00254 | 2026-04-30 | A | Rethinking Network Topologies for Cost-Effective Mixture-of-Experts LLM Serving |
| 2604.28028 | 2026-04-30 | A | Reliable Answers for Recurring Questions: Boosting Text-to-SQL Accuracy with Template Constrained Decoding |
| 2604.27396 | 2026-04-30 | A | VitaLLM: A Versatile, Ultra-Compact Ternary LLM Accelerator with Dependency-Aware Scheduling |
| 2604.26294 | 2026-04-29 | A | Folding Tensor and Sequence Parallelism for Memory-Efficient Transformer Training & Inference |
| 2604.26334 | 2026-04-29 | A | Efficient, VRAM-Constrained xLM Inference on Clients |
| 2607.02518 | 2026-04-27 | A | GLM-5 Serving Parameter Tuning for OpenClaw: Single-Deployment MaaS Inference Optimization for Long-Context Agent Workloads |
| 2604.23467 | 2026-04-25 | A | Hybrid JIT-CUDA Graph Optimization for Low-Latency Large Language Model Inference |
| 2604.19503 | 2026-04-21 | A | ReaLB: Real-Time Load Balancing for Multimodal MoE Inference without Expert Replication |
| 2604.18788 | 2026-04-20 | A | Efficient Mixture-of-Experts LLM Inference with Apple Silicon NPUs |
| 2607.19349 | 2026-04-17 | A | FineServe: A Fine-Grained Dataset and Characterization of Global LLM Serving Workloads |
| 2604.14561 | 2026-04-16 | A | CoCoDiff: Optimizing Collective Communications for Distributed Diffusion Transformer Inference Under Ulysses Sequence Parallelism |
| 2605.23918 | 2026-04-15 | A | The Model Parking Tax: Configuration-Induced Idle Power in GPU LLM Inference Serving |
| 2604.12438 | 2026-04-14 | A | An Ultra-Low Latency, End-to-End Streaming Speech Synthesis Architecture via Block-Wise Generation and Depth-Wise Codec Decoding |
| 2606.00017 | 2026-04-13 | A | MindGames Arena Generalization Track: In2AI Solution with Delayed Per-Step Reward Attribution |
| 2604.10907 | 2026-04-13 | A | RouterWise: Joint Resource Allocation and Routing for Latency-Aware Multi-Model LLM Serving |
| 2604.18607 | 2026-04-12 | A | TurboEvolve: Towards Fast and Robust LLM-Driven Program Evolution |
| 2604.10187 | 2026-04-11 | A | WaveTune: Wave-aware Bilinear Modeling for Efficient GPU Kernel Auto-tuning |
| 2604.07144 | 2026-04-08 | A | Autopoiesis: A Self-Evolving System Paradigm for LLM Serving Under Runtime Dynamics |
| 2605.02913 | 2026-04-08 | A | Generate, Filter, Control, Replay: A Comprehensive Survey of Rollout Strategies for LLM Reinforcement Learning |
| 2604.07472 | 2026-04-08 | A | Scalable Joint Resource Allocation for SLO-Constrained LLM Inference in Heterogeneous GPU Clouds |
| 2604.04750 | 2026-04-06 | A | DeepStack: Facilitating Co-Design Exploration of 3D DRAM-Stacked Accelerators for Distributed LLM Inference |
| 2604.04335 | 2026-04-06 | A | GENSERVE: Efficient Co-Serving of Heterogeneous Diffusion Model Workloads |
| 2604.04250 | 2026-04-05 | A | CAWN: Continuous Acoustic Wave Networks for Autoregressive Language Modeling |
| 2604.02715 | 2026-04-03 | A | FluxMoE: Decoupling Expert Residency for High-Performance MoE Serving |
| 2603.27624 | 2026-03-29 | A | Expert Streaming: Accelerating Low-Batch MoE Inference via Multi-chiplet Architecture and Dynamic Expert Trajectory Scheduling |
| 2603.23888 | 2026-03-25 | A | SiftMoE: Similarity-Aware Energy-Efficient Expert Selection for Wireless Distributed MoE Inference |
| 2603.23914 | 2026-03-25 | A | Attention-aware Inference Optimizations for Large Vision-Language Models with Memory-efficient Decoding |
| 2603.23701 | 2026-03-24 | A | The Diminishing Returns of Early-Exit Decoding in Modern LLMs |
| 2603.23640 | 2026-03-24 | A | LLM Inference at the Edge: Mobile, NPU, and GPU Performance Efficiency Trade-offs Under Sustained Load |
| 2603.22149 | 2026-03-23 | A | Low Latency GNN Accelerator for Quantum Error Correction |
| 2603.21365 | 2026-03-22 | A | TIDE: Token-Informed Depth Execution for Per-Token Early Exit in LLM Inference |
| 2603.19172 | 2026-03-19 | A | DyMoE: Dynamic Expert Orchestration with Mixed-Precision Quantization for Efficient MoE Inference on Edge |
| 2603.19057 | 2026-03-19 | A | Mitigating the Bandwidth Wall via Data-Streaming System-Accelerator Co-Design |
| 2603.17456 | 2026-03-18 | A | Stage-Aware Communication Scheduling for Disaggregated LLM Serving |
| 2603.18046 | 2026-03-17 | A | NanoZK: Privacy-Preserving Verifiable Inference for Large Language Models via Layerwise Zero-Knowledge Proofs |
| 2603.15530 | 2026-03-16 | A | DUET: Disaggregated Hybrid Mamba-Transformer LLMs with Prefill and Decode-Specific Packages |
| 2603.15954 | 2026-03-16 | A | MobileLLM-Flash: Latency-Guided On-Device LLM Design for Industry Scale Deployment |
| 2603.12831 | 2026-03-13 | A | Serving Hybrid LLM Loads with SLO Guarantees Using CPU-GPU Attention Piggybacking |
| 2603.12465 | 2026-03-12 | A | TaxBreak: Unmasking the Hidden Costs of LLM Inference Through Overhead Decomposition |
| 2603.09215 | 2026-03-10 | A | SPAR-K: Scheduled Periodic Alternating Early Exit for Spoken Language Models |
| 2603.07917 | 2026-03-09 | A | SageSched: Efficient LLM Scheduling Confronting Demand Uncertainty and Hybridity |
| 2603.13358 | 2026-03-09 | A | Not All Prefills Are Equal: PPD Disaggregation for Multi-turn LLM Serving |
| 2603.05818 | 2026-03-06 | A | RouteGoT: Node-Adaptive Routing for Cost-Efficient Graph of Thoughts Reasoning |
| 2603.04716 | 2026-03-05 | A | SLO-Aware Compute Resource Allocation for Prefill-Decode Disaggregated LLM Inference |
| 2603.05540 | 2026-03-04 | A | Attention Meets Reachability: Structural Equivalence and Efficiency in Grammar-Constrained LLM Decoding |
| 2603.02599 | 2026-03-03 | A | SUN: Shared Use of Next-token Prediction for Efficient Multi-LLM Disaggregated Serving |
| 2603.06664 | 2026-03-02 | A | Accelerating Video Generation Inference with Sequential-Parallel 3D Positional Encoding Using a Global Time Index |
| 2603.01058 | 2026-03-01 | A | TriMoE: Augmenting GPU with AMX-Enabled CPU and DIMM-NDP for High-Throughput MoE Inference via Offloading |
| 2602.23036 | 2026-02-26 | A | LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructure |
| 2602.21477 | 2026-02-25 | A | Pancake: Hierarchical Memory System for Multi-Agent LLM Serving |
| 2602.18755 | 2026-02-21 | A | DualScale: Energy-Efficient Disaggregated LLM Serving via Phase-Aware Placement and DVFS |
| 2602.18568 | 2026-02-20 | A | RPU -- A Reasoning Processing Unit |
| 2602.16603 | 2026-02-18 | A | FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving |
| 2602.14516 | 2026-02-16 | A | Efficient Multi-round LLM Inference over Disaggregated Serving |
| 2602.14393 | 2026-02-16 | A | Scope: A Scalable Merged Pipeline Framework for Multi-Chip-Module NN Accelerators |
| 2602.11808 | 2026-02-12 | A | Deep Kernel Fusion for Transformers |
| 2602.10729 | 2026-02-11 | A | BOute: Cost-Efficient LLM Serving with Heterogeneous LLMs and GPUs via Multi-Objective Bayesian Optimization |
| 2602.11235 | 2026-02-11 | A | MTFM: A Scalable and Alignment-free Foundation Model for Industrial Recommendation in Meituan |
| 2602.10940 | 2026-02-11 | A | FastUSP: A Multi-Level Collaborative Acceleration Framework for Distributed Diffusion Model Inference |
| 2602.09721 | 2026-02-10 | A | Revealing the Challenges of Attention-FFN Disaggregation for Modern MoE Models and Hardware Systems |
| 2602.08722 | 2026-02-09 | A | QUOKA: Query-Oriented KV Selection For Efficient LLM Prefill |
| 2602.05765 | 2026-02-05 | A | RL-VLA$^3$: A Flexible and Asynchronous Reinforcement Learning Framework for VLA Training |
| 2602.02987 | 2026-02-03 | A | Large-Scale LLM Inference with Heterogeneous Workloads: Prefill-Decode Contention and Asymptotically Optimal Control |
| 2602.03295 | 2026-02-03 | A | POP: Prefill-Only Pruning for Efficient Large Model Inference |
| 2602.01518 | 2026-02-02 | A | Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection |
| 2602.00397 | 2026-01-30 | A | Fast Forward: Accelerating LLM Prefill with Predictive FFN Sparsity |
| 2602.11192 | 2026-01-30 | A | MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models |
| 2601.22779 | 2026-01-30 | A | Streaming Speech Recognition with Decoder-Only Large Language Models and Latency Optimization |
| 2601.20273 | 2026-01-28 | A | SwiftFusion: Scalable Sequence Parallelism for Distributed Inference of Diffusion Transformers on GPUs |
| 2601.06790 | 2026-01-11 | A | SecMoE: Communication-Efficient Secure MoE Inference via Select-Then-Compute |
| 2601.05047 | 2026-01-08 | A | Challenges and Research Directions for Large Language Model Inference Hardware |
| 2601.03992 | 2026-01-07 | A | A Scheduling Framework for Efficient MoE Inference on Edge GPU-NDP Systems |
| 2601.03043 | 2026-01-06 | A | Lil: Less is Less When Applying Post-Training Sparse-Attention Algorithms in Long-Decode Stage |
| 2601.11589 | 2026-01-04 | A | LAPS: A Length-Aware-Prefill LLM Serving System |
| 2512.23379 | 2025-12-29 | A | SoulX-FlashTalk: Real-Time Infinite Streaming of Audio-Driven Avatars via Self-Correcting Bidirectional Distillation |
| 2512.22560 | 2025-12-27 | A | RollArt: Disaggregated Multi-Task Agentic RL Training at Scale |
| 2512.22066 | 2025-12-26 | A | Prefill vs. Decode Bottlenecks: SRAM-Frequency Tradeoffs and the Memory-Bandwidth Ceiling |
| 2512.18674 | 2025-12-21 | A | Remoe: Towards Efficient and Low-Cost MoE Inference in Serverless Computing |
| 2512.18273 | 2025-12-20 | A | Evolutionary BP+OSD Decoding for Low-Latency Quantum Error Correction |
| 2512.16473 | 2025-12-18 | A | Efficient CPU-GPU Collaborative Inference for MoE-based LLMs on Memory-Limited Systems |
| 2512.16134 | 2025-12-18 | A | Staggered Batch Scheduling: Co-optimizing Time-to-First-Token and Throughput for High-Efficiency LLM Inference |
| 2512.12928 | 2025-12-15 | A | ProServe: Unified Multi-Priority Request Scheduling for LLM Serving |
| 2512.13525 | 2025-12-15 | A | Janus: Disaggregating Attention and Experts for Scalable MoE Inference |
| 2512.12990 | 2025-12-15 | A | SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints for Efficient MoE Inference |
| 2512.07898 | 2025-12-05 | A | MARINE: Theoretical Optimization and Design for Multi-Agent Recursive IN-context Enhancement |
| 2512.03416 | 2025-12-03 | A | TokenScale: Timely and Accurate Autoscaling for Disaggregated LLM Serving with Token Velocity |
| 2512.02281 | 2025-12-01 | A | Trinity: Disaggregating Vector Search from Prefill-Decode Disaggregation in LLM Serving |
| 2511.23113 | 2025-11-28 | A | db-SP: Accelerating Sparse Attention for Visual Generative Models with Dual-Balanced Sequence Parallelism |
| 2511.23404 | 2025-11-28 | A | LFM2 Technical Report |
| 2511.21862 | 2025-11-26 | A | OOCO: Latency-disaggregated Architecture for Online-Offline Co-locate LLM Serving |
| 2511.20982 | 2025-11-26 | A | DOPD: A Dynamic PD-Disaggregation Architecture for Maximizing Goodput in LLM Inference Serving |
| 2512.22125 | 2025-11-26 | A | GPU-Virt-Bench: A Comprehensive Benchmarking Framework for Software-Based GPU Virtualization Systems |
| 2511.18868 | 2025-11-24 | A | KernelBand: Steering LLM-based Kernel Optimization via Hardware-Aware Multi-Armed Bandits |
| 2511.15950 | 2025-11-20 | A | A Scalable NorthPole System with End-to-End Vertical Integration for Low-Latency and Energy-Efficient LLM Inference |
| 2511.15503 | 2025-11-19 | A | DCC: Data-Centric Compilation of Machine Learning Kernels for Processing-In-Memory Architectures |
| 2511.12056 | 2025-11-15 | A | PipeDiT: Accelerating Diffusion Transformers in Video Generation with Task Pipelining and Model Decoupling |
| 2511.10054 | 2025-11-13 | A | BuddyMoE: Exploiting Expert Redundancy to Accelerate Memory-Constrained Mixture-of-Experts Inference |
| 2511.10633 | 2025-11-13 | A | Impacts of Decoder Latency on a Utility-Scale Quantum Computer Architecture |
| 2511.10333 | 2025-11-13 | A | EDGC: Entropy-driven Dynamic Gradient Compression for Efficient LLM Training |
| 2511.07876 | 2025-11-11 | A | LoopLLM: Transferable Energy-Latency Attacks in LLMs via Repetitive Generation |
| 2511.06247 | 2025-11-09 | A | Optimizing Long-context LLM Serving via Fine-grained Sequence Parallelism |
| 2511.00807 | 2025-11-02 | A | FREESH: Fair, Resource- and Energy-Efficient Scheduling for LLM Serving on Heterogeneous GPUs |
| 2510.27583 | 2025-10-31 | A | AMD MI300X GPU Performance Analysis |
| 2510.26730 | 2025-10-30 | A | ExpertFlow: Adaptive Expert Scheduling and Memory Coordination for Efficient MoE Inference |
| 2510.14392 | 2025-10-16 | A | FairBatching: Fairness-Aware Batch Formation for LLM Inference |
| 2511.07422 | 2025-10-16 | A | From Attention to Disaggregation: Tracing the Evolution of LLM Inference |
| 2510.14211 | 2025-10-16 | A | LiteStage: Latency-aware Layer Skipping for Multi-stage Reasoning |
| 2510.13668 | 2025-10-15 | A | STAR: Decode-Phase Rescheduling for LLM Inference |
| 2510.08544 | 2025-10-09 | A | SPAD: Specialized Prefill and Decode Hardware for Disaggregated LLM Inference |
| 2510.08055 | 2025-10-09 | A | From Tokens to Layers: Redefining Stall-Free Scheduling for MoE Serving with Layered Prefill |
| 2510.05632 | 2025-10-07 | A | Systematic Exploration of Multi-core Architectures for Efficient LLM Serving using WaferAI-SIM |
| 2510.06126 | 2025-10-07 | A | lm-Meter: Unveiling Runtime Inference Latency for On-Device Language Models |
| 2510.15926 | 2025-10-03 | A | TeLLMe v2: An Efficient End-to-End Ternary LLM Prefill and Decode Accelerator with Table-Lookup Matmul on Edge FPGAs |
| 2509.25919 | 2025-09-30 | A | Accelerating LLM Inference with Precomputed Query Storage |
| 2509.24381 | 2025-09-29 | A | RServe: Overlapping Encoding and Prefill for Efficient LMM Inference |
| 2510.03283 | 2025-09-28 | A | MACE: A Hybrid LLM Serving System with Colocated SLO-aware Continuous Retraining Alignment |
| 2509.23638 | 2025-09-28 | A | LayerScope: Predictive Cross-Layer Scheduling for Efficient Multi-Batch MoE Inference on Legacy Servers |
| 2509.23384 | 2025-09-27 | A | A Predictive and Synergistic Two-Layer Scheduling Framework for LLM Serving |
| 2509.20971 | 2025-09-25 | A | i-LAVA: Insights on Low Latency Voice-2-Voice Architecture for Agents |
| 2509.19781 | 2025-09-24 | A | Faster, Smaller, and Smarter: Task-Aware Expert Merging for Online MoE Inference |
| 2509.17357 | 2025-09-22 | A | Cronus: Efficient LLM inference on Heterogeneous GPU Clusters via Partially Disaggregated Prefill |
| 2509.17542 | 2025-09-22 | A | Disaggregated Prefill and Decoding Inference System for Large Language Model Serving on Multi-Vendor GPUs |
| 2509.12993 | 2025-09-16 | A | HPIM: Heterogeneous Processing-In-Memory-based Accelerator for Large Language Models Inference |
| 2509.08342 | 2025-09-10 | A | Accelerating Mixture-of-Expert Inference with Adaptive Expert Split Mechanism |
| 2509.08182 | 2025-09-09 | A | XML Prompting as Grammar-Constrained Interaction: Fixed-Point Semantics, Convergence Guarantees, and Human-AI Protocols |
| 2509.06362 | 2025-09-08 | A | MaaSO: SLO-aware Orchestration of Heterogeneous Model Instances for MaaS |
| 2509.04827 | 2025-09-05 | A | VoltanaLLM: Energy-Efficient and SLO-Aware Disaggregated LLM Serving via Adaptive Frequency Control and State-Space Routing |
| 2509.03954 | 2025-09-04 | A | LATTE: A Decoding Architecture for Quantum Computing with Temporal and Spatial Scalability |
| 2509.04467 | 2025-08-29 | A | PDTrim: Targeted Pruning for Prefill-Decode Disaggregation in Inference |
| 2508.20274 | 2025-08-27 | A | Predictable LLM Serving on GPU Clusters |
| 2508.19559 | 2025-08-27 | A | Taming the Chaos: Coordinated Autoscaling for Heterogeneous and Disaggregated LLM Inference |
| 2508.17892 | 2025-08-25 | A | ILRe: Intermediate Layer Retrieval for Context Compression in Causal Language Models |
| 2508.17627 | 2025-08-25 | A | The Evolution of Thought: Tracking LLM Overthinking via Reasoning Dynamics Analysis |
| 2508.16449 | 2025-08-22 | A | GreenLLM: SLO-Aware Dynamic Frequency Scaling for Energy-Efficient LLM Serving |
| 2508.15919 | 2025-08-21 | A | HFX: Joint Design of Algorithms and Systems for Multi-SLO Serving and Fast Scaling |
| 2508.14544 | 2025-08-20 | A | Adaptively Robust LLM Inference Optimization under Prediction Uncertainty |
| 2508.12851 | 2025-08-18 | A | DanceMoE: Collaborative MoE Inference at the Edge via Activation-Aware Expert Placement |
| 2508.11269 | 2025-08-15 | A | Inference performance evaluation for LLMs on edge devices with a novel benchmarking framework and metric |
| 2508.09035 | 2025-08-12 | A | P/D-Device: Disaggregated Large Language Model between Cloud and Devices |
| 2508.08531 | 2025-08-12 | A | Profiling Large Language Model Inference on Apple Silicon: A Quantization Perspective |
| 2508.08446 | 2025-08-11 | A | OverFill: Two-Stage Models for Efficient Language Model Decoding |
| 2508.07252 | 2025-08-10 | A | Tasa: Thermal-aware 3D-Stacked Architecture Design with Bandwidth Sharing for LLM Inference |
| 2508.07329 | 2025-08-10 | A | Efficient Edge LLMs Deployment via HessianAware Quantization and CPU GPU Collaborative |
| 2508.06978 | 2025-08-09 | A | SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency |
| 2508.06024 | 2025-08-08 | A | EC2MoE: Adaptive End-Cloud Pipeline Collaboration Enabling Scalable Mixture-of-Experts Inference |
| 2508.01989 | 2025-08-04 | A | Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving |
| 2508.01498 | 2025-08-02 | A | ShrutiSense: Microtonal Modeling and Correction in Indian Classical Music |
| 2507.18006 | 2025-07-24 | A | Unlock the Potential of Fine-grained LLM Serving via Dynamic Module Scaling |
| 2507.17120 | 2025-07-23 | A | BucketServe: Bucket-Based Dynamic Batching for Smart and Efficient LLM Inference Serving |
| 2507.17511 | 2025-07-23 | A | Accelerating Parallel Diffusion Model Serving with Residual Compression |
| 2507.14000 | 2025-07-18 | A | Photonic Fabric Platform for AI Accelerators |
| 2507.17769 | 2025-07-17 | A | PolyServe: Efficient Multi-SLO Serving at Scale |
| 2507.10150 | 2025-07-14 | A | Past-Future Scheduler for LLM Serving under SLA Guarantees |
| 2507.09612 | 2025-07-13 | A | Inter2Former: Dynamic Hybrid Attention for Efficient High-Precision Interactive |
| 2507.07996 | 2025-07-10 | A | Skip a Layer or Loop it? Test-Time Depth Adaptation of Pretrained LLMs |
| 2507.06608 | 2025-07-09 | A | Nexus:Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving |
| 2507.04734 | 2025-07-07 | A | Low-Latency Software Polar Encoders and Decoders for Short Blocklengths |
| 2507.04610 | 2025-07-07 | A | any4: Learned 4-bit Numeric Representation for LLMs |
| 2507.02135 | 2025-07-02 | A | Dissecting the Impact of Mobile DVFS Governors on LLM Inference Performance and Energy Efficiency |
| 2506.22950 | 2025-06-28 | A | Infinite Sampling: Efficient and Stable Grouped RL Training for Large Language Models |
| 2506.22033 | 2025-06-27 | A | SiPipe: Bridging the CPU-GPU Utilization Gap for Efficient Pipeline-Parallel LLM Inference |
| 2506.19677 | 2025-06-24 | A | Adaptive Request Scheduling for CodeLLM Serving with SLA Guarantees |
| 2506.12708 | 2025-06-15 | A | Serving Large Language Models on Huawei CloudMatrix384 |
| 2506.10470 | 2025-06-12 | A | TD-Pipe: Temporally-Disaggregated Pipeline Parallelism Architecture for High-Throughput LLM Inference |
| 2506.08842 | 2025-06-10 | A | STI-SNN: A 0.14 GOPS/W/PE Single-Timestep Inference FPGA-based SNN Accelerator with Algorithm and Hardware Co-Design |
| 2506.05508 | 2025-06-05 | A | Beyond the Buzz: A Pragmatic Take on Inference Disaggregation |
| 2505.23022 | 2025-05-29 | A | Scorpio: Serving Right Requests at the Right Time for Heterogeneous SLOs in LLM Inference |
| 2505.20600 | 2025-05-27 | A | InstGenIE: Generative Image Editing Made Efficient with Mask-aware Caching and Scheduling |
| 2505.20839 | 2025-05-27 | A | FireQ: Fast INT4-FP8 Kernel and RoPE-aware Quantization for LLM Inference Acceleration |
| 2505.19342 | 2025-05-25 | A | ASTRA: Communication-Efficient Acceleration for Multi-Device Transformer Inference |
| 2505.17420 | 2025-05-23 | A | DASH: Input-Aware Dynamic Layer Skipping for Efficient LLM Inference with Markov Decision Policies |
| 2505.16502 | 2025-05-22 | A | Recursive Offloading for LLM Serving in Multi-tier Networks |
| 2505.16056 | 2025-05-21 | A | Not All Models Suit Expert Offloading: On Local Routing Consistency of Mixture-of-Expert Models |
| 2505.13949 | 2025-05-20 | A | FlashThink: An Early Exit Method For Efficient Reasoning |
| 2505.14864 | 2025-05-20 | A | Balanced and Elastic End-to-end Training of Dynamic LLMs |
| 2507.18454 | 2025-05-19 | A | Sandwich: Joint Configuration Search and Hot-Switching for Efficient CPU LLM Serving |
| 2505.12658 | 2025-05-19 | A | HydraInfer: Hybrid Disaggregated Scheduling for Multimodal Large Language Model Serving |
| 2505.11916 | 2025-05-17 | A | Arrow: Adaptive Scheduling Mechanisms for Disaggregated LLM Inference Architecture |
| 2505.05950 | 2025-05-09 | A | FloE: On-the-Fly MoE Inference on Memory-constrained GPU |
| 2505.02533 | 2025-05-05 | A | Large Language Model Partitioning for Low-Latency Inference at the Edge |
| 2504.20922 | 2025-04-29 | A | DYNAMAX: Dynamic computing for Transformers and Mamba based architectures |
| 2504.20828 | 2025-04-29 | A | Ascendra: Dynamic Request Prioritization for Efficient LLM Serving |
| 2504.19516 | 2025-04-28 | A | Boosting LLM Serving through Spatial-Temporal GPU Resource Sharing |
| 2505.00025 | 2025-04-25 | A | A Method for the Architecture of a Medical Vertical Large Language Model Based on Deepseek R1 |
| 2504.18154 | 2025-04-25 | A | EcoServe: Enabling Cost-effective LLM Serving with Proactive Intra- and Inter-Instance Orchestration |
| 2504.17376 | 2025-04-24 | A | On-Device Qwen2.5: Efficient LLM Inference with Model Compression and Hardware Acceleration |
| 2504.17584 | 2025-04-24 | A | CHIME: A Case for Efficient Long-Context Attention-FC Disaggregated Inference with DIMM-PIM |
| 2504.20068 | 2025-04-24 | A | JITServe: SLO-aware LLM Serving with Imprecise Request Information |
| 2504.16266 | 2025-04-22 | A | TeLLMe: An Energy-Efficient Ternary LLM Accelerator for Prefilling and Decoding on Edge FPGAs |
| 2504.15895 | 2025-04-22 | A | Dynamic Early Exit in Reasoning Models |
| 2504.15610 | 2025-04-22 | A | Fine-Tuning a 7B Advisor on Free-Tier GPUs: An Adapter-Handoff Recipe and a Synthetic-Data Reliability Caution |
| 2504.14489 | 2025-04-20 | A | Towards High-Goodput LLM Serving with Prefill-decode Multiplexing |
| 2504.15302 | 2025-04-17 | A | RAGDoll: Efficient Offloading-based Online RAG System on a Single GPU |
| 2504.10724 | 2025-04-14 | A | HELIOS: Adaptive Model And Early-Exit Selection for Efficient LLM Inference Serving |
| 2504.09285 | 2025-04-12 | A | DynaServe: Unified and Elastic Execution for Dynamic Disaggregated LLM Serving |
| 2504.09345 | 2025-04-12 | A | MoE-Lens: Towards the Hardware Limit of High-Throughput MoE LLM Serving Under Resource Constraints |
| 2504.05897 | 2025-04-08 | A | HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference |
| 2504.02658 | 2025-04-03 | A | MiLo: Efficient Quantized MoE Inference with Mixture of Low-Rank Compensators |
| 2504.02263 | 2025-04-03 | A | MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism |
| 2503.20552 | 2025-03-26 | A | Injecting Adrenaline into LLM Serving: Boosting Resource Utilization and Throughput via Attention Disaggregation |
| 2503.16893 | 2025-03-21 | A | Improving the End-to-End Efficiency of Offline Inference for Multi-LLM Applications Based on Sampling and Simulation |
| 2503.09716 | 2025-03-12 | A | MoE-Gen: High-Throughput MoE Inference on a Single GPU with Module-Based Batching |
| 2503.09304 | 2025-03-12 | A | Priority-Aware Preemptive Scheduling for Mixed-Priority Workloads in MoE Inference |
| 2503.05248 | 2025-03-07 | A | Optimizing LLM Inference Throughput via Memory-aware and SLA-constrained Dynamic Batching |
| 2503.04253 | 2025-03-06 | A | ADOR: A Design Exploration Framework for LLM Serving with Enhanced Latency and Throughput |
| 2503.04398 | 2025-03-06 | A | Semantic Parallelism: Redefining Efficient MoE Inference via Model-Data Co-Scheduling |
| 2502.19913 | 2025-02-27 | A | SkipPipe: Partial and Reordered Pipelining Framework for Training LLMs in Heterogeneous Networks |
| 2502.15524 | 2025-02-21 | A | HydraServe: Minimizing Cold Start Latency for Serverless LLM Serving in Public Clouds |
| 2502.12444 | 2025-02-18 | A | SparAMX: Accelerating Compressed LLMs Token Generation on AMX-powered CPUs |
| 2502.09334 | 2025-02-13 | A | ThunderServe: High-performance and Cost-efficient LLM Serving in Cloud Environments |
| 2502.08182 | 2025-02-12 | A | Memory Offloading for Large Language Model Inference with Latency SLO Guarantees |
| 2502.07903 | 2025-02-11 | A | HexGen-2: Disaggregated Generative Inference of LLMs in Heterogeneous Environment |
| 2502.07578 | 2025-02-11 | A | PIM Is All You Need: A CXL-Enabled GPU-Free System for Large Language Model Inference |
| 2502.06736 | 2025-02-10 | A | Low-power Spike-based Wearable Analytics on RRAM Crossbars |
| 2502.06888 | 2025-02-09 | A | Klotski: Efficient Mixture-of-Expert Inference via Expert-Aware Multi-Batch Pipeline |
| 2502.05111 | 2025-02-07 | A | Flexible and Efficient Grammar-Constrained Decoding |
| 2502.05370 | 2025-02-07 | A | Taming Latency-Memory Trade-Off in MoE-Based LLM Serving via Fine-Grained Expert Offloading |
| 2502.03589 | 2025-02-05 | A | HACK: Homomorphic Acceleration via Compression of the Key-Value Cache for Disaggregated LLM Inference |
| 2502.00722 | 2025-02-02 | A | Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs |
| 2501.17644 | 2025-01-29 | A | Efficient Stochastic Polar Decoder With Correlated Stochastic Computing |
| 2501.15383 | 2025-01-26 | A | Qwen2.5-1M Technical Report |
| 2501.11006 | 2025-01-19 | A | GREEN-CODE: Learning to Optimize Energy Efficiency in LLM-based Code Generation |
| 2501.14808 | 2025-01-15 | A | HyGen: Efficient LLM Serving via Elastic Online-Offline Request Co-location |
| 2501.08090 | 2025-01-14 | A | Hierarchical Autoscaling for Large Language Model Serving with Chiron |
| 2501.14794 | 2025-01-11 | A | Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference |
| 2501.05313 | 2025-01-09 | A | Optimizing Distributed Deployment of Mixture-of-Experts Model Inference in Serverless Computing |
| 2412.20993 | 2024-12-30 | A | Efficiently Scaling LLM Reasoning with Certaindex |
| 2412.20322 | 2024-12-29 | A | GreenLLM: Disaggregating Large Language Model Serving on Heterogeneous GPUs for Lower Carbon Emissions |
| 2412.20501 | 2024-12-29 | A | TokenRing: An Efficient Parallelism Framework for Infinite-Context LLMs via Bidirectional Communication |
| 2412.18695 | 2024-12-24 | A | TimelyLLM: Segmented LLM Serving System for Time-sensitive Robotic Applications |
| 2412.18169 | 2024-12-24 | A | KunServe: Parameter-centric Memory Management for Efficient Memory Overloading Handling in LLM Serving |
| 2412.17348 | 2024-12-23 | A | ORIGAMI: A generative transformer architecture for predictions from semi-structured data |
| 2412.14219 | 2024-12-18 | A | A Survey on Inference Optimization Techniques for Mixture of Experts Models |
| 2501.10375 | 2024-12-16 | A | DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference |
| 2412.04504 | 2024-12-03 | A | Multi-Bin Batching for Increasing LLM Inference Throughput |
| 2412.01455 | 2024-12-02 | A | Early Exit Is a Natural Capability in Transformer-based Models: An Empirical Study on Early Exit without Joint Optimization |
| 2411.17651 | 2024-11-26 | A | APEX: An Extensible and Dynamism-Aware Simulator for Automated Parallel Execution in LLM Serving |
| 2411.11217 | 2024-11-18 | A | MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs |
| 2411.08982 | 2024-11-13 | A | Lynx: Enabling Efficient MoE Inference through Dynamic Batch-Aware Expert Selection |
| 2411.06364 | 2024-11-10 | A | EconoServe: Maximizing Multi-Resource Utilization with SLO Guarantees in LLM Serving |
| 2411.02829 | 2024-11-05 | A | CE-CoLLM: Efficient and Adaptive Large Language Models Through Cloud-Edge Collaboration |
| 2411.02355 | 2024-11-04 | A | "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization |
| 2411.02359 | 2024-11-04 | A | DeeR-VLA: Dynamic Inference of Multimodal Large Language Models for Efficient Robot Execution |
| 2411.01738 | 2024-11-04 | A | xDiT: an Inference Engine for Diffusion Transformers (DiTs) with Massive Parallelism |
| 2411.01433 | 2024-11-03 | A | HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference |
| 2410.21267 | 2024-10-28 | A | Optimizing Puncturing Patterns of 5G NR LDPC Codes for Few-Iteration Decoding |
| 2410.18952 | 2024-10-24 | A | Dynamic Vocabulary Pruning in Early-Exit LLMs |
| 2410.18038 | 2024-10-23 | A | POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference |
| 2410.17954 | 2024-10-23 | A | ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling |
| 2410.17043 | 2024-10-22 | A | Optimizing Mixture-of-Experts Inference Time Combining Model Deployment and Communication Scheduling |
| 2410.15008 | 2024-10-19 | A | IANUS: Integrated Accelerator based on NPU-PIM Unified Memory System |
| 2410.14257 | 2024-10-18 | A | Revisiting Service Level Objectives and System Level Metrics in Large Language Model Serving |
| 2410.14655 | 2024-10-18 | A | Bridging the Training-Inference Gap in LLMs by Leveraging Self-Generated Tokens |
| 2410.13461 | 2024-10-17 | A | Progressive Mixed-Precision Decoding for Efficient LLM Inference |
| 2410.12513 | 2024-10-16 | A | FiRST: Finetuning Router-Selective Transformers for Input-Adaptive Latency Reduction |
| 2410.12247 | 2024-10-16 | A | EPS-MoE: Expert Pipeline Scheduler for Cost-Efficient MoE Inference |
| 2410.11199 | 2024-10-15 | A | Isambard-AI: a leadership class supercomputer optimised specifically for Artificial Intelligence |
| 2410.02950 | 2024-10-03 | A | LLMCO2: Advancing Accurate Carbon Footprint Prediction for LLM Inferences |
| 2409.18713 | 2024-09-27 | A | Decoding Complexity-Rate-Quality Pareto-Front for Adaptive VVC Streaming |
| 2409.15104 | 2024-09-23 | A | PEACE: Preemptive and Efficient Cluster Scheduling for LLM Inference with Mixed Prompts |
| 2409.14961 | 2024-09-23 | A | UELLM: A Unified and Efficient Approach for LLM Inference Serving |
| 2409.01141 | 2024-09-02 | A | Duplex: A Device for Large Language Models with Mixture of Experts, Grouped Query Attention, and Continuous Batching |
| 2408.14906 | 2024-08-27 | A | Writing in the Margins: Better Inference Pattern for Long Context Retrieval |
| 2408.13510 | 2024-08-24 | A | Intelligent Router for LLM Workloads: Improving Performance Through Workload-Aware Load Balancing |
| 2408.10284 | 2024-08-19 | A | AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference |
| 2408.08147 | 2024-08-15 | A | P/D-Serve: Serving Disaggregated Large Language Model at Scale |
| 2408.07326 | 2024-08-14 | A | LPU: A Latency-Optimized and Highly Scalable Processor for Large Language Model Inference |
| 2408.00008 | 2024-07-23 | A | ScaleLLM: A Resource-Frugal LLM Serving Framework by Optimizing End-to-End Efficiency |
| 2407.15516 | 2024-07-22 | A | Attention Is All You Need But You Don't Need All Of It For Inference of Large Language Models |
| 2407.14645 | 2024-07-19 | A | Performance Modeling and Workload Analysis of Distributed Large Language Model Training and Inference |
| 2407.13885 | 2024-07-18 | A | Attention in SRAM on Tenstorrent Grayskull |
| 2407.13947 | 2024-07-18 | A | Event-Triggered Reinforcement Learning Based Joint Resource Allocation for Ultra-Reliable Low-Latency V2X Communications |
| 2407.10960 | 2024-07-15 | A | Fast Matrix Multiplications for Lookup Table-Quantized LLMs |
| 2407.00110 | 2024-06-27 | A | Chat AI: A Seamless Slurm-Native Solution for HPC-Based Services |
| 2407.00079 | 2024-06-24 | A | Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving |
| 2406.13511 | 2024-06-19 | A | Slice-Level Scheduling for High Throughput and Load Balanced LLM Serving |
| 2406.07846 | 2024-06-12 | A | DualVC 3: Leveraging Language Model Generated Pseudo Context for End-to-end Low Latency Streaming Voice Conversion |
| 2407.00047 | 2024-06-05 | A | Queue management for slo-oriented large language model serving |
| 2406.03243 | 2024-06-05 | A | Llumnix: Dynamic Scheduling for Large Language Model Serving |
| 2406.00059 | 2024-05-29 | A | Conveyor: Efficient Tool-aware LLM Serving with Tool Partial Execution |
| 2405.14636 | 2024-05-23 | A | PerLLM: Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services |
| 2405.14430 | 2024-05-23 | A | PipeFusion: Patch-level Pipeline Parallelism for Diffusion Transformers Inference |
| 2405.11299 | 2024-05-18 | A | The CAP Principle for LLM Serving: A Survey of Long-Context Large Language Model Serving |
| 2405.10480 | 2024-05-17 | A | Lean Attention: Hardware-Aware Scalable Attention Mechanism for the Decode-Phase of Transformers |
| 2405.07140 | 2024-05-12 | A | Edge Intelligence Optimization for Large Language Model Inference with Batching and Quantization |
| 2405.06856 | 2024-05-11 | A | Aladdin: Joint Placement and Scaling for SLO-Aware LLM Serving |
| 2407.00023 | 2024-05-08 | A | Preble: Efficient Distributed Prompt Scheduling for LLM Serving |
| 2405.03252 | 2024-05-06 | A | A Universal List Decoding Algorithm with Application to Decoding of Polar Codes |
| 2404.09526 | 2024-04-15 | A | LoongServe: Efficiently Serving Long-Context Large Language Models with Elastic Sequence Parallelism |
| 2404.06954 | 2024-04-10 | A | Accelerating Inference in Large Language Models with a Unified Layer Skipping Strategy |
| 2404.02015 | 2024-04-02 | A | MuxServe: Flexible Spatial-Temporal Multiplexing for Multiple LLM Serving |
| 2403.16863 | 2024-03-25 | A | SIP: Autotuning GPU Native Schedules via Stochastic Instruction Perturbation |
| 2406.08491 | 2024-03-20 | A | FPGA-based Distributed Union-Find Decoder for Surface Codes |
| 2403.02310 | 2024-03-04 | A | Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve |
| 2401.14361 | 2024-01-25 | A | MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache |
| 2401.09670 | 2024-01-18 | A | DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving |
| 2401.07886 | 2024-01-15 | A | Learned Best-Effort LLM Serving |
| 2401.05700 | 2024-01-11 | A | R-BI: Regularized Batched Inputs enhance Incremental Decoding Framework for Low-Latency Simultaneous Speech Translation |
| 2401.03868 | 2024-01-08 | A | FlightLLM: Efficient Large Language Model Inference with a Complete Mapping Flow on FPGAs |
| 2401.00588 | 2023-12-31 | A | Fairness in Serving Large Language Models |
| 2312.06440 | 2023-12-11 | A | Towards A Flexible Accuracy-Oriented Deep Learning Module Inference Latency Prediction Framework for Adaptive Optimization Algorithms |
| 2312.05516 | 2023-12-09 | A | Stateful Large Language Model Serving with Pensieve |
| 2312.04916 | 2023-12-08 | A | EE-LLM: Large-Scale Training and Inference of Early-Exit Large Language Models with 3D Parallelism |
| 2312.04985 | 2023-12-08 | A | SparQ Attention: Bandwidth-Efficient LLM Inference |
| 2310.18581 | 2023-10-28 | A | Accelerating LLaMA Inference by Enabling Intermediate Layer Decoding via Instruction Tuning with LITE |
| 2310.11750 | 2023-10-18 | A | Min-max Decoding Error Probability Optimization in RIS-Aided Hybrid TDMA-NOMA Networks |
| 2309.11001 | 2023-09-20 | A | GME: GPU-based Microarchitectural Extensions to Accelerate Homomorphic Encryption |
| 2308.16369 | 2023-08-31 | A | SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills |
| 2308.15949 | 2023-08-30 | A | Latency-aware Unified Dynamic Networks for Efficient Image Recognition |
| 2308.12066 | 2023-08-23 | A | Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference |
| 2306.14393 | 2023-06-26 | A | Constraint-aware and Ranking-distilled Token Pruning for Efficient Transformer Inference |
| 2303.06182 | 2023-03-10 | A | Towards MoE Deployment: Mitigating Inefficiencies in Mixture-of-Expert (MoE) Inference |
| 2302.03335 | 2023-02-07 | A | Low-Latency Communication using Delay-Aware Relays Against Reactive Adversaries |
| 2301.12017 | 2023-01-27 | A | Understanding INT4 Quantization for Transformer Models: Latency Speedup, Composability, and Failure Cases |
| 2301.01454 | 2023-01-04 | A | Accurate, Low-latency, Efficient SAR Automatic Target Recognition on FPGA |
| 2211.11760 | 2022-11-21 | A | A Low Latency Adaptive Coding Spiking Framework for Deep Reinforcement Learning |
| 2211.07715 | 2022-10-27 | A | Fast DistilBERT on CPUs |
| 2210.07535 | 2022-10-14 | A | AutoMoE: Heterogeneous Mixture-of-Experts with Adaptive Computation for Efficient Neural Machine Translation |
| 2208.04660 | 2022-08-09 | A | A local pre-decoder to reduce the bandwidth and latency of quantum error correction |
| 2207.07061 | 2022-07-14 | A | Confident Adaptive Language Modeling |
| 2207.07177 | 2022-07-14 | A | Characterizing and Optimizing End-to-End Systems for Private Inference |
| 2207.05022 | 2022-07-11 | A | STI: Turbocharge NLP Inference at the Edge via Elastic Pipelining |
| 2207.00032 | 2022-06-30 | A | DeepSpeed Inference: Enabling Efficient Inference of Transformer Models at Unprecedented Scale |
| 2205.14756 | 2022-05-29 | A | EfficientViT: Multi-Scale Linear Attention for High-Resolution Dense Prediction |
| 2205.12332 | 2022-05-24 | A | Constant Curvature Curve Tube Codes for Low-Latency Analog Error Correction |
| 2205.10034 | 2022-05-20 | A | MoESys: A Distributed and Efficient Mixture-of-Experts Training and Inference System for Internet Services |
| 2205.08857 | 2022-05-18 | A | A Sequence Repetition Node-Based Successive Cancellation List Decoder for 5G Polar Codes: Algorithm and Implementation |
| 2202.10100 | 2022-02-21 | A | Enabling On-Device Smartphone GPU based Training: Lessons Learned |
| 2109.12239 | 2021-09-25 | A | Fast Successive-Cancellation List Flip Decoding of Polar Codes |
| 2109.01955 | 2021-09-05 | A | Iterative Threshold Decoding of Spatially Coupled, Parallel-Concatenated Codes |
| 2102.12103 | 2021-02-24 | A | FIXAR: A Fixed-Point Deep Reinforcement Learning Platform with Quantization-Aware Training and Adaptive Parallelism |
| 2102.12274 | 2021-02-24 | A | A Multi-Objective Optimization Framework for URLLC with Decoding Complexity Constraints |
| 2011.03800 | 2020-11-07 | A | Reducing latency and bandwidth for video streaming using keypoint extraction and digital puppetry |
| 2009.05697 | 2020-09-12 | A | YOLObile: Real-Time Object Detection on Mobile Devices via Compression-Compilation Co-Design |
| 2006.00920 | 2020-06-01 | A | Latency and Reliability Trade-off with Computational Complexity Constraints: OS Decoders and Generalizations |
| 2005.10481 | 2020-05-21 | A | AOWS: Adaptive and optimal network width search with latency constraints |
| 1910.09277 | 2019-10-21 | A | PiBooster: A Light-Weight Approach to Performance Improvements in Page Table Management for Paravirtual Virtual-Machines |
| 1905.08990 | 2019-05-22 | A | MIST: A Novel Training Strategy for Low-latency Scalable Neural Net Decoders |
| 1903.03128 | 2019-03-07 | A | Decoder-in-the-Loop: Genetic Optimization-based LDPC Code Design |
| 1903.02319 | 2019-03-06 | A | In-Band Pilot Overhead in Ultra-Reliable Low Latency Decode and Forward Relaying |
| 1903.01521 | 2019-03-04 | A | Efficient Winograd or Cook-Toom Convolution Kernel Implementation on Widely Used Mobile CPUs |
| 1901.03641 | 2019-01-04 | A | Convolutionally Coded SNR-Adaptive Transmission for Low-Latency Communications |
| 1811.09801 | 2018-11-24 | A | Polar Decoding on Sparse Graphs with Deep Learning |
| 1810.07301 | 2018-10-16 | A | Online Markov Decoding: Lower Bounds and Near-Optimal Approximation Algorithms |
| 1808.01756 | 2018-08-06 | A | A Flip-Syndrome-List Polar Decoder Architecture for Ultra-Low-Latency Communications |
| 1612.02545 | 2016-12-08 | A | A Constituent Codes Oriented Code Construction Scheme for Polar Code-Aim to Reduce the Decoding Latency |
| 1610.00017 | 2016-09-30 | A | On Optimal Latency of Communications |
| 1603.07055 | 2016-03-23 | A | LLR-based Successive-Cancellation List Decoder for Polar Codes with Multi-bit Decision |

### CPU, edge and on-device inference (102)

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.25731 | 2026-12-16 | A | O-MoE: Oblivious Mixture-of-Experts in Confidential LLM Inference |
| 2612.25097 | 2026-12-11 | A | Right Numbers but Wrong Decisions in Medical Foundation Models |
| 2612.09756 | 2026-12-06 | A | Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models |
| 2612.06638 | 2026-12-03 | A | Too Many Paths to Forget: Adaptive Layer Skipping Defeats Unlearning in Vision-Language Models |
| 2612.01682 | 2026-12-01 | A | A Hands-On Introduction to Modern Decoder-Only Transformers |
| 2611.38514 | 2026-11-28 | A | Machine-Checked Grammar-Constrained Decoding |
| 2611.36634 | 2026-11-26 | A | Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models |
| 2611.34084 | 2026-11-25 | A | TaCo: Rethinking Correlation for Visual Tracking on Edge Devices |
| 2611.26339 | 2026-11-19 | A | Sirius-Tiamat: How Small Can a One-Pass Decision Encoder Get Before Its Decisions Change? |
| 2611.13730 | 2026-11-10 | A | Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence |
| 2611.12775 | 2026-11-09 | A | LogCDM: Interpretable Log Anomaly Detection via Behavioral Graph Drift and Adaptive Signal Fusion |
| 2611.12935 | 2026-11-06 | A | Train on prefill, monitor at decode: Using sparse autoencoders for topic monitoring |
| 2611.07558 | 2026-11-05 | A | SKIM: Pruning Large Language Model Agents via Selective Knowledge Informed Masking |
| 2611.07639 | 2026-11-05 | A | Measuring the Marginal Value of Verifier-Based RL Beyond Supervised Fine-Tuning |
| 2610.34582 | 2026-10-25 | A | HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget |
| 2610.27376 | 2026-10-19 | A | Green Light: Carbon-Aware Design of Photonic Transformer Accelerators at the Edge |
| 2610.24854 | 2026-10-17 | A | Learning to Program Retrievals: Composing Search Primitives via Reinforcement Learning |
| 2610.12157 | 2026-10-08 | A | Instance-anchored interaction evidence: Grounding robot plans in human pointing and handling |
| 2610.33007 | 2026-10-07 | A | Knowledge-Guided LLM for Intent-Driven Service Orchestration in Integrated Terrestrial and Non-Terrestrial 6G Networks |
| 2610.08592 | 2026-10-06 | A | CNet: A Complex-Valued Deep Learning Framework with Wirtinger Autodifferentiation and FFT--Hadamard Convolution |
| 2610.02288 | 2026-10-01 | A | AdaptViT: Runtime-Adaptive Vision Transformer Deployment on Custom RISC-V |
| 2609.33614 | 2026-09-27 | A | EAT: Expert Account Tracker for Efficient MoE Inference |
| 2609.27437 | 2026-09-23 | A | Mamba-Family State-Space Model Kernels on a Programmable CGLA |
| 2609.25510 | 2026-09-22 | A | Hill Sampling for Test-Time Scaling: A Simple and Better Alternative to Repeated Sampling, Evolution, and Training |
| 2609.22991 | 2026-09-19 | A | Silent Failures Beyond the 32-Bit Index Range: A Differential Characterization of Large-Tensor Matrix Multiplication in PyTorch's MPS Backend |
| 2609.18110 | 2026-09-16 | A | SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC |
| 2608.27511 | 2026-08-27 | A | eBPF-Based Cybersecurity Mechanisms: A Systematic Literature Review |
| 2608.21157 | 2026-08-21 | A | HIERA: Workload-Aware Planning Across Implementation Spaces for GPU Kernel Optimization |
| 2608.23582 | 2026-08-06 | A | Transformer Accelerator (TFA): A Macro-Op INT8 Hardware Chip for Transformer Inference and Machine Translation |
| 2609.11956 | 2026-08-06 | A | Performance, Efficiency and Collapse -- Advantages and Challenges in Offline Post-training of Code LLMs |
| 2608.04355 | 2026-08-05 | A | The Calibration Floor: Format Repair Can Masquerade as Self-Correction at Small-to-Mid Scale |
| 2607.21927 | 2026-07-24 | A | RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention |
| 2607.14147 | 2026-07-14 | A | Breaking Refusal in the First Half: A Mechanistic Study of the Prefill Jailbreak |
| 2606.25366 | 2026-06-24 | A | Reliability-Asymmetric Spacecraft Autonomy: Co-Designing a Capable Learned GNC Stack with a Verified, Adaptation-Aware Runtime Shield |
| 2606.22826 | 2026-06-22 | A | MINCE: Shrinking LLM Evaluation Datasets via Few-Model Monte Carlo Calibration |
| 2606.20128 | 2026-06-18 | A | The Correctness Illusion in LLM-Generated GPU Kernels |
| 2606.00451 | 2026-05-30 | A | ProtStructQA: A Denotation Threshold in Protein Structural Reasoning |
| 2605.23244 | 2026-05-22 | A | Convex Optimization for Alignment and Preference Learning on a Single GPU |
| 2605.07268 | 2026-05-08 | A | From 0-Order Selection to 2-Order Judgment: Combinatorial Hardening Exposes Compositional Failures in Frontier LLMs |
| 2604.20913 | 2026-04-22 | F | FairyFuse: Multiplication-Free LLM Inference on CPUs via Fused Ternary Kernels |
| 2604.17271 | 2026-04-19 | A | HopRank: Self-Supervised LLM Preference-Tuning on Graphs for Few-Shot Node Classification |
| 2603.09216 | 2026-03-10 | A | PIM-SHERPA: Software Method for On-device LLM Inference by Resolving PIM Memory Attribute and Layout Inconsistencies |
| 2603.05904 | 2026-03-06 | A | LUMINA: LLM-Guided GPU Architecture Exploration via Bottleneck Analysis |
| 2603.04782 | 2026-03-05 | A | Unlocking Python's Cores: Hardware Usage and Energy Implications of Removing the GIL |
| 2602.22896 | 2026-02-26 | A | DySL-VLA: Efficient Vision-Language-Action Model Inference via Dynamic-Static Layer-Skipping for Robot Manipulation |
| 2602.03495 | 2026-02-03 | A | DALI: A Workload-Aware Offloading Framework for Efficient MoE Inference on Local PCs |
| 2601.21461 | 2026-01-29 | A | L$^3$: Large Lookup Layers |
| 2602.06063 | 2026-01-27 | A | Mapping Gemma3 onto an Edge Dataflow Architecture |
| 2601.17063 | 2026-01-22 | A | FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement for Mixture-of-Experts Inference on Edge Devices |
| 2601.16238 | 2026-01-21 | A | VibeTensor: System Software for Deep Learning, Fully Generated by AI Agents |
| 2512.06443 | 2025-12-06 | F | Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices |
| 2512.03927 | 2025-12-03 | A | OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE Inference |
| 2512.02550 | 2025-12-02 | A | Sparse Computations in Deep Learning Inference |
| 2511.06770 | 2025-11-10 | A | ASTER: Attention-based Spiking Transformer Engine for Event-driven Reasoning |
| 2510.25979 | 2025-10-29 | A | AttnCache: Accelerating Self-Attention Inference for LLM Prefill via Attention Cache |
| 2510.12357 | 2025-10-14 | A | MoBiLE: Efficient Mixture-of-Experts Inference on Consumer GPU with Mixture of Big Little Experts |
| 2510.04008 | 2025-10-05 | A | RACE Attention: A Strictly Linear-Time Attention Layer for Training on Outrageously Large Contexts |
| 2510.02480 | 2025-10-02 | A | Controlling the Risk of Corrupted Contexts for Language Models via Early-Exiting |
| 2509.26522 | 2025-09-30 | A | Entropy After </Think> for reasoning model early exiting |
| 2509.22832 | 2025-09-26 | A | Efficient Fine-Grained GPU Performance Modeling for Distributed Deep Learning of LLM |
| 2509.07025 | 2025-09-07 | A | 1 bit is all we need: binary normalized neural networks |
| 2508.15036 | 2025-08-20 | A | MoEcho: Exploiting Side-Channel Attacks to Compromise User Privacy in Mixture-of-Experts LLMs |
| 2508.10501 | 2025-08-14 | A | PASS: Probabilistic Agentic Supernet Sampling for Interpretable and Adaptive Chest X-Ray Reasoning |
| 2507.17033 | 2025-07-22 | A | GATEBLEED: Exploiting On-Core Accelerator Power Gating for High Performance & Stealthy Attacks on AI |
| 2507.07247 | 2025-07-09 | A | Attentions Under the Microscope: A Comparative Study of Resource Utilization for Variants of Self-Attention |
| 2506.08520 | 2025-06-10 | A | Plug-and-play linear attention with provable guarantees for training-free image restoration |
| 2505.19349 | 2025-05-25 | A | DECA: A Near-Core LLM Decompression Accelerator Grounded on a 3D Roofline Model |
| 2505.16256 | 2025-05-22 | A | DualComp: End-to-End Learning of a Unified Dual-Modality Lossless Compressor |
| 2505.02309 | 2025-05-05 | A | Optimizing LLMs for Resource-Constrained Environments: A Survey of Model Compression Techniques |
| 2505.07829 | 2025-04-29 | A | Blockbuster, Part 1: Block-level AI Operator Fusion |
| 2504.01806 | 2025-04-02 | A | Quattro: Transformer-Accelerated Iterative Linear Quadratic Regulator Framework for Fast Trajectory Optimization |
| 2503.20384 | 2025-03-26 | A | MoLe-VLA: Dynamic Layer-skipping Vision Language Action Model via Mixture-of-Layers for Efficient Robot Manipulation |
| 2502.10659 | 2025-02-15 | A | Pushing up to the Limit of Memory Bandwidth and Capacity Utilization for Efficient LLM Decoding on Embedded FPGA |
| 2501.14925 | 2025-01-24 | A | Profiling Apple Silicon Performance for ML Training |
| 2412.05225 | 2024-12-06 | A | BEExformer: A Fast Inferencing Binarized Transformer with Early Exits |
| 2411.19542 | 2024-11-29 | A | A dynamic parallel method for performance optimization on hybrid CPUs |
| 2409.10038 | 2024-09-16 | A | On the Diagram of Thought |
| 2409.01075 | 2024-09-02 | A | Vortex: Efficient Sample-Free Dynamic Tensor Program Optimization via Hardware-aware Strategy Space Hierarchization |
| 2408.12022 | 2024-08-21 | A | Understanding Epistemic Language with a Language-augmented Bayesian Theory of Mind |
| 2405.00738 | 2024-04-29 | A | HLSTransform: Energy-Efficient Llama 2 Inference on FPGAs Via High Level Synthesis |
| 2404.09338 | 2024-04-14 | A | Entropy Guided Extrapolative Decoding to Improve Factuality in Large Language Models |
| 2402.16363 | 2024-02-26 | A | LLM Inference Unveiled: Survey and Roofline Model Insights |
| 2402.07033 | 2024-02-10 | A | Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models |
| 2402.02320 | 2024-02-04 | A | Spin: An Efficient Secure Computation Framework with GPU Acceleration |
| 2401.02046 | 2024-01-04 | A | CTC Blank Triggered Dynamic Layer-Skipping for Efficient CTC-based Speech Recognition |
| 2311.00502 | 2023-11-01 | A | Efficient LLM Inference on CPUs |
| 2309.16022 | 2023-09-27 | A | GNNHLS: Evaluating Graph Neural Network Inference via High-Level Synthesis |
| 2304.05494 | 2023-04-11 | A | High-speed turbulent flows towards the exascale: STREAmS-2 porting and performance |
| 2303.18116 | 2023-03-31 | A | Pair Programming with Large Language Models for Sampling and Estimation of Copulas |
| 2208.08088 | 2022-08-17 | A | AutoTSMM: An Auto-tuning Framework for Building High-Performance Tall-and-Skinny Matrix-Matrix Multiplication on CPUs |
| 2207.11293 | 2022-07-22 | A | Receptive Field-based Segmentation for Distributed CNN Inference Acceleration in Collaborative Edge Computing |
| 2206.09593 | 2022-06-20 | A | Quantum AI simulator using a hybrid CPU-FPGA approach |
| 2112.11767 | 2021-12-22 | A | Supporting RISC-V Performance Counters through Performance analysis tools for Linux (Perf) |
| 2111.09547 | 2021-11-18 | A | QGTC: Accelerating Quantized Graph Neural Networks via GPU Tensor Core |
| 2110.10221 | 2021-10-19 | A | The CoRa Tensor Compiler: Compilation for Ragged Tensors with Minimal Padding |
| 2105.10154 | 2021-05-21 | A | ViPNAS: Efficient Video Pose Estimation via Neural Architecture Search |
| 2101.01745 | 2021-01-05 | A | Hardware Acceleration of HPC Computational Flow Dynamics using HBM-enabled FPGAs |
| 2007.09822 | 2020-07-20 | A | UVMBench: A Comprehensive Benchmark Suite for Researching Unified Virtual Memory in GPUs |
| 1909.08006 | 2019-09-17 | A | Leyenda: An Adaptive, Hybrid Sorting Algorithm for Large Scale Data with Limited Memory |
| 1809.07683 | 2018-07-30 | A | AutoAccel: Automated Accelerator Generation and Optimization with Composable, Parallel and Pipeline Architecture |
| 1305.3345 | 2013-05-15 | A | Augmenting Operating Systems With the GPU |
| 1303.2171 | 2013-03-09 | A | CPU and/or GPU: Revisiting the GPU Vs. CPU Myth |

### quantization, low-bit and compression (27)

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.15580 | 2026-11-25 | A | Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows |
| 2611.30130 | 2026-11-23 | A | When Does Optical Context Compression Pay Off? A Decode-Aware Cost Analysis of Reasoning VLMs |
| 2611.09280 | 2026-11-06 | A | An Empirical Study of Issues in GPU Kernel Libraries for LLM Systems |
| 2610.13035 | 2026-10-09 | A | GeoGR: Spatial-Semantic Token Compression and Group Routing for Efficient 3D VLMs |
| 2609.13682 | 2026-09-12 | A | LayerRoute: Adaptive Layer-Skipping with LoRA-Preserved Quality for Efficient LLM Inference |
| 2609.05849 | 2026-09-05 | A | Efficient $C^1$ Bernstein Quasi-Trefftz Discretization for Heterogeneous High-Frequency Helmholtz Problems |
| 2607.12161 | 2026-07-13 | A | Token Reduction Is Not Cost Reduction |
| 2604.25183 | 2026-04-28 | A | Hardware Generation and Exploration of Lookup Table-Based Accelerators for 1.58-bit LLM Inference |
| 2604.18566 | 2026-04-20 | A | Benchmarking System Dynamics AI Assistants: Cloud Versus Local LLMs on CLD Extraction and Discussion |
| 2604.18592 | 2026-03-27 | A | Two-dimensional early exit optimisation of LLM inference |
| 2603.15271 | 2026-03-16 | A | Flash-Unified: A Training-Free and Task-Aware Acceleration Framework for Native Unified Models |
| 2603.07475 | 2026-03-08 | A | A Comparative analysis of Layer-wise Representational Capacity in AR and Diffusion LLMs |
| 2601.21444 | 2026-01-29 | A | APB-V: Accelerating Long-Video Understanding via Sequence-Parallelism-aware Approximate Attention |
| 2511.15098 | 2025-11-19 | A | A Comprehensive Study on Visual Token Redundancy for Discrete Diffusion-based Multimodal Large Language Models |
| 2510.23766 | 2025-10-27 | A | BitSkip: An Empirical Analysis of Quantization and Early Exit Composition in Transformers |
| 2509.25584 | 2025-09-29 | A | Skip-It? Theoretical Conditions for Layer Skipping in Vision-Language Models |
| 2509.16598 | 2025-09-20 | A | PruneCD: Contrasting Pruned Self Model to Improve Decoding Factuality |
| 2509.09679 | 2025-09-11 | A | ButterflyQuant: Ultra-low-bit LLM Quantization through Learnable Orthogonal Butterfly Transforms |
| 2506.12044 | 2025-05-24 | A | Why Do Some Inputs Break Low-Bit LLM Quantization? |
| 2505.11170 | 2025-05-16 | A | Gaussian Weight Sampling for Scalable, Efficient and Stable Pseudo-Quantization Training |
| 2504.01296 | 2025-04-02 | A | ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning |
| 2503.08524 | 2025-03-11 | A | Position-Aware Depth Decay Decoding ($D^3$): Boosting Large Language Model Inference Efficiency |
| 2502.12085 | 2025-02-17 | A | APB: Accelerating Distributed Long-Context Inference by Passing Compressed Context Blocks across GPUs |
| 2502.06155 | 2025-02-10 | A | Efficient-vDiT: Efficient Video Diffusion Transformers With Attention Tile |
| 2409.11424 | 2024-09-12 | A | LlamaF: An Efficient Llama2 Architecture Accelerator on Embedded FPGAs |
| 2409.02423 | 2024-09-04 | A | Accelerating Large Language Model Training with Hybrid GPU-based Compression |
| 2001.00705 | 2020-01-03 | A | Fractional Skipping: Towards Finer-Grained Dynamic CNN Inference |

### attention kernels and architectures (31)

| ID | Date | Level | Title |
|---|---|---|---|
| 2612.03406 | 2026-12-02 | A | MAB-Sparse: Accelerating MLLM Prefill via Modality-Aware Balanced N:M Activation Sparsity |
| 2612.04034 | 2026-12-02 | A | Sequential Stopping Rules for LLM Reasoning |
| 2611.36930 | 2026-11-27 | A | ESEA: Error-Aware Sparse Expert Allocation for Efficient Diffusion MoE Inference |
| 2610.41878 | 2026-10-30 | A | No More Import Errors: Constrained Decoding for Guaranteed Valid Imports in LLM-Generated Tests |
| 2609.32197 | 2026-09-26 | A | SparSP: Exploiting Communication Sparsity for Sequence-Parallel Video DiTs |
| 2608.13987 | 2026-08-14 | A | Nanbeige4.2-3B on Apple Silicon: Fixing Deployment Bugs and Decreasing Looped Transformer Memory Overhead |
| 2607.04461 | 2026-07-05 | A | Flash-BoN: Instant Drafts for Inference-Time Scaling in Diffusion Models |
| 2606.09603 | 2026-06-08 | A | Automated IEP Generation from Traditional Chinese Parent-Teacher Interviews via Corpus-Grounded Feature Diffusion |
| 2606.01838 | 2026-06-01 | A | LayerRoute: Input-Conditioned Adaptive Layer Skipping via LoRA Fine-Tuning for Agentic Language Models |
| 2605.16849 | 2026-05-16 | A | SpaceMoE: Towards Orbital General Intelligence with Distributed Mixture-of-Experts Inference |
| 2605.13076 | 2026-05-13 | A | TruncProof: A Guardrail for LLM-based JSON Generation under Token-Length Constraints |
| 2605.12549 | 2026-05-10 | A | What Happens Before Decoding? Prefill Determines GUI Grounding in VLMs |
| 2604.04233 | 2026-04-05 | A | Precise Robot Command Understanding Using Grammar-Constrained Large Language Models |
| 2603.29068 | 2026-03-30 | A | ARCS: Autoregressive Circuit Synthesis with Topology-Aware Graph Attention and Spec Conditioning |
| 2603.20392 | 2026-03-20 | A | SymCircuit: Bayesian Structure Inference for Tractable Probabilistic Circuits via Entropy-Regularized Reinforcement Learning |
| 2602.07303 | 2026-02-07 | A | KRONE: Scalable LLM-Augmented Log Anomaly Detection via Hierarchical Abstraction |
| 2602.03816 | 2026-02-03 | A | SymPlex: A Structure-Aware Transformer for Symbolic PDE Solving |
| 2601.21938 | 2026-01-29 | A | BookNet: Book Image Rectification via Cross-Page Attention Network |
| 2510.04800 | 2025-10-06 | A | Hybrid Architectures for Language Models: Systematic Analysis and Design Insights |
| 2508.10736 | 2025-08-14 | A | Thinking Inside the Mask: In-Place Prompting in Diffusion LLMs |
| 2507.21526 | 2025-07-29 | A | Accelerating Prefilling via Decoding-time Contribution Sparsity |
| 2507.17618 | 2025-07-23 | A | SimLens for Early Exit in Large Language Models: Eliciting Accurate Latent Predictions with One More Token |
| 2503.20313 | 2025-03-26 | A | TileLink: Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives |
| 2502.14905 | 2025-02-18 | A | Think Inside the JSON: Reinforcement Strategy for Strict LLM Schema Adherence |
| 2502.12214 | 2025-02-17 | A | Zero Token-Driven Deep Thinking in LLMs: Unlocking the Full Potential of Existing Parameters via Cyclic Refinement |
| 2502.07563 | 2025-02-11 | A | LASP-2: Rethinking Sequence Parallelism for Linear Attention and Its Hybrid |
| 2408.12588 | 2024-08-22 | A | Real-Time Video Generation with Pyramid Attention Broadcast |
| 2408.11308 | 2024-08-21 | A | Defending against Jailbreak through Early Exit Generation of Large Language Models |
| 2408.10188 | 2024-08-19 | A | LongVILA: Scaling Long-Context Visual Language Models for Long Videos |
| 2405.06147 | 2024-05-10 | A | State-Free Inference of State-Space Models: The Transfer Function Approach |
| 2402.12419 | 2024-02-19 | A | EBFT: Effective and Block-Wise Fine-Tuning for Sparse LLMs |

### structured / constrained decoding (24)

| ID | Date | Level | Title |
|---|---|---|---|
| 2611.39410 | 2026-11-29 | A | Dora and Dave: Learning to Synthesize Verified Broadcast Algorithms |
| 2610.41511 | 2026-10-30 | A | Specification-Guided Generation for Large Language Models |
| 2610.29749 | 2026-10-21 | A | Metamodel-Guided LLM Decoding for Consistent DSL Generation |
| 2611.31254 | 2026-10-17 | A | The Date You Didn't Set: The System-Prompt Date as a Hidden Variable in LLM Evaluation |
| 2610.22092 | 2026-10-15 | A | Onboard Lightweight LLM Reasoning for Human-Aware Safe UAV Navigation |
| 2610.05323 | 2026-10-04 | A | Grammar-Guided Code Watermarking with Green Temperature |
| 2609.33450 | 2026-09-27 | A | Native Association: Confidence-Aware Human Perception in the Wild with a Foundation VLM |
| 2609.09876 | 2026-09-09 | A | From Pixels to Hierarchical Sequences: Quadtree Mask Encoding for Vision-Language Binary Change Detection |
| 2608.25761 | 2026-08-26 | A | Beam Search, Self-Consistency, and the Limits of Inference-Time Scaling for Grammar-Constrained Text-to-SQL in Small Language Models |
| 2608.10137 | 2026-08-10 | A | The Parser Already Knows: Lightweight Bias Correction in Constrained Decoding |
| 2608.05493 | 2026-08-06 | A | Learning Context-Free Grammars for Grammar-Constrained Decoding via Declarative Agentic Programming with Guarantees |
| 2607.24040 | 2026-07-27 | A | Pointer-Augmented Autoregressive Generation of Patent Claims with Joint Topology and Content Decoding |
| 2607.20492 | 2026-06-11 | A | PhantomFill: When the Form Demands an Answer, Language Models Invent One |
| 2606.09395 | 2026-06-08 | A | Empirical Study for Structured Output Control in LLMs for Software Engineering |
| 2604.23523 | 2026-04-26 | A | Grammar-Constrained Refinement of Safety Operational Rules Using Language in the Loop: What Could Go Wrong |
| 2602.23401 | 2026-02-26 | A | Grammar-Constrained (CFL) Reachability: Subcubic Preprocessing, Indexing Trade-offs, and Structured Decoding Semantics |
| 2602.01090 | 2026-02-01 | A | Hard Constraints Meet Soft Generation: Guaranteed Feasibility for LLM-based Combinatorial Optimization |
| 2510.17883 | 2025-10-18 | A | From Flows to Words: Can Zero-/Few-Shot LLMs Detect Network Intrusions? A Grammar-Constrained, Calibrated Evaluation on UNSW-NB15 |
| 2507.11873 | 2025-07-16 | A | Syntax Repair as Language Intersection |
| 2505.18374 | 2025-05-23 | A | ShIOEnv: A Command Evaluation Environment for Grammar-Constrained Synthesis and Execution Behavior Modeling |
| 2502.01476 | 2025-02-03 | A | Neuro-Symbolic AI for Analytical Solutions of Differential Equations |
| 2405.21047 | 2024-05-31 | A | Grammar-Aligned Decoding |
| 2305.13971 | 2023-05-23 | A | Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning |
| 2106.06228 | 2021-06-11 | A | From Paraphrasing to Semantic Parsing: Unsupervised Semantic Parsing via Synchronous Semantic Decoding |

### architecture, layers, MoE, early exit (22)

| ID | Date | Level | Title |
|---|---|---|---|
| 2611.27738 | 2026-11-20 | A | Average-Depth Variable Execution via Request-Local Token Routing |
| 2610.25908 | 2026-10-19 | A | CALM: Consistency-Aware Logit Masking in Decoding Space for Mitigating Overthinking of Large Reasoning Models |
| 2610.10368 | 2026-10-07 | A | Input-Blind Controls Produce Substantial Oracle Headroom for Layer Programs in Multiple-Choice Evaluation |
| 2610.06848 | 2026-10-05 | A | TranScope: What the Software Hides About LLM Training Data, the Hardware Reveals at Scale, and Accelerators Magnify |
| 2609.01279 | 2026-09-01 | A | Some Emotions Run Deeper: Layer-wise Probing and Causal Intervention in Large Language Models |
| 2608.27963 | 2026-08-28 | A | SABER: Stability-Aware Early Exit for LLM Reasoning via Adversarial Branch Probing |
| 2608.03902 | 2026-08-04 | A | When Efficiency Becomes Fragility: Exploiting Dynamic Routing Vulnerabilities in Adaptive UAV Tracking |
| 2608.01784 | 2026-08-03 | A | REFLEX: Rethinking MoE Inference as Refinement-Aware Compute Allocation in Diffusion Language Models |
| 2607.04819 | 2026-07-06 | A | Layer-Parallel Inference Reduces Encrypted Nonlinear Depth in Transformers |
| 2605.31530 | 2026-05-29 | A | UNISON: A Unified Sound Generation and Editing Framework via Deep LLM Fusion |
| 2605.11011 | 2026-05-10 | A | LoopUS: Recasting Pretrained LLMs into Looped Latent Refinement Models |
| 2605.05225 | 2026-04-19 | A | MACS: Modality-Aware Capacity Scaling for Efficient Multimodal MoE Inference |
| 2510.18871 | 2025-10-21 | A | How Do LLMs Use Their Depth? |
| 2509.24238 | 2025-09-29 | A | Learning to Ponder: Adaptive Reasoning in Latent Space |
| 2508.09229 | 2025-08-12 | A | Cluster Topology-Driven Placement of Experts Reduces Network Traffic in MoE Inference |
| 2505.17626 | 2025-05-23 | A | Leveraging Stochastic Depth Training for Adaptive Inference |
| 2501.02173 | 2025-01-04 | A | The Efficiency vs. Accuracy Trade-off: Optimizing RAG-Enhanced LLM Recommender Systems Using Multi-Head Early Exit |
| 2411.16786 | 2024-11-25 | A | Staleness-Centric Optimizations for Parallel Diffusion MoE Inference |
| 2410.20022 | 2024-10-26 | A | Dynamic layer selection in decoder-only transformers |
| 2407.10795 | 2024-07-15 | A | Multilingual Contrastive Decoding via Language-Agnostic Layers Skipping |
| 2401.15569 | 2024-01-28 | A | Efficient Tuning and Inference for Large Language Models on Textual Graphs |
| 2303.09266 | 2023-03-16 | A | SmartBERT: A Promotion of Dynamic Early Exiting Mechanism for Accelerating BERT Inference |

### measurement, surveys and energy (10)

| ID | Date | Level | Title |
|---|---|---|---|
| 2610.39621 | 2026-10-29 | A | The Real Cost of Context: Predicting Compute Time and Energy Consumption in LLM Prefill and Decode Phases |
| 2608.20732 | 2026-08-21 | A | Uncovering and Understanding Hidden Dependencies in the LLM API Reseller Ecosystem via Prefix-Cache Side Channels |
| 2607.28966 | 2026-07-31 | A | BLADE: Boundary-Expanded and Layer-Adaptive Dynamic Exit for Efficient LLM Reasoning |
| 2604.26821 | 2026-04-29 | A | Exploring the Efficiency of 3D-Stacked AI Chip Architecture for LLM Inference with VOXEL |
| 2603.17872 | 2026-03-18 | A | Mitigating LLM Hallucinations through Domain-Grounded Tiered Retrieval |
| 2512.12801 | 2025-12-14 | A | Fine-Grained Energy Prediction For Parallellized LLM Inference With PIE-P |
| 2511.05589 | 2025-11-05 | A | CoPRIS: Efficient and Stable Reinforcement Learning via Concurrency-Controlled Partial Rollout with Importance Sampling |
| 2502.04563 | 2025-02-06 | A | WaferLLM: Large Language Model Inference at Wafer Scale |
| 2401.06951 | 2024-01-13 | A | E^2-LLM: Efficient and Extreme Length Extension of Large Language Models |
| 2304.01620 | 2023-04-04 | A | Image Blind Denoising Using Dual Convolutional Neural Network with Skip Connection |

### other (17)

| ID | Date | Level | Title |
|---|---|---|---|
| 2611.16739 | 2026-11-12 | A | Fluctuations of sample eigenvalues in a spiked covariance model with Haar-rotated spikes: a transition at $p^2 \asymp n$ |
| 2610.17771 | 2026-10-13 | A | Many Right Answers, One Training Example: Removing Responder Noise from GRPO for LLM Recommenders |
| 2606.11869 | 2026-06-10 | A | Agents All the Way Down; A Methodology for Building Custom AI Agents from Substrate to Production |
| 2606.09135 | 2026-06-08 | A | Steganography Without Modification: Hidden Communication via LLM Seeds |
| 2605.01350 | 2026-05-02 | A | LLM Output Detectability and Task Performance Can be Jointly Optimized |
| 2601.17275 | 2026-01-24 | A | Latent-Space Contrastive Reinforcement Learning for Stable and Efficient LLM Reasoning |
| 2505.17616 | 2025-05-23 | A | Runaway is Ashamed, But Helpful: On the Early-Exit Behavior of Large Language Model-based Agents in Embodied Environments |
| 2505.07274 | 2025-05-12 | A | Cache-Efficient Posterior Sampling for Reinforcement Learning with LLM-Derived Priors Across Discrete and Continuous Domains |
| 2504.12687 | 2025-04-17 | A | Data-efficient LLM Fine-tuning for Code Generation |
| 2408.02193 | 2024-08-05 | A | CodeACT: Code Adaptive Compute-efficient Tuning Framework for Code LLMs |
| 2407.17117 | 2024-07-24 | A | EverAdapt: Continuous Adaptation for Dynamic Machine Fault Diagnosis Environments |
| 2406.19976 | 2024-06-28 | A | ScaleBiO: Scalable Bilevel Optimization for LLM Data Reweighting |
| 2403.17919 | 2024-03-26 | A | LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning |
| 2403.14919 | 2024-03-22 | A | Hierarchical Skip Decoding for Efficient Autoregressive Text Generation |
| 2402.00518 | 2024-02-01 | A | EE-Tuning: An Economical yet Scalable Solution for Tuning Early-Exit Large Language Models |
| 2310.09987 | 2023-10-16 | A | Network Disruption via Continuous Batch Removal: The Case of Sicilian Mafia |
| 2305.19404 | 2023-05-30 | A | Incremental Learning for Heterogeneous Structure Segmentation in Brain Tumor MRI |

## Second-pass cross-references (findings read, not new arXiv reading)

These are sibling research artifacts read for cross-domain synthesis on 2026-12-20. Counts are as reported by each directory's INDEX/README; they were not re-verified paper by paper.

| Source | What was read | Reported scale |
|---|---|---|
| `super-decode` (this dir) | findings 01-07, INDEX | 1,917 scanned, 36 full text |
| `super-memory` | INDEX, README candidate sections (TCEA, ASC, PCR, CAG, AAP, OCM, VSR) | 591 papers, 38 deep, 10 conclusions, 7 candidates |
| `inference-speed` | INDEX and all 14 finding summaries | 1,352 unique, 73 screened, 68 abstract, 14 full text |
| `memory-organs` | INDEX | 13 findings |
| `small-models-heads` | INDEX | 26 deep reads, 14 findings |
| `cross-domain` | INDEX | 14 findings |
| `tool-calling` | INDEX | 1,671 candidates, 54 papers, 13 findings |
| `novel-storage-systems` | INDEX | 288 triaged, 29 full + 3 abstract, 5 systems |
| `super-transformers` | INDEX (appeared in the main checkout during this pass) | 983 records, 39 deep, 12 abstract, 12 methods |

## Cycle 3 note

The bold-mechanism cycle read no new arXiv papers: it re-read the test results under `research/testing/super-decode/` (dispatch, fill-blocks, grammar, measured-structure, negative, outcome-eviction, per-band, prefetch, prefix, provenance-fsm, qualified-speculation, speculation, three-clock) and the sibling `super-memory` / `super-transformers` outputs, then ran local CPU prototypes (`pool-elision`, `l2shard`, `serving_queue`). No paper counts were added.


## Cycle 43 fresh ingestion (25 papers)

Query: attention batching / PIM / compiler-runtime. IDs and titles; abstracts in `data/arxiv-cycle43.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30315 | 2026-12-18 | MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention |
| 2612.29983 | 2026-12-18 | Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos |
| 2612.28739 | 2026-12-17 | FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding |
| 2612.29461 | 2026-12-17 | Reinforcement Learning for Adaptive Dispatch Timing and Order Consolidation in Drone Delivery Fleets |
| 2612.27979 | 2026-12-17 | Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs |
| 2612.27663 | 2026-12-16 | Streaming Contextual Biasing for On-Device Speech LLMs |
| 2612.27657 | 2026-12-16 | Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models |
| 2612.26243 | 2026-12-16 | Multi-Head Signed-Palette Attention: O(T * K) Decayed Linear Sequence Mixing That Outperforms RoPE + FlashAttention with Zero-Shot |
| 2612.25078 | 2026-12-15 | Estimating LLM Serving Latency Near and Beyond the Training Data |
| 2612.24686 | 2026-12-15 | Asymmetric Optical Broadcast Memory: Slow Fiber for Fast Prefill |
| 2612.23239 | 2026-12-14 | SoloSpec: Turning Any LLM into Its Own Diffusion Drafter |
| 2612.22802 | 2026-12-14 | KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents |
| 2612.22714 | 2026-12-14 | DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving |
| 2612.22039 | 2026-12-14 | When to Remember: Working-Set Scheduling for Agentic RL Rollouts |
| 2612.21735 | 2026-12-14 | Virtualizing Long-Context KV Caches with Multipole Far-Field Approximations: Zero-Sync GPU-LRU Offloading Beyond VRAM Limits |
| 2612.20701 | 2026-12-13 | Synthesizing Extreme Computing Workload Scenarios for Grid-Interactive Data Center Studies |
| 2612.23076 | 2026-12-13 | Deep Latent State Propagation for Autoregressive Transformers |
| 2612.19852 | 2026-12-12 | DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention |
| 2612.18060 | 2026-12-11 | Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision |
| 2612.17076 | 2026-12-10 | Accurate Battery Health Estimation with Uncertainty Awareness |
| 2612.16925 | 2026-12-10 | Accessible History, Execution Strategy, and Training Energy of Recurrent Attention |
| 2612.16864 | 2026-12-10 | Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention |
| 2612.19180 | 2026-12-10 | CoQMoE-FS: Towards Full-Stack Acceleration of Mixture-of-Experts Vision Transformers on FPGA via Deep Algorithm-Hardware Co-Design |
| 2612.14543 | 2026-12-09 | Jumpin' Jack Flash: Enabling Long-context Decoding at Scale with ASU |
| 2612.12939 | 2026-12-08 | Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention |


## Cycle 44 fresh ingestion (20 papers)

Query: CPU LLM inference optimization. IDs and titles; abstracts in `data/arxiv-cycle44.json`.

| ID | Date | Title |
|---|---|---|
| 2612.26115 | 2026-12-16 | Resource-Compatible Elision of Speculative Value Construction for Semantic JSON Decoding |
| 2612.25912 | 2026-12-16 | RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution |
| 2612.08817 | 2026-12-05 | RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs |
| 2612.05714 | 2026-12-03 | Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls |
| 2611.29590 | 2026-11-22 | KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware |
| 2611.23749 | 2026-11-18 | Modeling LLM Reasoning Dynamics with Structural Representations |
| 2611.19461 | 2026-11-14 | Program Distillation: Transferring LLM Capability from System 2 to System 0 |
| 2611.13325 | 2026-11-09 | F3-AGI v4.0: Bioenergetically-Gated Active Inference, Metaplastic Preconditioning, and Residual Program Synthesis for Sample-Effic |
| 2611.01715 | 2026-11-01 | EarlySelectKV: Anticipatory KV Selection via Cross-Layer Query Proxies |
| 2611.01393 | 2026-11-01 | Layer-wise CPU-GPU Scheduling for LLM Inference on Memory-Limited Consumer GPUs |
| 2610.39761 | 2026-10-29 | GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU |
| 2610.39216 | 2026-10-29 | PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference |
| 2610.34914 | 2026-10-26 | Waypoint: Analytically Modeling GEMM for CPUs |
| 2610.30941 | 2026-10-22 | PAIR: Preference-Aligned Intent Retrieval for Premium People Recommendation at LinkedIn |
| 2610.30798 | 2026-10-22 | Amplifying Latency and Cost of LLM Inference via Rowhammer Attack |
| 2610.24816 | 2026-10-17 | First-Order LoRA Training with Phone NPUs |
| 2610.17551 | 2026-10-13 | Capacity over TFLOPS: Memory-Centric Deployment of Large Clinical Language Models on Consumer CPUs |
| 2610.14903 | 2026-10-10 | Conflict-Aware Autonomous Resource Orchestration for 5G Edge Slicing Using Multi-Agent Systems and LLMs |
| 2610.07191 | 2026-10-05 | Agentic Design Space Exploration for Joint Hardware Configuration Selection and Mapping of AI Inference Workloads on Heterogeneous |
| 2610.04951 | 2026-10-04 | LLBPE: Linked-List Based GPU-Parallel BPE Tokenizer |


## Cycle 45 fresh ingestion (20 papers)

Query: CPU kernel quantization. IDs and titles; abstracts in `data/arxiv-cycle45.json`.

| ID | Date | Title |
|---|---|---|
| 2612.25365 | 2026-12-15 | Exploring Hardware Support for Ternary LLMs in CPUs |
| 2612.13627 | 2026-12-08 | Blaze: Portable ML Compilation From Plain Loops for Humans and Agents |
| 2612.12029 | 2026-12-07 | Rearchitecting the KV Cache for On-CPU LLM Serving |
| 2612.09186 | 2026-12-05 | Bit Flips in Edge AI: Effects of Quantization, Kernels, and Accelerators on Neural Network Fault Behavior |
| 2612.06699 | 2026-12-04 | Vector Joins in a GPU SQL Engine |
| 2611.40182 | 2026-11-30 | Characterizing Energy Consumption in Large Language Models through Design Space Exploration on CPU--GPU Platforms for AI Infrastru |
| 2611.27010 | 2026-11-20 | Rethinking ANNS on Commodity PIM: PIM-Native Vector Search with Cooperative Filtering |
| 2611.17526 | 2026-11-12 | User-Schedulable Approximations for Quantized Tensor Programs |
| 2611.06710 | 2026-11-04 | Where Is VLA Inference Time Spent? Bottlenecks and Optimization Interactions Across GPUs |
| 2611.05690 | 2026-11-03 | Turbocharging PiPNN for Proximity and $k$-NN Graph Building |
| 2610.39761 | 2026-10-29 | GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU |
| 2610.34566 | 2026-10-25 | Error Diffusion Replaces Latent Weights: Training Binary-Weight Language Models on a Few Bits of Dithered State |
| 2609.37916 | 2026-09-29 | RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in Rust |
| 2609.16085 | 2026-09-14 | Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators |
| 2609.15030 | 2026-09-14 | Validating Hybrid-State Cache Recovery for GLM-5.3-Flash with vLLM and LMCache |
| 2608.18182 | 2026-08-18 | Efficient INT8 Inference of Small NLP Models on Server CPUs with PyTorch Native Stack |
| 2608.15383 | 2026-08-15 | Every Expert Counts: ExactMoE for Memory-Efficient W4A16 Inference |
| 2608.08910 | 2026-08-09 | Tied Trit-Planes: Constraining PTQTP to a Uniform Nine-Level Quantizer, with a Persistent Folded Format for Disk-Streamed Mixture- |
| 2607.23227 | 2026-07-25 | INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant |
| 2607.21075 | 2026-07-23 | VibeVoice-ASR-BitNet Technical Report |


## Cycle 46 fresh ingestion (20 papers)

Query: weight-only quantization inference. IDs and titles; abstracts in `data/arxiv-cycle46.json`.

| ID | Date | Title |
|---|---|---|
| 2612.24385 | 2026-12-15 | SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning |
| 2612.19368 | 2026-12-11 | ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization |
| 2611.25971 | 2026-11-19 | Kameleo: In-Situ Activation-Precision Selection for Bit-Serial LLM Accelerators |
| 2611.21974 | 2026-11-16 | Beyond Bitwidth: Deployment-Constrained Mixed-Precision Quantization for Multilingual LLM Inference on NVIDIA Blackwell |
| 2610.38210 | 2026-10-28 | GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices |
| 2610.17531 | 2026-10-13 | Towards Green AI: Evaluating Energy Efficiency for Quantized LLM Inference |
| 2610.11226 | 2026-10-08 | When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization |
| 2610.07443 | 2026-10-05 | A Shape-Adaptive Architecture with Disaggregated Quantization for Efficient LLM Serving |
| 2610.00465 | 2026-09-30 | AIR-LLM: Broadcasting AI Weights over Radio for Memory-Free Edge LLM Inference via RF Computing |
| 2609.26333 | 2026-09-22 | Disaggregated Quantization: Specializing LLM Prefill and Decode |
| 2609.06473 | 2026-09-06 | Steering Under Compression: Dose-Response, Capability Cost, and Failure Asymmetry in Quantized LLMs |
| 2609.01962 | 2026-09-02 | Post-Training Ternarization of Qwen3-4B Capability, Effective Bit Budget, Storage Compression, and Deployment |
| 2609.00450 | 2026-08-31 | HBQ: Hierarchical Scaling Block Quantization with Hardware-Efficiency-Aware Design for Accurate LLM Inference |
| 2608.12259 | 2026-08-12 | Calibration Bets on the Past: Post-Training Quantization for Financial Time-Series Forecasting |
| 2608.01653 | 2026-08-03 | Hadamard-Domain Model Quantization for Learned Image Coding |
| 2607.21076 | 2026-07-23 | C-PTQ: Fisher-weighted Channel-wise Sensitivity for Post-training Quantization of MLLMs |
| 2607.08993 | 2026-07-09 | StreamDQ: Near-Memory Weight DeQuantization in Custom HBM for Scalable AI Inference Acceleration |
| 2607.01607 | 2026-07-02 | MxGLUT: A Reconfigurable LUT-Centric Broadcast Dataflow Accelerator for Mixed-Precision GEMM |
| 2606.23419 | 2026-06-22 | GRINQH: Graded Input-based Quantization Hierarchy for Efficient LLM Generation |
| 2606.07819 | 2026-06-05 | Joint Structural Pruning and Mixed-Precision Quantization for LLM Compression |


## Cycle 50 fresh ingestion (20 papers)

Query: SIMD x quantization x inference. IDs and titles; abstracts in `data/arxiv-cycle50.json`.

| ID | Date | Title |
|---|---|---|
| 2612.25365 | 2026-12-15 | Exploring Hardware Support for Ternary LLMs in CPUs |
| 2609.07276 | 2026-09-07 | Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval |
| 2609.01683 | 2026-09-01 | FORGE: Forward-Only Test-Time Adaptation for Integer-Only Vision Models on Microcontrollers |
| 2608.08910 | 2026-08-09 | Tied Trit-Planes: Constraining PTQTP to a Uniform Nine-Level Quantizer, with a Persistent Folded Format for Disk-Streamed Mixture- |
| 2607.21075 | 2026-07-23 | VibeVoice-ASR-BitNet Technical Report |
| 2607.14618 | 2026-07-16 | PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference |
| 2606.06528 | 2026-06-03 | Quantized AI Inference on Constrained Embedded Platforms for Small-Satellite Settings |
| 2604.09083 | 2026-04-10 | EdgeFlow: Fast Cold Starts for LLMs on Mobile Devices |
| 2603.22867 | 2026-03-24 | TRINE: A Token-Aware, Runtime-Adaptive FPGA Inference Engine for Multimodal AI |
| 2512.23914 | 2025-12-30 | Hardware Acceleration for Neural Networks: A Comprehensive Survey |
| 2511.13676 | 2025-11-17 | T-SAR: A Full-Stack Co-design for CPU-Only Ternary LLM Inference via In-Place SIMD ALU Reorganization |
| 2509.15187 | 2025-09-18 | MaRVIn: A Cross-Layer Mixed-Precision RISC-V Framework for DNN Inference, from ISA Extension to Hardware Acceleration |
| 2506.11728 | 2025-06-13 | The Cambrian Explosion of Mixed-Precision Matrix Multiplication for Quantized Deep Learning Inference |
| 2506.08785 | 2025-06-10 | POLARON: Precision-aware On-device Learning and Adaptive Runtime-cONfigurable AI acceleration |
| 2502.02142 | 2025-02-04 | Towards Efficient LUT-based PIM: A Scalable and Low-Power Approach for Modern Workloads |
| 2411.01417 | 2024-11-03 | BF-IMNA: A Bit Fluid In-Memory Neural Architecture for Neural Network Acceleration |
| 2407.14274 | 2024-07-19 | Mixed-precision Neural Networks on RISC-V Cores: ISA extensions for Multi-Pumped Soft SIMD Operations |
| 2403.01273 | 2024-03-02 | NoMAD-Attention: Efficient LLM Inference on CPUs Through Multiply-add-free Attention |
| 2312.05693 | 2023-12-09 | Agile-Quant: Activation-Guided Quantization for Faster Inference of LLMs on the Edge |
| 2304.09049 | 2023-04-18 | DeepGEMM: Accelerated Ultra Low-Precision Inference on CPU Architectures using Lookup Tables |


## Cycle 51 fresh ingestion (11 papers)

Query: register blocking / SIMD matmul CPU. IDs and titles; abstracts in `data/arxiv-cycle51.json`.

| ID | Date | Title |
|---|---|---|
| 2612.08817 | 2026-12-05 | RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs |
| 2611.30250 | 2026-11-23 | What Field Enumeration Costs to Compile in C++26: Native Reflection, Structured-Binding Packs, Reflection Libraries and Hand-Writt |
| 2611.01045 | 2026-10-31 | Investigating ET-SoC-1 Vector and Parallel Performance with sGEMM |
| 2609.28519 | 2026-09-22 | BRiDCT: Fast Two-Dimensional DCTs Using SIMD: SIMD Organization, Register Blocking, and Numerical Verification |
| 2604.04311 | 2026-04-05 | Shortest-Path FFT: Optimal SIMD Instruction Scheduling via Graph Search |
| 2410.15479 | 2024-10-20 | Automated Formal Verification of a Highly-Configurable Register Generator |
| 2409.15468 | 2024-09-23 | FRSZ2 for In-Register Block Compression Inside GMRES on GPUs |
| 2106.12321 | 2021-06-23 | EC P-256: Successful Simple Power Analysis |
| 2005.12414 | 2020-05-25 | On Optimal Partitioning For Sparse Matrices In Variable Block Row Format |
| 1904.05012 | 2019-04-10 | KEY-SSD: Access-Control Drive to Protect Files from Ransomware Attacks |
| 1710.09745 | 2017-10-26 | Pushing Memory Bandwidth Limitations Through Efficient Implementations of Block-Krylov Space Solvers on GPUs |


## Cycle 52 fresh ingestion (1 papers)

Query: matmul microkernel / GEMM CPU. IDs and titles; abstracts in `data/arxiv-cycle52.json`.

| ID | Date | Title |
|---|---|---|
| 2511.13764 | 2025-11-14 | Library Liberation: Competitive Performance Matmul Through Compiler-composed Nanokernels |


## Cycle 53 widened ingestion (51 papers, 4 queries)

Queries: CPU LLM kernel; quantization CPU inference; register blocking/microkernel; SIMD attention CPU. IDs and titles; abstracts in `data/arxiv-cycle53.json`.

| ID | Date | Title |
|---|---|---|
| 2612.28884 | 2026-12-17 | SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads |
| 2612.27039 | 2026-12-16 | ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs |
| 2612.25912 | 2026-12-16 | RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution |
| 2612.25731 | 2026-12-16 | O-MoE: Oblivious Mixture-of-Experts in Confidential LLM Inference |
| 2612.25381 | 2026-12-15 | Tailor: Compiling Triton and PyTorch for a Configurable Open GPU |
| 2612.25365 | 2026-12-15 | Exploring Hardware Support for Ternary LLMs in CPUs |
| 2612.24197 | 2026-12-15 | CNMSearch: Residency-Preserving Whole-Program Compilation for Compute-Near-Memory Systems |
| 2612.18163 | 2026-12-11 | RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving |
| 2612.14014 | 2026-12-08 | BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts |
| 2612.12960 | 2026-12-08 | Architecture-aware Kimi Delta Attention Inference on AMX CPUs |
| 2612.12769 | 2026-12-08 | AUTOPERF: Automated Construction of Attributable Cycle-Level CPU Performance Models from RTL |
| 2612.12029 | 2026-12-07 | Rearchitecting the KV Cache for On-CPU LLM Serving |
| 2612.09625 | 2026-12-06 | AscendLLM: Agentic Post-Training for Ascend Kernel Generation and Optimization |
| 2612.08817 | 2026-12-05 | RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs |
| 2611.41820 | 2026-11-30 | A Self-Hosted, Time-Budgeted Agent for Lean Proof Refactoring with an Open-Weight Model |
| 2612.13627 | 2026-12-08 | Blaze: Portable ML Compilation From Plain Loops for Humans and Agents |
| 2612.13263 | 2026-12-08 | VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits |
| 2612.11281 | 2026-12-07 | Where the Weights Are: Embedding-Aware Pruning, Distillation, and Quantization of BiLSTM Sentiment Classifiers for CPU Deployment |
| 2612.05714 | 2026-12-03 | Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls |
| 2611.40182 | 2026-11-30 | Characterizing Energy Consumption in Large Language Models through Design Space Exploration on CPU--GPU Platforms for AI Infrastru |
| 2611.32345 | 2026-11-24 | LRQ-Cache: Compressing Feature Caches in Video Diffusion via Low-Rank Approximation and Quantization |
| 2611.25569 | 2026-11-19 | UMelCodec: An Ultra-Low-Bitrate and Lightweight Mel-Domain Neural Speech Codec |
| 2611.17605 | 2026-11-13 | Choosing Quantized Code LLMs by File Size and Energy per Solved Task |
| 2611.14083 | 2026-11-10 | Sable: A Small-Field Sumcheck Argument for Bit-Exact Inference of Large Language Models |
| 2611.13730 | 2026-11-10 | Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence |
| 2611.11533 | 2026-11-08 | Ostinato: Low-Latency CPU-GPU MoE Inference for Local Agents |
| 2611.06710 | 2026-11-04 | Where Is VLA Inference Time Spent? Bottlenecks and Optimization Interactions Across GPUs |
| 2611.06323 | 2026-11-04 | Generative Retrieval under Real-Time Supply Constraints in Local Commerce |
| 2611.01704 | 2026-11-01 | MatMoE: Matryoshka Mixture-of-Experts with Dynamic Mixed-Precision Quantization for Efficient Inference |
| 2612.20556 | 2026-12-13 | vHarness: Formally Verifying AI Agent Harnesses via a Microkernel Architecture |
| 2612.18536 | 2026-12-11 | κProf: A Lightweight, Fast Microkernel Benchmarking Library with Systematic Overhead Assessment |
| 2612.15415 | 2026-12-09 | Gluttony: Safely Feeding the Hubris Embedded Kernel a Second Core |
| 2612.14674 | 2026-12-08 | FTCertQOS - A verified operating system for fault-tolerant quantum computers |
| 2612.05815 | 2026-12-03 | RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers |
| 2611.40661 | 2026-11-30 | CoreFi: A Core Calculus for Embedded Systems with Bounded Shared-Memory Channels |
| 2611.38113 | 2026-11-27 | Taming AI Agents with seL4 |
| 2611.30250 | 2026-11-23 | What Field Enumeration Costs to Compile in C++26: Native Reflection, Structured-Binding Packs, Reflection Libraries and Hand-Writt |
| 2611.13036 | 2026-11-09 | CapBuddy: Efficient Physical Memory Management for Capability-based Resource-controlling Microkernel |
| 2611.01904 | 2026-11-01 | Superscalar Loop Processors |
| 2611.01045 | 2026-10-31 | Investigating ET-SoC-1 Vector and Parallel Performance with sGEMM |
| 2610.35999 | 2026-10-26 | safeL4: Rethinking Safe-Language-Based Single Address Space Microkernels |
| 2609.28519 | 2026-09-22 | BRiDCT: Fast Two-Dimensional DCTs Using SIMD: SIMD Organization, Register Blocking, and Numerical Verification |
| 2609.12488 | 2026-09-11 | Access Control as Verified Parse Constraints |
| 2607.24669 | 2026-07-27 | A Heterogeneous Neural Network Accelerator for End-to-End Multitask RF Signal Recognition |
| 2606.24031 | 2026-06-23 | A 35B Hybrid-Attention Mixture-of-Experts Model on a 6GB 2011 GPU: Hand-Written 4-bit CUDA Inference for Fermi |
| 2502.02142 | 2025-02-04 | Towards Efficient LUT-based PIM: A Scalable and Low-Power Approach for Modern Workloads |
| 2403.01273 | 2024-03-02 | NoMAD-Attention: Efficient LLM Inference on CPUs Through Multiply-add-free Attention |
| 2312.05639 | 2023-12-09 | JITSPMM: Just-in-Time Instruction Generation for Accelerated Sparse Matrix-Matrix Multiplication |
| 2201.02460 | 2022-01-07 | A SIMD algorithm for the detection of epistatic interactions of any order |
| 1903.01521 | 2019-03-04 | Efficient Winograd or Cook-Toom Convolution Kernel Implementation on Widely Used Mobile CPUs |
| 1902.09046 | 2019-02-25 | Vector operations for accelerating expensive Bayesian computations -- a tutorial guide |


## Cycle 54 fresh ingestion (15 papers)

Query: int8 kernel CPU. IDs and titles; abstracts in `data/arxiv-cycle54.json`.

| ID | Date | Title |
|---|---|---|
| 2612.26065 | 2026-12-16 | Bit-Exact INT8 Requantization with Sparse Corrections |
| 2612.18788 | 2026-12-11 | Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme |
| 2612.12029 | 2026-12-07 | Rearchitecting the KV Cache for On-CPU LLM Serving |
| 2610.14056 | 2026-10-06 | Hearing's Blind Spots: Toward Perceptual Compute Allocation in Neural Text-to-Speech |
| 2609.37916 | 2026-09-29 | RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in Rust |
| 2609.24274 | 2026-09-21 | vla.simd: Efficient CPU Inference for Language-Conditioned Manipulation |
| 2609.16085 | 2026-09-14 | Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators |
| 2609.27831 | 2026-08-19 | Ozaki Scheme II Is Fast on CPUs Too: Multiple-Precision Matrix Multiplication on Intel AMX-INT8 and Arm SVE2-i8mm |
| 2608.18182 | 2026-08-18 | Efficient INT8 Inference of Small NLP Models on Server CPUs with PyTorch Native Stack |
| 2607.23227 | 2026-07-25 | INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant |
| 2607.21075 | 2026-07-23 | VibeVoice-ASR-BitNet Technical Report |
| 2606.17090 | 2026-06-12 | ANEForge: Python for direct computation on the Apple Neural Engine |
| 2606.03026 | 2026-06-02 | Spike-Aware INT8 Execution for Spiking Language Models on Commodity CPUs |
| 2606.10932 | 2026-04-28 | Density Field State Space Models: 1-Bit Distillation, Efficient Inference, and Knowledge Organization in Mamba-2 |
| 2604.04988 | 2026-04-05 | Prune-Quantize-Distill: An Ordered Pipeline for Efficient Neural Network Compression |


## Cycle 55 fresh ingestion (5 papers)

Query: AVX2 inference. IDs and titles; abstracts in `data/arxiv-cycle55.json`.

| ID | Date | Title |
|---|---|---|
| 2612.18491 | 2026-12-11 | Elements to Blocks: Extending RISC-V Vector Memory Operations for Efficient Indexed-Block Accesses |
| 2610.37056 | 2026-10-27 | Quantized Edge Inference of a Self-Supervised SAR-Optical Encoder on Commodity x86 Hardware |
| 2610.28671 | 2026-10-17 | Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation |
| 2609.16338 | 2026-09-14 | Breaking the 1.58-bit Barrier for Ternary LLMs |
| 2010.05894 | 2020-10-12 | MicroRec: Efficient Recommendation Inference by Hardware and Data Structure Solutions |


## Cycle 57 fresh ingestion (15 papers)

Query: low-bit CPU. IDs and titles; abstracts in `data/arxiv-cycle57.json`.

| ID | Date | Title |
|---|---|---|
| 2612.28382 | 2026-12-17 | WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation |
| 2612.13263 | 2026-12-08 | VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits |
| 2612.13120 | 2026-12-08 | vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics |
| 2611.23445 | 2026-11-17 | Why Sub-4-Bit Vision CNNs Collapse and Where Mixed-Precision Recovery Stops |
| 2610.34717 | 2026-10-26 | VLA-HWBench: Where the Time Goes When VLA Models Run on Edge Hardware |
| 2610.28671 | 2026-10-17 | Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation |
| 2610.24431 | 2026-10-17 | Low-Bit Distributed Constrained Optimization with Application to Optimal Scheduling and Allocation |
| 2609.27453 | 2026-09-23 | Implementation and Evaluation of BitNet Inference on a CGLA by Signed-Int4 Instructions |
| 2609.24042 | 2026-09-21 | Q-DEQ: Discrete Solving and Quantization for Deep Equilibrium Models in Time Series Forecasting under Edge Deployment Coding Const |
| 2607.14622 | 2026-07-16 | ExaGEMM: Exploration Framework for CPU-Driven ML Inference via Associative In-Register Computing for Low-Bit GEMM |
| 2607.14618 | 2026-07-16 | PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference |
| 2607.11034 | 2026-07-13 | RTFVE: Realtime Face Video Enhancement |
| 2607.07144 | 2026-07-08 | Fractal KV-Cache Archives: Lossless Symbolic Storage with In-Place Retrieval for Long-Context LLM Inference |
| 2605.25203 | 2026-05-24 | Influence-Inspired Spectral Rotations for Extreme Low-Bit LLM Quantization |
| 2603.27462 | 2026-03-29 | RSR-core: A High-Performance Engine for Low-Bit Matrix-Vector Multiplication |


## Cycle 58 fresh ingestion (15 papers)

Query: mixture of experts CPU. IDs and titles; abstracts in `data/arxiv-cycle58.json`.

| ID | Date | Title |
|---|---|---|
| 2612.28716 | 2026-12-17 | TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models |
| 2612.28329 | 2026-12-17 | Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference |
| 2612.27039 | 2026-12-16 | ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs |
| 2612.25731 | 2026-12-16 | O-MoE: Oblivious Mixture-of-Experts in Confidential LLM Inference |
| 2612.16137 | 2026-12-10 | Glial-MoE: Learnable expert maintenance for continual mixture-of-experts |
| 2612.16088 | 2026-12-10 | Alcor: CPU-Assisted Hot-Expert Load Balancing for Distributed MoE Inference |
| 2612.16084 | 2026-12-10 | APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving |
| 2612.15161 | 2026-12-09 | Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation |
| 2612.14951 | 2026-12-09 | SmartNIC-Accelerated Object Access for Distributed NVMe Storage |
| 2612.13878 | 2026-12-08 | Myla: Maximizing Yield on Lean Hardware for Resource-Constrained MoE Inference |
| 2612.13444 | 2026-12-08 | DoZero: Tiny Portuguese Embedding Models Trained from Scratch |
| 2612.10247 | 2026-12-07 | GPU-Initiated CPU Expert Offload on Intel GPUs: Device-Side Hand-off Pitfalls and the Exposed CPU Step |
| 2611.40668 | 2026-11-30 | Activation-Aware Balancing of Fused CPU and GPU Expert Execution for Offline MoE Inference |
| 2611.36634 | 2026-11-26 | Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models |
| 2611.31869 | 2026-11-24 | RankServe: Rank-Aware CPU-GPU Scheduling for Memory-Constrained MoE Serving |


## Cycle 59 fresh ingestion (15 papers)

Query: small language model inference CPU. IDs and titles; abstracts in `data/arxiv-cycle59.json`.

| ID | Date | Title |
|---|---|---|
| 2612.14284 | 2026-12-09 | Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models |
| 2611.28502 | 2026-11-21 | Shoonya: Zero-Socket In-Process Small Language Models for Graph Databases with Schema-Epoch KV Caching, Live Catalog Logit Masking |
| 2610.25516 | 2026-10-18 | Bud ContextCompact 2.0: Context Compaction for Agent Success and Accuracy with Small Language Models and Constrained Context Windo |
| 2608.20210 | 2026-08-20 | Daedalus-150M: A Convolution-Attention Hybrid Designed for CPU Inference |
| 2608.18656 | 2026-08-19 | FlashAttention for Scalable Vector Architectures |
| 2609.13153 | 2026-07-08 | DVFS for Small Language Model Inference on Mobile Edge Devices |
| 2604.15357 | 2026-04-11 | Taming Asynchronous CPU-GPU Coupling for Frequency-aware Latency Estimation on Mobile Edge |
| 2604.00716 | 2026-04-01 | CircuitProbe: Predicting Reasoning Circuits in Transformers via Stability Zone Detection |
| 2602.17452 | 2026-02-19 | Jolt Atlas: Verifiable Inference via Lookup Arguments in Zero Knowledge |
| 2602.16640 | 2026-02-18 | Quecto-V1: Empirical Analysis of 8-bit Quantized Small Language Models for On-Device Legal Retrieval |
| 2511.22334 | 2025-11-27 | Edge Deployment of Small Language Models, a comprehensive comparison of CPU, GPU and NPU backends |
| 2511.11624 | 2025-11-07 | Characterizing and Understanding Energy Footprint and Efficiency of Small Language Model on Edges |
| 2510.21970 | 2025-10-24 | Performance Trade-offs of Optimizing Small Language Models for E-Commerce |
| 2412.15441 | 2024-12-19 | Insights into resource utilization of code small language models serving with runtime engines and execution providers |
| 2406.06282 | 2024-06-10 | PowerInfer-2: Fast Large Language Model Inference on a Smartphone |


## Cycle 60 fresh ingestion (15 papers)

Query: ternary training language model. IDs and titles; abstracts in `data/arxiv-cycle60.json`.

| ID | Date | Title |
|---|---|---|
| 2612.15928 | 2026-12-10 | LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine |
| 2611.22013 | 2026-11-17 | Weight-Space Programming for Materials Science |
| 2610.34886 | 2026-10-26 | ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning |
| 2610.29720 | 2026-10-21 | Bio-Inspired Auditory Processing: Coupling Parallel Resonate-and-Fire Dynamics with Ternary Recurrent Networks for Speech Recognit |
| 2610.22621 | 2026-10-15 | Noise-shaped Sampling and Annealing for Scalable On-the-edge Training of Binary and Ternary AI Models |
| 2610.21808 | 2026-10-15 | RoleQ: Role-Aligned Scales for Converting Language Models to Ternary |
| 2610.22428 | 2026-10-15 | Embeddings Are Overpriced? A Frozen 16 MB Vocabulary for Small and Ternary Language Models |
| 2610.07853 | 2026-10-06 | Lost in the bf16 Cast: Exporting Ternary Language Models Can Revert Most Low-Learning-Rate Code Changes |
| 2610.02199 | 2026-10-01 | TACO: Ternary Absolute-max Column-wise One-sparse Optimizer for LLM Fine-Tuning |
| 2609.32902 | 2026-09-26 | Linger and Lose: Knowledge Collapse in Low-Bit Language Models |
| 2609.32625 | 2026-09-26 | MixDetect: Word-Level Localization and Quantification of AI Editing |
| 2609.29397 | 2026-09-24 | Baseline Shape Decides the Verdict: A Controlled Re-Examination of Ternary Language Models at 60K Parameters |
| 2609.01962 | 2026-09-02 | Post-Training Ternarization of Qwen3-4B Capability, Effective Bit Budget, Storage Compression, and Deployment |
| 2609.00224 | 2026-08-31 | QTEA: Ternary LLMs with Sparse Residual Salient Weight and By-Column Optimization |
| 2608.28809 | 2026-08-28 | Capability-Stratified Degradation in Ternary Language Models |


## Cycle 61 fresh ingestion (10 papers)

Query: quantization-aware training small. IDs and titles; abstracts in `data/arxiv-cycle61.json`.

| ID | Date | Title |
|---|---|---|
| 2611.31436 | 2026-11-23 | Is 4 Bits Enough for EEG Sleep Staging? A Subject-Level Benchmark of MXFP4, NVFP4 and FP8 |
| 2611.10991 | 2026-11-07 | Sensitivity-Gated Accumulator Caching for On-Device Learning of Low-Bit Hand Networks |
| 2611.08216 | 2026-11-05 | ProQuant: Progressive Quantization-aware Training for Edge MLLMs |
| 2610.37480 | 2026-10-27 | Keeping Inference in the Radio: Design and Measurement of a Spiking Accelerator for mmWave ISAC Activity Recognition |
| 2610.29617 | 2026-10-21 | TernScope: Model-Hardware Co-Design for Efficient Ternary Endoscopic Segmentation |
| 2610.21825 | 2026-10-15 | Compiling Multi-Threshold Operators for Quantized Non-Monotonic and Fine-Granular Activations in Custom-Tailored DNN Accelerators |
| 2609.35260 | 2026-09-28 | Latency and accuracy tradeoffs in Spiking Neural Networks |
| 2609.24757 | 2026-09-21 | NPU Accelerator: Quantized Real-Time Vehicle Detection on PYNQ-Z1 Using FINN |
| 2608.13966 | 2026-08-14 | QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction |
| 2607.06600 | 2026-07-07 | MiLSD: A Micro Line-Segment Detector for Resource-Constrained Devices |


## Cycle 62 fresh ingestion (10 papers)

Query: ternary distillation. IDs and titles; abstracts in `data/arxiv-cycle62.json`.

| ID | Date | Title |
|---|---|---|
| 2612.22713 | 2026-12-14 | Applications of invariant theory for CSS codes |
| 2612.21192 | 2026-12-13 | Distilling Small Query Planners for Catalog Search: What Should the Training Data Contain? |
| 2612.15928 | 2026-12-10 | LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine |
| 2612.09129 | 2026-12-05 | The Role of Ice Composition and Temperature in CO$_2$ Segregation under Astrophysical Conditions |
| 2611.36480 | 2026-11-26 | Ternix: Learning and Deploying Ternary Language Models with Shared Scaling |
| 2611.17823 | 2026-11-13 | Reference-Assisted Qutrit Control and Conditional One-Round Distillation in a Charge-4e Superconductor Model |
| 2610.34886 | 2026-10-26 | ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning |
| 2609.00256 | 2026-08-31 | NSIDDx: A Design Framework for Neuro-Symbolic, Practitioner-First Differential Diagnosis in Low-Resource Settings |
| 2606.25674 | 2026-06-24 | BitNet Text Embeddings |
| 2606.18114 | 2026-06-16 | Ternary Mamba: Grouped Quantization-Aware Training of W1.58A16 State Space Models |


## Cycle 63 fresh ingestion (10 papers)

Query: ternary scale. IDs and titles; abstracts in `data/arxiv-cycle63.json`.

| ID | Date | Title |
|---|---|---|
| 2612.19368 | 2026-12-11 | ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization |
| 2612.18371 | 2026-12-11 | Discrete Weight Updates for Extreme Low-Bit Training without Master Weights |
| 2612.14901 | 2026-12-09 | Reconstructing the metric from relative distance comparisons |
| 2612.05193 | 2026-12-03 | PalmEV: Edge AI for Confined-Space Navigation on a Palm-Sized Drone Using Monocular Embedded Event-Based Vision |
| 2612.01314 | 2026-12-01 | TriSpark: A Sparse Ternary Spiking Transformer with Event-Driven Acceleration on Edge FPGAs |
| 2611.39818 | 2026-11-29 | Global classical solutions for ternary Darcy-Maxwell-Stefan diffusion on impermeable domains |
| 2611.36480 | 2026-11-26 | Ternix: Learning and Deploying Ternary Language Models with Shared Scaling |
| 2611.36328 | 2026-11-26 | Ternary Vision Encoders Without the Straight-Through Estimator: Toward Onboard Robot Perception |
| 2611.25944 | 2026-11-19 | Alloying effects on the interface cohesion of grain boundaries in the Ni--Fe--Cr system |
| 2611.18430 | 2026-11-13 | Validating Graph Neural Network Feature Attribution Through Local Perturbations: A Study on CoMoFeNiCu Decomposition Enthalpy |


## Cycle 64 fresh ingestion (10 papers)

Query: ternary quantization-aware training. IDs and titles; abstracts in `data/arxiv-cycle64.json`.

| ID | Date | Title |
|---|---|---|
| 2612.13263 | 2026-12-08 | VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits |
| 2611.11223 | 2026-11-08 | SGA-Sparse: Training Native SwiGLU Gates for Activation-Sparse and Low-Bit LLMs |
| 2612.06337 | 2026-11-07 | BitECG: Ultra-Compact 1.58-bit Ternary Neural Networks for Real-Time Edge ECG Biometrics |
| 2610.34886 | 2026-10-26 | ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning |
| 2610.29617 | 2026-10-21 | TernScope: Model-Hardware Co-Design for Efficient Ternary Endoscopic Segmentation |
| 2610.22621 | 2026-10-15 | Noise-shaped Sampling and Annealing for Scalable On-the-edge Training of Binary and Ternary AI Models |
| 2607.21075 | 2026-07-23 | VibeVoice-ASR-BitNet Technical Report |
| 2606.26650 | 2026-06-25 | CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs |
| 2606.18114 | 2026-06-16 | Ternary Mamba: Grouped Quantization-Aware Training of W1.58A16 State Space Models |
| 2601.20745 | 2026-01-28 | HESTIA: A Hessian-Guided Differentiable Quantization-Aware Training Framework for Extremely Low-Bit LLMs |


## Citation-graph follow (cycle 64)

Source 2612.13263 (2026-12-08). Cited arXiv IDs recorded as background (dates via the arXiv API when promoted): 2612.13263.

Citation-graph follow (cycle 64, corrected parse): source 2612.13263 (2026-12-08); cited arXiv IDs as background: none parsed.


## Cycle 67 fresh ingestion (12 papers)

Query: multi-token prediction inference. IDs, dates, titles; abstracts in `data/arxiv-cycle67.json`.

| ID | Date | Title |
|---|---|---|
| 2612.06192 | 2026-12-03 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2611.38571 | 2026-11-28 | SLAI T-Rex-V2: Full-Stack Post-Training, RL Infrastructure, and Agentic Modeling for Operations Research on Ascend SuperPOD |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |
| 2611.10162 | 2026-11-06 | M5-TTS: A Mini-Scale Multilingual and Multi-Dialect Text-to-Speech Language Model with Multi-Token Prediction |
| 2611.07542 | 2026-11-05 | FlashOffloading: Low-Latency KV Cache Offloading for Long-Context LLM Serving |
| 2610.38331 | 2026-10-28 | Multi-Token Prediction Done Right |
| 2610.28998 | 2026-10-20 | FlashNext-RL: A System Optimization Study for Long-Horizon Agentic RL of Qwen3.8-Flash-Next |
| 2610.28559 | 2026-10-20 | Large Flow Language Models |
| 2610.24766 | 2026-10-17 | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction |


## Cycle 68 fresh ingestion (10 papers)

Query: looped transformer inference. IDs, dates, titles; abstracts in `data/arxiv-cycle68.json`.

| ID | Date | Title |
|---|---|---|
| 2612.24410 | 2026-12-15 | Orthogonal Looped Transformer |
| 2612.21644 | 2026-12-14 | Looped Transformers: From Parameter Efficiency to Inference-Time Scaling |
| 2612.19950 | 2026-12-12 | Autonomous Self-Optimization of a Variable-Loop Transformer |
| 2612.14519 | 2026-12-09 | LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation |
| 2612.12889 | 2026-12-08 | Depth Is Not Enough: Compositional Generalization in Looped Transformers |
| 2612.11715 | 2026-12-07 | LoopViM: Looped Visual Memory Transformer |
| 2612.07574 | 2026-12-04 | Contradictions Live in Cohomology |
| 2612.07005 | 2026-12-04 | CED-Loop: Depth Looping for Memory-Bound Decoder Inference |
| 2612.06316 | 2026-12-03 | LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers |
| 2611.41582 | 2026-11-30 | Mixture of Looped Modalities |


## Cycle 69 fresh ingestion (10 papers)

Query: looped language model. IDs, dates, titles; abstracts in `data/arxiv-cycle69.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30129 | 2026-12-18 | Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models |
| 2612.28220 | 2026-12-17 | SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models |
| 2612.26922 | 2026-12-16 | On Second Thought: Refusal Recovery in Looped Language Models |
| 2612.26528 | 2026-12-16 | SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models |
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.25599 | 2026-12-15 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models |
| 2612.20507 | 2026-12-13 | LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity |
| 2612.20448 | 2026-12-13 | The Cost of Pruning Looped Language Models |
| 2612.20316 | 2026-12-12 | ReCoIL: Recognition-Control Inertia in Looped Language Models |
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |


## Cycle 70 fresh ingestion (8 papers)

Query: recurrent depth language model. IDs, dates, titles; abstracts in `data/arxiv-cycle70.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30129 | 2026-12-18 | Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models |
| 2612.29078 | 2026-12-17 | How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks |
| 2612.28220 | 2026-12-17 | SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models |
| 2612.26528 | 2026-12-16 | SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models |
| 2612.23876 | 2026-12-15 | Graph-Looped Transformer |
| 2612.15467 | 2026-12-09 | MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design |
| 2612.15005 | 2026-12-09 | LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models |
| 2612.12385 | 2026-12-08 | LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models |


## Cycle 73 fresh ingestion (8 papers)

Query: multi-token prediction draft. IDs, dates, titles; abstracts in `data/arxiv-cycle73.json`.

| ID | Date | Title |
|---|---|---|
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.17856 | 2026-12-11 | Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model |
| 2612.15161 | 2026-12-09 | Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation |
| 2612.06192 | 2026-12-03 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |


## Cycle 74 fresh ingestion (8 papers)

Query: multi-token prediction head. IDs, dates, titles; abstracts in `data/arxiv-cycle74.json`.

| ID | Date | Title |
|---|---|---|
| 2612.17856 | 2026-12-11 | Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model |
| 2612.12987 | 2026-12-08 | ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching |
| 2612.06192 | 2026-12-03 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2612.05507 | 2026-12-03 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2611.31966 | 2026-11-24 | On the Information Loss of Multi-Token Prediction: Origin and Solution |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |
| 2611.02780 | 2026-11-02 | Breaking Temporal Evidence Myopia: Lookahead Prediction-Guided Adaptive Visual Refocusing for Interleaved Multimodal Reasoning |


## Cycle 75 fresh ingestion (8 papers)

Query: multi-token/regularization. IDs, dates, titles; abstracts in `data/arxiv-cycle75.json`.

| ID | Date | Title |
|---|---|---|
| 2612.12987 | 2026-12-08 | ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching |
| 2612.12290 | 2026-12-08 | textGrain: Entropy-Calibrated Watermarking for Language Model Text |
| 2612.06298 | 2026-12-03 | DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator |
| 2611.38774 | 2026-11-28 | A Time-Fractional Free Boundary Problem for Financial Speculative Bubbles |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.33004 | 2026-11-24 | LEGOSpec: A Composable and Efficient Framework for Speculative Draft Design and Training |
| 2611.28349 | 2026-11-20 | Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs |
| 2611.23562 | 2026-11-17 | An $O(n\log n)$ Algorithm for Uncapacitated Single-Item Lot Sizing with a One-Breakpoint All-Units Discount and Arbitrary Prices |

Citation follow (Semantic Scholar) for 2612.13263: 20 references, 19 with arXiv IDs as background: 2609.40181(2026) 2605.22064(2026) 2602.11961(2026) 2506.17080(2025) 2503.14476(2025) 2502.12404(2025) 2502.02481(2025) 2410.03983(2024) 2402.10631(2024) 2402.03300(2024).


## Cycle 76 fresh ingestion (8 papers)

Query: auxiliary loss language model. IDs, dates, titles; abstracts in `data/arxiv-cycle76.json`.

| ID | Date | Title |
|---|---|---|
| 2612.17604 | 2026-12-10 | Starved by Attention: Mitigating Silent Expert Death in Sparse MoEs via Transient Language-Modeling Auxiliary Loss |
| 2612.12933 | 2026-12-08 | Poisson-Kernel Attention Initialization for Sparse MoE Pretraining |
| 2611.38504 | 2026-11-28 | Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place |
| 2611.34529 | 2026-11-25 | AliceAI-Foundation-80B-A3B-Base |
| 2610.39649 | 2026-10-29 | Look at Where You Think: Localization-Head Alignment for Fine-Grained Perception in Thinking VLMs |
| 2610.34582 | 2026-10-25 | HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget |
| 2610.32220 | 2026-10-23 | Angular Supervision for Visual Object Grounding in Autoregressive Vision-Language Models |
| 2610.31305 | 2026-10-22 | Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete Generation |

Citation follow (Semantic Scholar) for 2612.17604: 20 references, 20 with arXiv IDs: 2610.31945 2604.09780 2603.15389 2602.14159 2602.12556 2602.10604 2506.02285 2505.22323.


## Cycle 77 fresh ingestion (8 papers)

Query: straight-through estimator quantization. IDs, dates, titles; abstracts in `data/arxiv-cycle77.json`.

| ID | Date | Title |
|---|---|---|
| 2612.26169 | 2026-12-16 | DJSCC-DiVeQ: Differentiable Hard Quantization for Constellation-Constrained Semantic Image Transmission |
| 2612.23087 | 2026-12-13 | Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression |
| 2612.03658 | 2026-12-02 | Adaptive Quantization in Generative Flow Networks for Probabilistic Sequential Prediction |
| 2612.00568 | 2026-11-30 | Quantization Everywhere with Rotated Fourier Surrogate |
| 2611.36328 | 2026-11-26 | Ternary Vision Encoders Without the Straight-Through Estimator: Toward Onboard Robot Perception |
| 2611.22334 | 2026-11-17 | BQ-LoRA: Binary-Quantized Low-Rank Adapters as Implicit Regularizers for Parameter-Efficient Fine-Tuning |
| 2610.41822 | 2026-10-30 | Trainable Vector Quantization for Large Language Models |
| 2610.31412 | 2026-10-22 | SQuAT: Spherical Lattice Vector Quantization-Aware Training |


## Cycle 78 fresh ingestion (8 papers)

Query: speculative decoding multi-token. IDs, dates, titles; abstracts in `data/arxiv-cycle78.json`.

| ID | Date | Title |
|---|---|---|
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.05507 | 2026-12-03 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.33896 | 2026-11-25 | Looped Models are Fast Multi-Token Predictors |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |


## Cycle 79 fresh ingestion (8 papers)

Query: multi-token prediction verification. IDs, dates, titles; abstracts in `data/arxiv-cycle79.json`.

| ID | Date | Title |
|---|---|---|
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.15161 | 2026-12-09 | Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation |
| 2612.06192 | 2026-12-03 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |
| 2610.28619 | 2026-10-20 | Adaptive Multi-Token Prediction: How far should we go? |
| 2610.20865 | 2026-10-14 | Long-Context Drafting Does Not Require Long-Context Drafters |


## Cycle 80 fresh ingestion (8 papers)

Query: hierarchical speculative decoding. IDs, dates, titles; abstracts in `data/arxiv-cycle80.json`.

| ID | Date | Title |
|---|---|---|
| 2612.22688 | 2026-12-14 | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading |
| 2612.15798 | 2026-12-09 | Beyond the Homogeneity Wall: A System-Level Perspective on Emerging Accelerators for Heterogeneous Agent Serving Clusters |
| 2612.14420 | 2026-12-09 | HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV |
| 2611.38629 | 2026-11-28 | JS$^2$: Joint Scheduling and Speculative Decoding for Efficient Agentic LLM Inference |
| 2611.33985 | 2026-11-25 | MolGPAO: Molecular Generative Pre-trained Autoregressive Octrees with Seamless Speculative Decoding |
| 2611.33004 | 2026-11-24 | LEGOSpec: A Composable and Efficient Framework for Speculative Draft Design and Training |
| 2610.13708 | 2026-10-09 | Adaptive DHiSparse: Speculative Decoding over a Load-Adaptive KV Hierarchy |
| 2610.13506 | 2026-10-09 | Lossless Inference Acceleration for ASR via EAGLE-Style Speculative Decoding |


## Cycle 81 fresh ingestion (8 papers, 3 within 6 months)

Query: tree attention speculative. The older ones are cited background only; abstracts in `data/arxiv-cycle81.json`.

| ID | Date | Title |
|---|---|---|
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2611.32855 | 2026-11-24 | Speculative Decoding for Semantic-ID-Based Generative Recommendations |
| 2609.02897 | 2026-07-03 | Margins, Not Windows: Training-Free Per-Step Lossy Speculative Decoding |
| 2604.14682 | 2026-04-16 | Acceptance Dynamics Across Cognitive Domains in Speculative Decoding |
| 2508.08192 | 2025-08-11 | Efficient Speculative Decoding for Llama at Scale: Challenges and Solutions |
| 2505.20776 | 2025-05-27 | SpecExtend: A Drop-in Enhancement for Speculative Decoding of Long Sequences |
| 2502.17421 | 2025-02-24 | LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification |
| 2409.10644 | 2024-09-16 | Improving Multi-candidate Speculative Decoding |


## Cycle 82 fresh ingestion (10 recent, 0 background)

Query: multi-token prediction speculative decoding. Only the recent ones count as fresh; older are cited background. IDs and titles; abstracts in `data/arxiv-cycle82.json`.

| ID | Date | Role | Title |
|---|---|---|---|
| 2612.19421 | 2026-12-11 | fresh | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.05507 | 2026-12-03 | fresh | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2611.37561 | 2026-11-27 | fresh | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | fresh | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.28227 | 2026-11-20 | fresh | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | fresh | Efficient and Robust Drafting with Multi-Token Prediction |
| 2611.07542 | 2026-11-05 | fresh | FlashOffloading: Low-Latency KV Cache Offloading for Long-Context LLM Serving |
| 2611.02780 | 2026-11-02 | fresh | Breaking Temporal Evidence Myopia: Lookahead Prediction-Guided Adaptive Visual Refocusing for Interleaved Multimodal Rea |
| 2610.38331 | 2026-10-28 | fresh | Multi-Token Prediction Done Right |
| 2610.28559 | 2026-10-20 | fresh | Large Flow Language Models |


## Cycle 83 fresh ingestion (8 recent, 0 background)

Query: adaptive speculative decoding. Only recent ones are fresh; older are background. IDs and titles; abstracts in `data/arxiv-cycle83b.json`.

| ID | Date | Role | Title |
|---|---|---|---|
| 2612.31105 | 2026-12-18 | fresh | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.29567 | 2026-12-17 | fresh | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.27335 | 2026-12-16 | fresh | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.26615 | 2026-12-16 | fresh | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26350 | 2026-12-16 | fresh | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.23918 | 2026-12-15 | fresh | SpeCo: Unifying Draft Model Training for Speculative Decoding |
| 2612.21876 | 2026-12-14 | fresh | WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding |
| 2612.19754 | 2026-12-12 | fresh | When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-D |


## Cycle 86 fresh ingestion (10 recent, 0 background)

Query: speculative decoding multi-token (retried after one timeout). IDs and titles; abstracts in `data/arxiv-cycle86.json`.

| ID | Date | Title |
|---|---|---|
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.05507 | 2026-12-03 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.33896 | 2026-11-25 | Looped Models are Fast Multi-Token Predictors |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.27554 | 2026-11-20 | Vega-Fafnir: Is Greedy Decoding the Same Decoding? Where Rounding Noise in Speculative Verification Comes From and What  |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |


## Cycle 87 fresh ingestion (10 recent, 0 background)

Query: multi-token prediction draft. IDs and titles; abstracts in `data/arxiv-cycle87.json`.

| ID | Date | Title |
|---|---|---|
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.17856 | 2026-12-11 | Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model |
| 2612.15161 | 2026-12-09 | Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation |
| 2612.06192 | 2026-12-03 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |
| 2611.02780 | 2026-11-02 | Breaking Temporal Evidence Myopia: Lookahead Prediction-Guided Adaptive Visual Refocusing for Interleaved Multimodal Rea |
| 2610.28619 | 2026-10-20 | Adaptive Multi-Token Prediction: How far should we go? |


## Cycle 88 fresh ingestion (10 recent, 0 background)

Query: multi-token prediction loss. IDs and titles; abstracts in `data/arxiv-cycle88.json`.

| ID | Date | Title |
|---|---|---|
| 2611.31966 | 2026-11-24 | On the Information Loss of Multi-Token Prediction: Origin and Solution |
| 2611.08804 | 2026-11-05 | Generative Search and Recommendation at Shopify |
| 2610.24766 | 2026-10-17 | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction |
| 2610.15864 | 2026-10-11 | Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction |
| 2610.04867 | 2026-10-04 | Greedy Local Learning for Language Model Pretraining: Gaps and Objective Design |
| 2610.00888 | 2026-10-01 | Match the Distribution, Not the Compute: Post-Training Multi-Token Prediction Heads |
| 2609.07129 | 2026-09-07 | Line-Coupled Language Model |
| 2608.00434 | 2026-08-01 | AdaMTP: An Adaptive Training Paradigm for Multi-Token Prediction |
| 2606.26744 | 2026-06-25 | HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding with Gated Residual Reduction |
| 2606.24447 | 2026-06-23 | P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling |


## Cycle 89 fresh ingestion (10 recent, 0 background)

Query: speculative decoding acceptance. IDs and titles; abstracts in `data/arxiv-cycle89.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.31111 | 2026-12-18 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding |
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30452 | 2026-12-18 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.26615 | 2026-12-16 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |
| 2612.25909 | 2026-12-16 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding |
| 2612.24012 | 2026-12-15 | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters |


## Cycle 90 fresh ingestion (4 recent, 6 background)

Query: multi-token prediction chain. Only recent ones are fresh; older are background. IDs and titles; abstracts in `data/arxiv-cycle90.json`.

| ID | Date | Role | Title |
|---|---|---|---|
| 2611.02780 | 2026-11-02 | fresh | Breaking Temporal Evidence Myopia: Lookahead Prediction-Guided Adaptive Visual Refocusing for Interleaved Multimodal Rea |
| 2610.21436 | 2026-10-15 | fresh | HyCo: Hybrid Drafting for Cost-Efficient Mobile-Cloud Speculative Decoding |
| 2610.00888 | 2026-10-01 | fresh | Match the Distribution, Not the Compute: Post-Training Multi-Token Prediction Heads |
| 2608.14011 | 2026-08-14 | fresh | EchoRec: Multi-Item Prediction-Empowered Generative Recommendation via Cycle-Consistent Preference Alignment |


## Cycle 91 fresh ingestion (12 recent, 0 background)

Query: speculative decoding tree draft. All recorded entries are recent (<=6 months); older hits are count-only background. IDs and titles; abstracts in `data/arxiv-cycle91.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31111 | 2026-12-18 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding |
| 2612.28261 | 2026-12-17 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |
| 2612.25909 | 2026-12-16 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding |
| 2612.25280 | 2026-12-15 | Zero Entropy Speculative Decoding |
| 2612.23924 | 2026-12-15 | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding |
| 2612.21876 | 2026-12-14 | WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding |
| 2612.18604 | 2026-12-11 | How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding |
| 2612.18073 | 2026-12-11 | PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding |
| 2612.10513 | 2026-12-07 | LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models |
| 2612.05048 | 2026-12-03 | Native Draft Architectures for Speculative Decoding in the Coding Era |


## Cycle 92 fresh ingestion (10 recent, 0 background)

Query: speculative decoding acceptance. IDs and titles; abstracts in `data/arxiv-cycle92.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.31111 | 2026-12-18 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding |
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30452 | 2026-12-18 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.26615 | 2026-12-16 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |
| 2612.25909 | 2026-12-16 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding |
| 2612.24012 | 2026-12-15 | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters |


## Cycle 94 fresh ingestion (10 recent, 0 background)

Query: speculative decoding verification. IDs and titles; abstracts in `data/arxiv-cycle94.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.31111 | 2026-12-18 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding |
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30452 | 2026-12-18 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel |
| 2612.30324 | 2026-12-18 | SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.28261 | 2026-12-17 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding |
| 2612.27335 | 2026-12-16 | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |


## Cycle 95 fresh ingestion (9 recent, 1 background)

Query: multi-token prediction depth. IDs and titles; abstracts in `data/arxiv-cycle95.json`.

| ID | Date | Title |
|---|---|---|
| 2612.12987 | 2026-12-08 | ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching |
| 2610.24766 | 2026-10-17 | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction |
| 2610.01950 | 2026-10-01 | MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference |
| 2609.36860 | 2026-09-29 | IronLLM: Forging Compact Edge-Native Language Models for Real-Time Embodied Intelligence |
| 2608.03624 | 2026-08-04 | LoopMTP: A looped transformer guided by latent multi-token prediction |
| 2608.00434 | 2026-08-01 | AdaMTP: An Adaptive Training Paradigm for Multi-Token Prediction |
| 2607.25852 | 2026-07-28 | AngelSpec: Towards Real-World High Performance Inference with Speculative Decoding |
| 2606.27550 | 2026-06-25 | EntMTP: Accelerating LLM Inference with Entropy Guided Multi Token Prediction |
| 2606.24447 | 2026-06-23 | P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling |


## Cycle 96 fresh ingestion (10 recent, 0 background)

Query: multi-token prediction loss. IDs and titles; abstracts in `data/arxiv-cycle96.json`.

| ID | Date | Title |
|---|---|---|
| 2611.31966 | 2026-11-24 | On the Information Loss of Multi-Token Prediction: Origin and Solution |
| 2611.08804 | 2026-11-05 | Generative Search and Recommendation at Shopify |
| 2610.24766 | 2026-10-17 | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction |
| 2610.15864 | 2026-10-11 | Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction |
| 2610.04867 | 2026-10-04 | Greedy Local Learning for Language Model Pretraining: Gaps and Objective Design |
| 2610.00888 | 2026-10-01 | Match the Distribution, Not the Compute: Post-Training Multi-Token Prediction Heads |
| 2609.07129 | 2026-09-07 | Line-Coupled Language Model |
| 2608.00434 | 2026-08-01 | AdaMTP: An Adaptive Training Paradigm for Multi-Token Prediction |
| 2606.26744 | 2026-06-25 | HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding with Gated Residual Reduction |
| 2606.24447 | 2026-06-23 | P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling |


## Cycle 97 fresh ingestion (4 recent, 6 background)

Query: multi-token prediction chain. IDs and titles; abstracts in `data/arxiv-cycle97.json`.

| ID | Date | Title |
|---|---|---|
| 2611.02780 | 2026-11-02 | Breaking Temporal Evidence Myopia: Lookahead Prediction-Guided Adaptive Visual Refocusing for Interleaved Multimodal Rea |
| 2610.21436 | 2026-10-15 | HyCo: Hybrid Drafting for Cost-Efficient Mobile-Cloud Speculative Decoding |
| 2610.00888 | 2026-10-01 | Match the Distribution, Not the Compute: Post-Training Multi-Token Prediction Heads |
| 2608.14011 | 2026-08-14 | EchoRec: Multi-Item Prediction-Empowered Generative Recommendation via Cycle-Consistent Preference Alignment |


## Cycle 98 fresh ingestion (20 recent, 0 background)

Query: speculative decoding / multi-token prediction (expanded). IDs and titles; abstracts in `data/arxiv-cycle98.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.31111 | 2026-12-18 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding |
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30452 | 2026-12-18 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel |
| 2612.30324 | 2026-12-18 | SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.28261 | 2026-12-17 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding |
| 2612.28142 | 2026-12-17 | Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models |
| 2612.27335 | 2026-12-16 | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.26615 | 2026-12-16 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |
| 2612.25909 | 2026-12-16 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding |
| 2612.25599 | 2026-12-15 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models |
| 2612.25280 | 2026-12-15 | Zero Entropy Speculative Decoding |
| 2612.24012 | 2026-12-15 | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters |
| 2612.23940 | 2026-12-15 | Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing |
| 2612.23924 | 2026-12-15 | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding |
| 2612.23918 | 2026-12-15 | SpeCo: Unifying Draft Model Training for Speculative Decoding |


## Cycle 99 fresh ingestion (12 recent, 0 background)

Query: speculative decoding sampling. IDs and titles; abstracts in `data/arxiv-cycle99.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.25280 | 2026-12-15 | Zero Entropy Speculative Decoding |
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.18073 | 2026-12-11 | PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding |
| 2612.17739 | 2026-12-10 | Reducing Verification and Drafting Costs in Lossless Speculative Decoding |
| 2612.16914 | 2026-12-10 | StackEvolve: How Much Faster Can AI Make State-of-the-Art LLM Systems? |
| 2612.16102 | 2026-12-10 | Don't Waste Tokens: Relaxed Resampling Speculative Decoding (RRSD) for Autoregressive Image Generation |
| 2612.04869 | 2026-12-03 | The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding |
| 2612.00644 | 2026-12-01 | SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.34010 | 2026-11-25 | Asymmetric Speculative Decoding: Unlocking In-Context Learning in Draft Models |
| 2611.33896 | 2026-11-25 | Looped Models are Fast Multi-Token Predictors |


## Cycle 100 fresh ingestion (12 recent, 0 background)

Query: multi-token prediction training. IDs and titles; abstracts in `data/arxiv-cycle100.json`.

| ID | Date | Title |
|---|---|---|
| 2612.28142 | 2026-12-17 | Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models |
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.12987 | 2026-12-08 | ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching |
| 2612.06192 | 2026-12-03 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs |
| 2612.05507 | 2026-12-03 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2611.38571 | 2026-11-28 | SLAI T-Rex-V2: Full-Stack Post-Training, RL Infrastructure, and Agentic Modeling for Operations Research on Ascend Super |
| 2611.37561 | 2026-11-27 | DMTP: A Better First Token for Block Drafting via MTP |
| 2611.34092 | 2026-11-25 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach |
| 2611.31966 | 2026-11-24 | On the Information Loss of Multi-Token Prediction: Origin and Solution |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.10162 | 2026-11-06 | M5-TTS: A Mini-Scale Multilingual and Multi-Dialect Text-to-Speech Language Model with Multi-Token Prediction |
| 2611.08804 | 2026-11-05 | Generative Search and Recommendation at Shopify |


## Cycle 101 fresh ingestion (12 recent, 0 background)

Query: speculative decoding efficiency. IDs and titles; abstracts in `data/arxiv-cycle101.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30324 | 2026-12-18 | SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.28261 | 2026-12-17 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding |
| 2612.27335 | 2026-12-16 | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.23699 | 2026-12-15 | Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding |
| 2612.23679 | 2026-12-15 | CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention |
| 2612.22688 | 2026-12-14 | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading |
| 2612.19421 | 2026-12-11 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models |
| 2612.19412 | 2026-12-11 | Consolidating Specialized Drafters for Multi-Domain Speculative Decoding |
| 2612.15798 | 2026-12-09 | Beyond the Homogeneity Wall: A System-Level Perspective on Emerging Accelerators for Heterogeneous Agent Serving Cluster |
| 2612.13901 | 2026-12-08 | ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum |


## Cycle 102 fresh ingestion (12 recent, 0 background)

Query: speculative decoding head. IDs and titles; abstracts in `data/arxiv-cycle102.json`.

| ID | Date | Title |
|---|---|---|
| 2612.25909 | 2026-12-16 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding |
| 2612.23940 | 2026-12-15 | Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing |
| 2612.05572 | 2026-12-03 | LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs |
| 2612.05507 | 2026-12-03 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training |
| 2612.02985 | 2026-12-02 | LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models |
| 2612.01806 | 2026-12-01 | Trailblazer: Speculative Trajectory Decoding for Faster Autoregressive Driving VLAs |
| 2611.40301 | 2026-11-30 | ReCue: Hidden-State Recycling for Vision-Language Speculative Decoding |
| 2611.35587 | 2026-11-26 | Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU |
| 2611.31638 | 2026-11-23 | Wavefront: Low-Rank Drafting with Parallel Causal Refinement for Speculative Decoding |
| 2611.28227 | 2026-11-20 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| 2611.25813 | 2026-11-19 | Efficient and Robust Drafting with Multi-Token Prediction |
| 2611.21839 | 2026-11-16 | VisHead-Spec: Head-Routed Visual Attention for Multimodal Speculative Decoding |


## Cycle 103 fresh ingestion (12 recent, 0 background)

Query: speculative decoding model. IDs and titles; abstracts in `data/arxiv-cycle103.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.31111 | 2026-12-18 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding |
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30452 | 2026-12-18 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel |
| 2612.30324 | 2026-12-18 | SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.28261 | 2026-12-17 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding |
| 2612.27335 | 2026-12-16 | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.26615 | 2026-12-16 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |


## Cycle 104 fresh ingestion (12 recent, 0 background)

Query: speculative decoding latency. IDs and titles; abstracts in `data/arxiv-cycle104.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31105 | 2026-12-18 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving |
| 2612.30452 | 2026-12-18 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel |
| 2612.27335 | 2026-12-16 | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.26615 | 2026-12-16 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.25599 | 2026-12-15 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models |
| 2612.24012 | 2026-12-15 | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters |
| 2612.23924 | 2026-12-15 | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding |
| 2612.23918 | 2026-12-15 | SpeCo: Unifying Draft Model Training for Speculative Decoding |
| 2612.22688 | 2026-12-14 | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading |
| 2612.22271 | 2026-12-14 | Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving |


## Cycle 105 fresh ingestion (12 recent, 0 background)

Query: speculative decoding verifier. IDs and titles; abstracts in `data/arxiv-cycle105.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31275 | 2026-12-18 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding |
| 2612.26615 | 2026-12-16 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving |
| 2612.26350 | 2026-12-16 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models |
| 2612.26162 | 2026-12-16 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding |
| 2612.26034 | 2026-12-16 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference |
| 2612.25280 | 2026-12-15 | Zero Entropy Speculative Decoding |
| 2612.23924 | 2026-12-15 | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding |
| 2612.23699 | 2026-12-15 | Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding |
| 2612.22688 | 2026-12-14 | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading |
| 2612.21876 | 2026-12-14 | WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding |
| 2612.19820 | 2026-12-12 | SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs |
| 2612.19754 | 2026-12-12 | When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-D |


## Cycle 106 fresh ingestion (6 recent, 3 background)

Query: multi-token prediction hierarchical. IDs and titles; abstracts fetched as titles only in `data/arxiv-cycle106.json`.

| ID | Date | Title |
|---|---|---|
| 2610.15864 | 2026-10-11 | Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction |
| 2610.13506 | 2026-10-09 | Lossless Inference Acceleration for ASR via EAGLE-Style Speculative Decoding |
| 2609.21709 | 2026-09-18 | SignGPT: Toward LLM-Mediated Sign Language Interaction through Gloss-Free Translation and Generation |
| 2608.15454 | 2026-08-16 | Dynamic Multi-Byte Prediction With Hierarchical Language Models |
| 2608.05806 | 2026-08-06 | Hierarchical Latent Prediction for Language Models |
| 2607.18839 | 2026-07-21 | HPD-Parsing: Hierarchical Parallel Document Parsing |


## Cycle 107 fresh ingestion (12 recent, 0 background)

Query: learning rate small language model. IDs and titles; abstracts in `data/arxiv-cycle107.json`.

| ID | Date | Title |
|---|---|---|
| 2612.22587 | 2026-12-14 | Random-Token Replacement Shifts Grammatical Errors Toward Frequent Words |
| 2612.21267 | 2026-12-14 | Drift and Distance: When Is Score Centering Enough in Asynchronous RL? |
| 2612.18878 | 2026-12-11 | Multi-Stream Residuals Carry Their Own Bias |
| 2612.14880 | 2026-12-09 | Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model |
| 2612.09576 | 2026-12-06 | Residence and Escape in Stochastic AdamW |
| 2612.01273 | 2026-12-01 | Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization |
| 2611.40743 | 2026-11-30 | Selective Weight Decay Opens Two Mismatches Between a Language Model and Its Embedding Table |
| 2612.19103 | 2026-11-27 | RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Sca |
| 2611.33887 | 2026-11-25 | The Gradient Difference Induced by Detaching the Denominator in QK Normalization |
| 2611.26084 | 2026-11-19 | RL Can Only Reinforce What It Sees Succeed |
| 2611.23832 | 2026-11-18 | A System 1 Decision Model for Medical Multiple-Choice Questions Built on Frozen Language Models |
| 2611.13545 | 2026-11-10 | Closing the BF16-FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding |


## Cycle 109 fresh ingestion (12 recent, 0 background)

Query: learning rate decay transformer. IDs and titles; abstracts in `data/arxiv-cycle109.json`.

| ID | Date | Title |
|---|---|---|
| 2612.25545 | 2026-12-15 | Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics |
| 2612.08132 | 2026-11-30 | Beyond Vision-Language Pretraining: Distilling Longitudinal ECGs into Chest X-Ray Models |
| 2611.26201 | 2026-11-19 | Learn, Freeze, and Transfer an Activation Function Across Architectures |
| 2611.13297 | 2026-11-09 | Domain adaptation of a video Foundation model for Heart Failure Diagnosis from Echocardiography |
| 2610.37062 | 2026-10-27 | EnergyCal: Taming Loss Spikes in Muon-Family Optimizers for Sparse MoE Training |
| 2610.21993 | 2026-10-15 | Data-Efficient ConvNeXt Pretraining for High-Resolution Sentinel-1 GRD SAR Representation Learning |
| 2610.00423 | 2026-09-30 | The Life Cycle of a Massive Activation: Stochastic Birth, Weight-Decay-Driven Growth, and Competitive Consolidation |
| 2609.35392 | 2026-09-28 | The Hidden Ratio in Adam: Stable Structure, Compression, and Sign Dynamics |
| 2609.26679 | 2026-09-22 | A Spectral Theory of Grokking: Weight Decay induces Feature Learning |
| 2609.09863 | 2026-09-09 | Pretraining and Distillation Matter More Than Architecture Family for Label-Free Single-Cell Classification |
| 2608.16958 | 2026-08-16 | ORViT-DR: Ordinally-Robust Hybrid ViT for Low-Resolution Diabetic Retinopathy Grading |
| 2608.09417 | 2026-08-10 | Why Post-Norm Transformers Collapse: Attention Amplification and Gradient Repair Failure |


## Cycle 112 fresh ingestion (20 recent, 0 background)

Query: cs.LG inference (broad, to guarantee recent hits). IDs and titles; abstracts in `data/arxiv-cycle112.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31335 | 2026-12-18 | One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall |
| 2612.31333 | 2026-12-18 | FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones |
| 2612.31265 | 2026-12-18 | Decentralized Agent Swarms: How Do Agents Communicate and Coordinate? |
| 2612.31103 | 2026-12-18 | Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference |
| 2612.31082 | 2026-12-18 | Physiological world models need an explicit model of observation |
| 2612.31047 | 2026-12-18 | Machine-learning-based thunderstorm guidance from NWP: Quantification of the benefit of convection-permitting simulation |
| 2612.31042 | 2026-12-18 | Robust neural inference for gravitational waves through test-time adaptation |
| 2612.30997 | 2026-12-18 | iPFN: Prior-Fitted Networks for Individualized and Average Causal Effect Estimation under Network Interference |
| 2612.30995 | 2026-12-18 | Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models |
| 2612.30937 | 2026-12-18 | Propagation-Aware Roll-in Training for Long-Horizon World Model Prediction |
| 2612.30890 | 2026-12-18 | A four-branch contrastive learning framework for metabolite identification from tandem mass spectra |
| 2612.30880 | 2026-12-18 | MAGI v1.0: Fast multi-stage Monte Carlo particle simulations via a conditional variational autoencoder |
| 2612.30871 | 2026-12-18 | Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models |
| 2612.30845 | 2026-12-18 | The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters |
| 2612.30823 | 2026-12-18 | Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference |
| 2612.30736 | 2026-12-18 | Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning |
| 2612.30670 | 2026-12-18 | Learning to Resist Poisoned Memories: An Empirical Analysis |
| 2612.30663 | 2026-12-18 | Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging |
| 2612.30534 | 2026-12-18 | When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniq |
| 2612.30508 | 2026-12-18 | Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models |


## Cycle 113 fresh ingestion (20 recent, 0 background)

Query: cs.LG inference. IDs and titles; abstracts in `data/arxiv-cycle113.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31335 | 2026-12-18 | One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall |
| 2612.31333 | 2026-12-18 | FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones |
| 2612.31265 | 2026-12-18 | Decentralized Agent Swarms: How Do Agents Communicate and Coordinate? |
| 2612.31103 | 2026-12-18 | Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference |
| 2612.31082 | 2026-12-18 | Physiological world models need an explicit model of observation |
| 2612.31047 | 2026-12-18 | Machine-learning-based thunderstorm guidance from NWP: Quantification of the benefit of convection-permitting simulation |
| 2612.31042 | 2026-12-18 | Robust neural inference for gravitational waves through test-time adaptation |
| 2612.30997 | 2026-12-18 | iPFN: Prior-Fitted Networks for Individualized and Average Causal Effect Estimation under Network Interference |
| 2612.30995 | 2026-12-18 | Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models |
| 2612.30937 | 2026-12-18 | Propagation-Aware Roll-in Training for Long-Horizon World Model Prediction |
| 2612.30890 | 2026-12-18 | A four-branch contrastive learning framework for metabolite identification from tandem mass spectra |
| 2612.30880 | 2026-12-18 | MAGI v1.0: Fast multi-stage Monte Carlo particle simulations via a conditional variational autoencoder |
| 2612.30871 | 2026-12-18 | Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models |
| 2612.30845 | 2026-12-18 | The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters |
| 2612.30823 | 2026-12-18 | Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference |
| 2612.30736 | 2026-12-18 | Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning |
| 2612.30670 | 2026-12-18 | Learning to Resist Poisoned Memories: An Empirical Analysis |
| 2612.30663 | 2026-12-18 | Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging |
| 2612.30534 | 2026-12-18 | When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniq |
| 2612.30508 | 2026-12-18 | Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models |


## Cycle 114 fresh ingestion (20 recent, 0 background)

Query: cs.LG optimization. IDs and titles; abstracts in `data/arxiv-cycle114.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31360 | 2026-12-18 | WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion |
| 2612.31356 | 2026-12-18 | Optimal Sequential Calibration |
| 2612.31324 | 2026-12-18 | A Multi-Compartment Pickup and Delivery Problem: Parallel and Reinforcement Learning-Guided ALNS Approach |
| 2612.31191 | 2026-12-18 | Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers |
| 2612.31135 | 2026-12-18 | CLASP: Elastic Shape Clustering of Closed Curves |
| 2612.31108 | 2026-12-18 | Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining |
| 2612.31107 | 2026-12-18 | SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing |
| 2612.31103 | 2026-12-18 | Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference |
| 2612.31042 | 2026-12-18 | Robust neural inference for gravitational waves through test-time adaptation |
| 2612.31040 | 2026-12-18 | Convergence-theory-aligned learning for multigrid smoothers: generalization from minimal data |
| 2612.30987 | 2026-12-18 | One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates |
| 2612.30943 | 2026-12-18 | Likelihood Learning via Measurement Plug-and-Play for Inverse Problems |
| 2612.30934 | 2026-12-18 | GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group |
| 2612.30914 | 2026-12-18 | Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues |
| 2612.30871 | 2026-12-18 | Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models |
| 2612.30845 | 2026-12-18 | The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters |
| 2612.30808 | 2026-12-18 | Minimum Information for Bounded Regret: Greedy Maximum-Likelihood Learning with Deterministic Feedback |
| 2612.30696 | 2026-12-18 | The information cost of depth in random ReLU networks |
| 2612.30693 | 2026-12-18 | Learning Dynamics for Feedback-Aware Recursive Self-Improvement |
| 2612.30689 | 2026-12-18 | Quantum Algorithms for Risk-Sensitive Bandits: Matching Upper and Lower Bounds for Quantum CVaR Estimation |


## Cycle 115 fresh ingestion (20 recent, 0 background)

Query: cs.LG weight decay. IDs and titles; abstracts in `data/arxiv-cycle115.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30934 | 2026-12-18 | GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group |
| 2612.29615 | 2026-12-17 | Selecting Weight Decay Parameters in a Single Pass |
| 2612.25545 | 2026-12-15 | Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics |
| 2612.24452 | 2026-12-15 | Coupled Weight Decay Inflates Forgetting in Continual Learning |
| 2612.23664 | 2026-12-15 | InDIM: Compact Encoders for Indian Languages |
| 2612.21198 | 2026-12-13 | Practical Implications of Softmax and Cross-Entropy Numerical Issues |
| 2612.15423 | 2026-12-09 | One-Step Feature Learning in Two-Layer Networks: Polynomial Features |
| 2612.13412 | 2026-12-08 | Order, Exposure, or Support? Disentangling Curriculum Effects on Grokking |
| 2612.12720 | 2026-12-08 | VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning |
| 2612.12218 | 2026-12-07 | Backpropagation-Free Local Unsupervised Learning on Recurrent Neural Circuits |
| 2612.10452 | 2026-12-07 | The Structural Bias of $\ell_2$-Regularized Cross-Entropy Heads in Class-Incremental Learning: Characterization, Limits, |
| 2612.09583 | 2026-12-06 | The Role of Weight Decay in Training Data Reconstruction from Feature-Learning Networks |
| 2612.09576 | 2026-12-06 | Residence and Escape in Stochastic AdamW |
| 2612.05505 | 2026-12-03 | Language Model Circuits Use Fewer Neurons at Higher Learning Rates |
| 2612.03180 | 2026-12-02 | Algebraic Generalization through Coherent Bridges: Grokking as a Delayed Regime |
| 2612.01711 | 2026-12-01 | Noise Effects of CD-1 Training near the Mode-Learning Transition in Restricted Boltzmann Machines |
| 2611.40743 | 2026-11-30 | Selective Weight Decay Opens Two Mismatches Between a Language Model and Its Embedding Table |
| 2611.37201 | 2026-11-27 | Stochastic Gradient Descent Dynamics in Neural Networks with Exponential Spline Activations |
| 2611.35176 | 2026-11-25 | Predicting Pulse Responses in Water Radiolysis with Compact World Models |
| 2611.30005 | 2026-11-23 | Training Dynamics of Large State-Transition Models |


## Cycle 116 fresh ingestion (20 recent, 0 background)

Query: cs.LG regularization. IDs and titles; abstracts in `data/arxiv-cycle116.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31348 | 2026-12-18 | Modeling Unseen Data with Structural Curvature Decomposition Generates Accurate Predictions of Gene Expression in Divers |
| 2612.30943 | 2026-12-18 | Likelihood Learning via Measurement Plug-and-Play for Inverse Problems |
| 2612.30934 | 2026-12-18 | GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group |
| 2612.30871 | 2026-12-18 | Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models |
| 2612.30736 | 2026-12-18 | Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning |
| 2612.30612 | 2026-12-18 | Edge-Aware Constrained Graph Hamiltonian Networks for Chaotic Dynamics Prediction |
| 2612.30443 | 2026-12-18 | BRAID: Weaving Multiple Solution Branches in Multi-Modal PDEs |
| 2612.30292 | 2026-12-18 | Joint learning of observation weights and directional penalties in physics-guided few-shot regression |
| 2612.30242 | 2026-12-18 | Echo states, synchronization, and universality for continuous-time recurrent neural networks |
| 2612.30238 | 2026-12-18 | BBQ: Regularizing Binary Scalar Quantization via Batch Normalization |
| 2612.30058 | 2026-12-18 | Reflected Fenchel-Young Conformal Calibration for Decision-Aware Contextual Robust Optimization |
| 2612.29898 | 2026-12-18 | Fair-LoRA: A Unified LoRA Framework for Fairness-Aware Medical Vision-Language Model Fine-Tuning |
| 2612.29727 | 2026-12-17 | Defense Against Latent Adversarial Behaviors In Open-Weight LLMs |
| 2612.29687 | 2026-12-17 | L1-Regularized Logistic Regression and Conditional Mutual Information for Candidate Parent Selection in the K2 Algorithm |
| 2612.29615 | 2026-12-17 | Selecting Weight Decay Parameters in a Single Pass |
| 2612.29573 | 2026-12-17 | Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series |
| 2612.29415 | 2026-12-17 | DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models |
| 2612.29209 | 2026-12-17 | Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale |
| 2612.29158 | 2026-12-17 | Curvilinear search via constraint curvature |
| 2612.29033 | 2026-12-17 | HyperBeam: Codebook-based beamforming for NextG networks |


## Cycle 117 fresh ingestion (20 recent, 0 background)

Query: cs.LG warmup. IDs and titles; abstracts in `data/arxiv-cycle117.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30414 | 2026-12-18 | Curriculum scheduled multi objective reinforcement learning with physical plausibility terms for structure based ligand  |
| 2612.22775 | 2026-12-14 | FLEX-Edit: Constraint-Adaptive Molecular Editing with Mode-Aware Reward Optimization |
| 2612.14880 | 2026-12-09 | Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model |
| 2612.12855 | 2026-12-08 | When Early Gains Mislead: Distributional Warmup, Checkpoints, and the Risk of Choosing a Training Regime |
| 2611.29579 | 2026-11-22 | From Learning Rates to Rotational Schedules: Finite-Horizon Theory on the Sphere |
| 2611.28502 | 2026-11-21 | Shoonya: Zero-Socket In-Process Small Language Models for Graph Databases with Schema-Epoch KV Caching, Live Catalog Log |
| 2612.27688 | 2026-11-19 | StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment |
| 2611.20995 | 2026-11-16 | CONGA: Compiling Gaussian Fiber Geometry for Structured Bayesian Inference |
| 2611.20334 | 2026-11-15 | Residual-Tail-Informed Flow Matching for Time Series Anomaly Detection |
| 2611.12728 | 2026-11-09 | Safe Reinforcement Learning for Multi-Turn Clinical Agents: When Dense Rewards Beat Outcome Rewards |
| 2611.00452 | 2026-10-30 | Compositional Self-Improvement: Promises and Pitfalls |
| 2610.37914 | 2026-10-27 | Muon Makes the First Mixture-of-Experts Layer Harder to Balance |
| 2610.27714 | 2026-10-20 | When Does Experience Memory Help Closed-Loop LLM Driving Agents? A Controlled Evaluation with Resampled Warmup Pools, To |
| 2610.22230 | 2026-10-15 | Architecting for Hardware Diversity: Meta's End-to-End Co-Design for High-Performance AI Training on AMD GPUs |
| 2610.22099 | 2026-10-15 | TIPS: A Tiny Inference-time Policy for Scaling in Diffusion Language Models |
| 2610.20669 | 2026-10-14 | Value-Informed Schedule Trimming for Accelerated Sequential Monte Carlo Guidance in Discrete Diffusion |
| 2610.19302 | 2026-10-13 | DTDD: Divergence-Triggered Dynamic Distillation for Reliable On-Policy Supervision |
| 2610.17285 | 2026-10-12 | Which Geometry on Which Layer? Measured Sign-Spectral Assignment in Mixed-Optimizer Training |
| 2610.16518 | 2026-10-12 | Asymptotic Risk of Learning-Rate Schedules for Least-Squares Regression with Discretely Distributed Features |
| 2610.11146 | 2026-10-08 | What Transfers from Training-Only Priors? Separating Knowledge, Ordinal Targets, and Optimization |


## Cycle 118 fresh ingestion (20 recent, 0 background)

Query: cs.LG learning rate schedule. IDs and titles; abstracts in `data/arxiv-cycle118.json`.

| ID | Date | Title |
|---|---|---|
| 2612.02713 | 2026-12-01 | Attention to Quantiles: Statistical Theory for Regularized SGD |
| 2612.01449 | 2026-12-01 | On fast hyperparameter transfer across width and training horizon |
| 2611.30467 | 2026-11-23 | SGD Selects Initialization-Dependent Representation in Overparameterized ReLU Networks |
| 2611.21596 | 2026-11-16 | SADL: On the Demand-Supply Geometry of Representation Collapse |
| 2611.16560 | 2026-11-12 | When and How SignSGD Outperforms SGD: A Functional Scaling Law Perspective |
| 2611.11457 | 2026-11-08 | MOMENT-DP: Momentum Aware Evaluation of Correlated Noise for Differentially Private Training |
| 2611.05191 | 2026-11-03 | Stepsize modulation for cross entropy from local quadratic optimization |
| 2611.01929 | 2026-11-01 | Watch Your Step: Adam's Margin Maximization Bias Depends on the Learning Rate Schedule |
| 2610.41074 | 2026-10-29 | Where, When, and How Many Bits? Scaling Laws for SGD with Stochastic Rounding |
| 2610.40362 | 2026-10-29 | Your LR Schedule May Not Be Principled: Effective Learning Rate Scheduling in Weight-Normalized Training |
| 2610.35280 | 2026-10-26 | Self-Supervised Pretraining for PHM: What Transfers, What Does Not, and What Federating It Costs |
| 2610.33826 | 2026-10-24 | Reactive Optimizers |
| 2610.31551 | 2026-10-22 | Fine-Grained Analysis of Catastrophic Forgetting in Continual Learning via Algorithmic Stability |
| 2610.29348 | 2026-10-21 | Data Schedules and Learning Rate Schedules Should Be Designed Together |
| 2610.28072 | 2026-10-20 | MuPACE: Learning to Pace Muon for LoRA Fine-Tuning |
| 2610.16518 | 2026-10-12 | Asymptotic Risk of Learning-Rate Schedules for Least-Squares Regression with Discretely Distributed Features |
| 2610.03983 | 2026-10-02 | $\tilde{O}(\sqrt{T})$ Regret and Polylogarithmic Constraint Violation for COCO |
| 2610.00446 | 2026-09-30 | Exact information accounting for SGD methods |
| 2609.37169 | 2026-09-29 | Trajectory Soup: Pushing the Compute-Scaling Frontier of LLM Mid-training via Diverse Trajectories |
| 2609.34915 | 2026-09-28 | Muon Sublates the Edge of Stability in LLM Pretraining: What Persists and What Changes |


## Cycle 119 fresh ingestion (20 recent, 0 background)

Query: cs.LG initialization. IDs and titles; abstracts in `data/arxiv-cycle119.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31328 | 2026-12-18 | SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions |
| 2612.31309 | 2026-12-18 | Can Misalignment Spiral out of Control in AI Agent Teams? |
| 2612.31047 | 2026-12-18 | Machine-learning-based thunderstorm guidance from NWP: Quantification of the benefit of convection-permitting simulation |
| 2612.30936 | 2026-12-18 | Probabilistic Reconstruction of Cosmic Fields from Galaxy Point-Cloud Data |
| 2612.30834 | 2026-12-18 | ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing |
| 2612.30801 | 2026-12-18 | Does Regret Matching Converge in Potential Games? |
| 2612.30743 | 2026-12-18 | Full Parameter Extraction on Multilayer Transformers with Discrete Token-ID Inputs |
| 2612.30519 | 2026-12-18 | Quantum-Inspired Hyperparameter Optimization for Driver Monitoring Models |
| 2612.30497 | 2026-12-18 | FlashAttention Backward Pass on a NoC-Connected Core Grid |
| 2612.30374 | 2026-12-18 | COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation |
| 2612.30221 | 2026-12-18 | FOCO: Test-Time Refinement for PDE Surrogates via Flow Corrector |
| 2612.30186 | 2026-12-18 | Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts |
| 2612.30147 | 2026-12-18 | Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning |
| 2612.30119 | 2026-12-18 | Personalized Federated Diffusion for Client-Specific Distribution Estimation |
| 2612.30035 | 2026-12-18 | Optimal All-Time Approximation and Width Separation in Fixed ReLU Recurrences |
| 2612.29895 | 2026-12-18 | TREFIN: Interpretable Financial Forecasting through Typed State Dynamics |
| 2612.29789 | 2026-12-17 | DiPA-WM: Diffusion Policy Adaptation with Continual World Modeling |
| 2612.29673 | 2026-12-17 | SuperFloat: A Parameter-Aware Numeric Format for Efficient Deep Learning Inference |
| 2612.29664 | 2026-12-17 | Optimum-Path Forest-Guided Initialization for Dynamic Sparse Restricted Boltzmann Machines |
| 2612.29617 | 2026-12-17 | Jet tagging with a single qubit |


## Cycle 120 fresh ingestion (20 recent, 0 background)

Query: cs.LG optimizer. IDs and titles; abstracts in `data/arxiv-cycle120.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31360 | 2026-12-18 | WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion |
| 2612.31356 | 2026-12-18 | Optimal Sequential Calibration |
| 2612.31324 | 2026-12-18 | A Multi-Compartment Pickup and Delivery Problem: Parallel and Reinforcement Learning-Guided ALNS Approach |
| 2612.31191 | 2026-12-18 | Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers |
| 2612.31135 | 2026-12-18 | CLASP: Elastic Shape Clustering of Closed Curves |
| 2612.31108 | 2026-12-18 | Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining |
| 2612.31107 | 2026-12-18 | SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing |
| 2612.31103 | 2026-12-18 | Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference |
| 2612.31042 | 2026-12-18 | Robust neural inference for gravitational waves through test-time adaptation |
| 2612.31040 | 2026-12-18 | Convergence-theory-aligned learning for multigrid smoothers: generalization from minimal data |
| 2612.30987 | 2026-12-18 | One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates |
| 2612.30943 | 2026-12-18 | Likelihood Learning via Measurement Plug-and-Play for Inverse Problems |
| 2612.30934 | 2026-12-18 | GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group |
| 2612.30914 | 2026-12-18 | Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues |
| 2612.30871 | 2026-12-18 | Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models |
| 2612.30845 | 2026-12-18 | The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters |
| 2612.30808 | 2026-12-18 | Minimum Information for Bounded Regret: Greedy Maximum-Likelihood Learning with Deterministic Feedback |
| 2612.30696 | 2026-12-18 | The information cost of depth in random ReLU networks |
| 2612.30693 | 2026-12-18 | Learning Dynamics for Feedback-Aware Recursive Self-Improvement |
| 2612.30689 | 2026-12-18 | Quantum Algorithms for Risk-Sensitive Bandits: Matching Upper and Lower Bounds for Quantum CVaR Estimation |


## Cycle 121 fresh ingestion (20 recent, 0 background)

Query: cs.LG training dynamics. IDs and titles; abstracts in `data/arxiv-cycle121.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30415 | 2026-12-18 | From Generalization to Memorization: Training Regimes of Diffusion Models for Scientific Datasets |
| 2612.29835 | 2026-12-18 | Understanding Edge of Stability in Rank-1 Linear Models for Binary Classification |
| 2612.29385 | 2026-12-17 | Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint |
| 2612.25563 | 2026-12-15 | Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment |
| 2612.22409 | 2026-12-14 | No Forgetting to Recover: A Calibration Battery Dissolves the Apparent Training Dynamics of Iterating Judge-Label DPO |
| 2612.20740 | 2026-12-13 | Test-Time Training for Pretrained LLMs: An Empirical Study of Limited Fast-Weight Utilization |
| 2612.20275 | 2026-12-12 | A Frozen Gaussian Comparison for High-Dimensional Training Dynamics |
| 2612.20162 | 2026-12-12 | The Harder-Narasimhan Filtration of Training Dynamics |
| 2612.13817 | 2026-12-08 | Law of Large Numbers and Central Limit Theorem for Trained Compositional Networks |
| 2612.05267 | 2026-12-03 | Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference |
| 2612.04189 | 2026-12-02 | Infinite Fourier Features: A Harmonic Generalization of Fourier Feature Networks |
| 2611.41539 | 2026-11-30 | LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics |
| 2611.39758 | 2026-11-29 | Steepest Paths First: The Initial Fisher Geometry of Reasoning RL |
| 2611.37934 | 2026-11-27 | A Quantum Duality for Grokking Transformers |
| 2611.37193 | 2026-11-27 | Hierarchical Permutation Consistency Learning for Self-Conditioned End-to-End Speaker Diarization |
| 2611.34452 | 2026-11-25 | Global Convergence of Second-Order Methods for Physics-Informed Neural Networks in the Overparameterized Limit |
| 2611.33825 | 2026-11-25 | On Grokking and the Dynamics of Generalization |
| 2611.32515 | 2026-11-24 | Branch and Consolidate: A Unified Recipe for Multi-Teacher On-Policy Distillation |
| 2611.30141 | 2026-11-23 | Reading the Tea Leaves, Again: Can Large Language Models Predict Language Model Training Runs? |
| 2611.30005 | 2026-11-23 | Training Dynamics of Large State-Transition Models |


## Cycle 122 fresh ingestion (20 recent, 0 background)

Query: cs.LG generalization. IDs and titles; abstracts in `data/arxiv-cycle122.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31348 | 2026-12-18 | Modeling Unseen Data with Structural Curvature Decomposition Generates Accurate Predictions of Gene Expression in Divers |
| 2612.31335 | 2026-12-18 | One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall |
| 2612.31333 | 2026-12-18 | FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones |
| 2612.31328 | 2026-12-18 | SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions |
| 2612.31309 | 2026-12-18 | Can Misalignment Spiral out of Control in AI Agent Teams? |
| 2612.31306 | 2026-12-18 | IWCAE: Importance-Weighted Conditional Autoencoders for Domain-Adaptive Generative Modeling |
| 2612.31191 | 2026-12-18 | Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers |
| 2612.31173 | 2026-12-18 | Same Explanations, Opposite Effects: How Data Construction Shapes WebPRM Judgment |
| 2612.31163 | 2026-12-18 | ALP-FINEv1.0: Investigating kilometre-scale super-resolution for bias-corrected climate projections over Switzerland |
| 2612.31122 | 2026-12-18 | External Knowledge Augmented Anomaly Detection |
| 2612.31108 | 2026-12-18 | Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining |
| 2612.31103 | 2026-12-18 | Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference |
| 2612.31040 | 2026-12-18 | Convergence-theory-aligned learning for multigrid smoothers: generalization from minimal data |
| 2612.31029 | 2026-12-18 | A Competitive Mean Absolute Error Does Not Demonstrate Localization: Control Protocol and Benchmarks for Sensor-Agnostic |
| 2612.31026 | 2026-12-18 | A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2 |
| 2612.30999 | 2026-12-18 | Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters |
| 2612.30997 | 2026-12-18 | iPFN: Prior-Fitted Networks for Individualized and Average Causal Effect Estimation under Network Interference |
| 2612.30987 | 2026-12-18 | One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates |
| 2612.30953 | 2026-12-18 | Lagrangian Neural Fields: Mesh-Agnostic Riemannian Learning of Infinite-Dimensional Lagrangian Dynamics |
| 2612.30947 | 2026-12-18 | Inspectable Control for Structure-Preserving Software Regeneration |


## Cycle 123 fresh ingestion (20 recent, 0 background)

Query: cs.LG scaling. IDs and titles; abstracts in `data/arxiv-cycle123.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31335 | 2026-12-18 | One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall |
| 2612.31333 | 2026-12-18 | FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones |
| 2612.31324 | 2026-12-18 | A Multi-Compartment Pickup and Delivery Problem: Parallel and Reinforcement Learning-Guided ALNS Approach |
| 2612.31290 | 2026-12-18 | Polynomial-Time Handovers from Strict and Degenerate Saddles to Local Polyak-Lojasiewicz Basins in Deep Learning |
| 2612.31265 | 2026-12-18 | Decentralized Agent Swarms: How Do Agents Communicate and Coordinate? |
| 2612.31170 | 2026-12-18 | Easy Scaling with Batched Transformers |
| 2612.31163 | 2026-12-18 | ALP-FINEv1.0: Investigating kilometre-scale super-resolution for bias-corrected climate projections over Switzerland |
| 2612.31146 | 2026-12-18 | FlashTransducer: Memory-Efficient RNN-T with IO Awareness |
| 2612.31122 | 2026-12-18 | External Knowledge Augmented Anomaly Detection |
| 2612.31084 | 2026-12-18 | One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes |
| 2612.31051 | 2026-12-18 | State-Space, Attention or Hybrid? PRIMA: A Family of Foundation Models for Protein-Protein Interactions |
| 2612.30995 | 2026-12-18 | Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models |
| 2612.30936 | 2026-12-18 | Probabilistic Reconstruction of Cosmic Fields from Galaxy Point-Cloud Data |
| 2612.30934 | 2026-12-18 | GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group |
| 2612.30914 | 2026-12-18 | Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues |
| 2612.30823 | 2026-12-18 | Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference |
| 2612.30820 | 2026-12-18 | CorticAll: A Universal Intracortical Decoder For Communication BCIs |
| 2612.30777 | 2026-12-18 | Pl@ntDINO: Learning from Crowdsourced Plant Images at Global Scale |
| 2612.30727 | 2026-12-18 | Multiscale Localised Hodge Energy Signatures: Quantifying Topology and Geometry in Networks |
| 2612.30694 | 2026-12-18 | Adaptive Data Analysis Beyond the Privacy Barrier |


## Cycle 124 fresh ingestion (12 recent, 8 background)

Query: cs.LG learning rate decay. IDs and titles; abstracts in `data/arxiv-cycle124.json`.

| ID | Date | Title |
|---|---|---|
| 2612.23664 | 2026-12-15 | InDIM: Compact Encoders for Indian Languages |
| 2612.14880 | 2026-12-09 | Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model |
| 2611.12769 | 2026-11-09 | Learning Rate Decay Can Exponentially Accelerate SGD for Global Optimization of Nonconvex Functions |
| 2611.05546 | 2026-11-03 | FedSharp: Byzantine Robust Decentralized Federated Learning Under Noisy Channel |
| 2610.35113 | 2026-10-26 | UTA: Universal Training Adaptive Learning Rate Decay |
| 2610.31551 | 2026-10-22 | Fine-Grained Analysis of Catastrophic Forgetting in Continual Learning via Algorithmic Stability |
| 2610.05329 | 2026-10-04 | Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization |
| 2609.32195 | 2026-09-26 | High-Probability Guarantees for SGD under $β$-Heavy-Tailed Gradient Noise |
| 2608.28442 | 2026-08-28 | Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining |
| 2608.01284 | 2026-08-02 | Training nGPT |
| 2607.22444 | 2026-07-24 | Hyperball May Not Be a Free Lunch |
| 2606.25086 | 2026-06-23 | Training for the Model You Return: Improving Optimization for Iterate-Averaged Language Models |


## Cycle 125 fresh ingestion (20 recent, 0 background)

Query: cs.LG batch size. IDs and titles; abstracts in `data/arxiv-cycle125.json`.

| ID | Date | Title |
|---|---|---|
| 2612.31146 | 2026-12-18 | FlashTransducer: Memory-Efficient RNN-T with IO Awareness |
| 2612.30315 | 2026-12-18 | MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention |
| 2612.28739 | 2026-12-17 | FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding |
| 2612.28329 | 2026-12-17 | Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference |
| 2612.28181 | 2026-12-17 | Graft: Scaling Gaussian Splatting Training through Gradient Factorization |
| 2612.27335 | 2026-12-16 | Model Compression and Inference Acceleration for Large Language Models: A Survey |
| 2612.26987 | 2026-12-16 | Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation  |
| 2612.26706 | 2026-12-16 | Filtered Gumbel Sampling: Accelerating Reproducible Token Selection in Large Language Models |
| 2612.24408 | 2026-12-15 | Critical Batch Size and the Single-Sample Rule for Zeroth-Order SGD under Interpolation |
| 2612.23255 | 2026-12-14 | HIVE-FL: Interactive System-Level Design-Space Exploration for Federated Vision on Heterogeneous Edge Cluster |
| 2612.23239 | 2026-12-14 | SoloSpec: Turning Any LLM into Its Own Diffusion Drafter |
| 2612.22800 | 2026-12-14 | Does PROF Fix What It Claims? A Diagnostic Evaluation of Process Consistency Filtering in RLVR |
| 2612.21267 | 2026-12-14 | Drift and Distance: When Is Score Centering Enough in Asynchronous RL? |
| 2612.20651 | 2026-12-13 | Mitigating Min-Backup Bias in Bellman-Learned Heuristics via Double and Topology-Aware Backup |
| 2612.20552 | 2026-12-13 | Stage-Wise Deterministic Inference for Vision-Language-Action Models |
| 2612.20490 | 2026-12-13 | S-SURE: Recovering Multiple Forgotten Samples from Noisy Machine Unlearning |
| 2612.17260 | 2026-12-10 | PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training |
| 2612.16802 | 2026-12-10 | SPOT: Feature Presence Guided Gradient Inversion Attacks on Healthcare Data |
| 2612.14885 | 2026-12-09 | Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading |
| 2612.14014 | 2026-12-08 | BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts |


## Cycle 151 fresh ingestion (20 papers)

Query: diffusion language model decoding. IDs, dates, titles; abstracts in `data/arxiv-cycle151.json`.

| ID | Date | Title |
|---|---|---|
| 2612.30508 | 2026-12-18 | Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models |
| 2612.30417 | 2026-12-18 | DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models |
| 2612.29567 | 2026-12-17 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model |
| 2612.29437 | 2026-12-17 | Joint Discrete Diffusion |
| 2612.29041 | 2026-12-17 | When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving |
| 2612.28946 | 2026-12-17 | Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness |
| 2612.28745 | 2026-12-17 | Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models |
| 2612.27657 | 2026-12-16 | Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models |
| 2612.26899 | 2026-12-16 | Fast Block Diffusion Training via Multi-Mask Context Sharing |
| 2612.18366 | 2026-12-11 | DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models |
| 2612.16437 | 2026-12-10 | Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models |
| 2612.14222 | 2026-12-09 | From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models |
| 2612.13531 | 2026-12-08 | The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse |
| 2612.12987 | 2026-12-08 | ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching |
| 2612.11920 | 2026-12-07 | Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models |
| 2612.11346 | 2026-12-07 | cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Dec |
| 2612.09773 | 2026-12-06 | Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds |
| 2612.08555 | 2026-12-05 | Representing Text for Continuous Diffusion Language Models |
| 2612.08309 | 2026-12-04 | Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models |
| 2612.07680 | 2026-12-04 | Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models |
