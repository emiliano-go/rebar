# Papers read and scanned

Scan window: 2026-09 to 2026-12 prioritized, plus foundational late-2025/2026 items.
Method: 45 targeted arXiv API queries (byte-level, linear/hybrid attention, memory layers, looped/recurrent
depth, MoE/routing, distillation, data synthesis, curriculum, GRPO/RLVR/process rewards, probing,
pruning, quantization, continual learning, compute-optimal scaling), returning 1,456 unique records;
titles and abstracts triaged, then full HTML read for the papers below. Dates are arXiv submission dates.

## Deep reads (45)

| ID | Title | Date | Why |
|---|---|---|---|
| 2609.29397 | Baseline Shape Decides the Verdict: A Controlled Re-Examination of Ternary LMs at 60K Parameters | 2026-09-24 | byte-level, sub-1M, baseline-shape control |
| 2611.31790 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters | 2026-11-24 | byte vs token at matched bytes |
| 2609.12303 | Breaking the Token Ceiling: Distilling Smaller, Stronger Byte Models | 2026-09-11 | byte/token scaling curves |
| 2611.13607 | One Byte, One Token: Byteifying a 27B Hybrid-Attention LLM with Self-Generated Data | 2026-11-10 | byte conversion of a trained hybrid |
| 2612.03368 | Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units | 2026-12-02 | tokenizer quality vs model quality at 59M |
| 2610.05879 | Learning to Learn a Language (PFLM) | 2026-10-05 | byte-level 300M, synthetic prior, in-context language learning |
| 2610.10114 | Mechanics of Long-Context Hybrid Models Part 1.1 | 2026-10-07 | SWA vs linear-attention hybrids |
| 2612.20573 | Do Linear Layers Really Remember? Softmax Free-Riding in Hybrid LLMs | 2026-12-13 | causal prefix isolation, recurrence recall |
| 2612.21548 | Attention Spoils Recurrence: Reversing Memory Roles in Hybrid LMs | 2026-12-14 | attention capping fix, state capacity |
| 2612.23920 | Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory | 2026-12-15 | causal memory attribution |
| 2608.28444 | Sliding-window beats linear attention | 2026-08-28 | SWA+sinks vs retrofitted linear attention |
| 2612.14415 | ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory | 2026-12-09 | set-level evidence selection |
| 2612.00773 | PheromoneLM: Causal Ridge Memory and Higher-Order Binding | 2026-12-01 | fixed-state memory at 89M |
| 2611.23648 | Toaster: Nonlinear Memory from Cascaded Linear Memories | 2026-11-18 | deep memory vs linear memory |
| 2612.19736 | Light the Corners: Slot-Memories Control Information Highways over Loops | 2026-12-12 | slot memory + controllers in loops |
| 2611.06084 | Shallow Encoding Emits Deep Memories (SEED) | 2026-11-04 | depth-split memory writes, state sink |
| 2611.35712 | Looped Transformers: Architecture, Training, and Inference | 2026-11-26 | survey of looped transformers |
| 2611.06206 | Loop Before You Leap: What Recurrent Depth Can and Cannot Buy | 2026-11-04 | 3-seed BabyLM loop comparison |
| 2612.25599 | Do Loops Count as Reasoning Steps? | 2026-12-15 | loop interventions on pretrained models |
| 2612.26865 | Trading Loops for Layers: Distilling Recurrent-Depth Transformers | 2026-12-16 | unroll + distill loops |
| 2612.15632 | When Do Two Hops Suffice? Learning Reusable Composition in Looped Transformers | 2026-12-09 | depth extrapolation + waiting-state consistency |
| 2609.27581 | Does Step Law Transfer to Small-Scale Language Models? Below 59M Parameters | 2026-09-23 | hyperparameter scaling law at tiny scale |
| 2608.20210 | Daedalus-150M: A Convolution-Attention Hybrid Designed for CPU Inference | 2026-08-20 | CPU-first architecture |
| 2612.28930 | Accuracy within a Millisecond: Hybrid Memory + Neural NTP on One CPU Core | 2026-12-17 | CPU budget, memory lookup vs parameters |
| 2612.19228 | Sphota-240M Technical Report | 2026-12-15 | 240M sub-billion recipe |
| 2612.27703 | Harness engineering as a capacity substitute for small LMs | 2026-12-15 | deterministic harness ablation, CPU |
| 2609.33816 | Dual-Vocabulary Language Model for Cross-Tokenizer Distillation | 2026-09-27 | cross-tokenizer interface |
| 2612.03006 | Distilling Language Knowledge Across Generative Processes (CrossDLM) | 2026-12-02 | suffix-aware distillation targets |
| 2611.27436 | THRIFTY: Cost-Constrained Reasoning-Data Synthesis for SLMs | 2026-11-20 | budget allocation for synthetic data |
| 2612.24101 | Reverse-Verify-then-Forward: Optimal Synthetic Data for SLMs | 2026-12-15 | backward verification of intermediates |
| 2612.04560 | What Standard Evaluation Misses in Small-Model RLVR | 2026-12-02 | 30 RL runs, 10 seeds per method |
| 2607.02869 | Reward Granularity in RLVR: Process vs Outcome Rewards in SLMs | 2026-07-03 | process rewards at 0.5B |
| 2604.06298 | Limits of Difficulty Scaling: Hard Samples in GRPO-Tuned SLMs | 2026-04-07 | difficulty curriculum |
| 2612.11363 | Successful Trajectories Are Not Enough: Model-Dependent RL | 2026-12-07 | why RL gains differ by base model |
| 2609.04098 | Why Gated DeltaNet Survives 4-Bit Quantization | 2026-09-03 | recurrent-state quantization |
| 2611.19913 | The Vocabulary Tax: Safely Trimming Unused Tokens | 2026-11-15 | vocabulary bytes at small scale |
| 2611.34051 | KDA+: Understanding and Mitigating Recurrent State Instability | 2026-11-25 | non-normal recurrence, state growth |
| 2612.27951 | What Does Layer Pruning Remove? | 2026-12-17 | probe vs format after pruning |
| 2612.24005 | CAPE-MoE: Context-Adaptive Pooling of Experts for On-Device LMs | 2026-12-15 | on-device MoE routing |
| 2612.24263 | Bienenelfe-Mini: A Small Open-Weight MoE Model | 2026-12-15 | 0.65B-active MoE + OPD |
| 2608.10251 | Off-Axis, On Purpose: Where a Transformer Computes Concepts | 2026-08-10 | GPT-2-small-scale representation geometry |
| 2612.13667 | Are Correct Causal Answers Decodable When Behavior Is Weak? | 2026-12-08 | probe vs behavior |
| 2612.15402 | MAPP: Cross-Lingual Transfer through Representation Alignment | 2026-12-09 | performance-component alignment |
| 2612.23431 | Aligning Human and Machine Skills for Continual Learning | 2026-12-14 | gradient skill directions, replay-free retention |
| 2612.28402 | MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing | 2026-12-17 | non-monotone repetition harm in data mixtures |

## Scanned (abstract and/or partial read, not folded into findings)

| ID | Title | Date | Note |
|---|---|---|---|
| 2612.14019 | KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks | 2026-12-08 | byte-exact KV compression; orthogonal to the findings |
| 2610.01984 | Universal Byte-Level Encoding: UTF-8/UTF-16 Routing | 2026-10-01 | byte-level input shortening; supports finding 01 but not read deeply |
| 2610.22071 | The Right Byte First: How UTF-16 Helps Multilingual Boundary Prediction | 2026-10-15 | byte boundary prediction; relevant to byte patching |
| 2612.25092 | Tokenizer Choice and the Measured AdamW-SGD Gap in Small LMs | 2026-12-15 | optimizer/tokenizer interaction; not read deeply |
| 2611.40264 | PrefixChain: Compact Prefix Caching for Hybrid LLMs | 2026-11-30 | serving; recurrent-state checkpoints |
| 2611.19446 | Architectures and KV Replay for Depth-Recurrent LMs | 2026-11-14 | KV memory growth across recurrence |
| 2612.12385 | LoopDistill: Student-Aware Knowledge Distillation for Looped LMs | 2026-12-08 | related to finding 07 |
| 2612.24497 | HelixLoop: Scaling Looped Transformers with Loop Transition Blocks | 2026-12-15 | related to finding 07 |
| 2611.34276 | Scaling Looped MoE Language Models under Matched Budgets | 2026-11-25 | parameter allocation in loops |
| 2612.27657 | Phase-MoE: Bounding Expert Explosion in Block Diffusion LMs | 2026-12-16 | MoE routing; diffusion-specific |
| 2604.14191 | Attention to Mamba: A Recipe for Cross-Architecture Distillation | 2026-04-01 | architecture-interface distillation |
| 2611.28318 | Selection Policies for Equal-Byte Mixed-Precision Quantization of SLMs | 2026-11-20 | quantization allocation; not read deeply |
| 2608.27513 | DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization | 2026-08-27 | recurrent state quantization |
| 2609.38166 | LeapQuant: Accurate Recurrent State Quantization | 2026-09-29 | recurrent state quantization |
| 2611.05255 | Going Deeper With Memories (DeepMem) | 2026-11-03 | multiscale byte architecture |
| 2608.09432 | ZetaGPT: Positional-Encoding-Free State-Space-Attention LMs | 2026-08-10 | architecture reference |
| 2611.10209 | Compact Greek Language Models from Scratch (500M/1B) | 2026-11-06 | small-model training report |
| 2610.17191 | FreeSolo: Linear-time Sparse Attention with Zero-Shot Extrapolation | 2026-10-12 | sparse attention alternative |
| 2611.37471 | Scaling Laws for LLM Memory Sparsity | 2026-11-27 | memory capacity vs compute |
| 2611.24540 | Do Frontier Model Ingredients Add Up? Replicated Factorial Study of Small LMs | 2026-11-18 | small-model component interactions |
