# Papers read and scanned

Scan window: 2026-09 to 2026-12 prioritized, plus foundational late-2025/2026 items.
Method: arXiv API queries (small LMs, modular heads, distillation, TTT, memory layers, linear
attention, byte-level, MoE/scaling, tool use, self-play, verification, abstention, routing), plus
the three requested papers. PDFs were fetched and read as text; the list below distinguishes
deep reads from scans.

## Deep reads (26)

| ID | Title | Date | Why |
|---|---|---|---|
| 2611.04327 | Anchor: Augmented Cross-Layer Recurrent State for Long-Context Retrieval in TTT | 2026-11-03 | requested; cross-layer recurrent memory |
| 2608.02560 | Structured Memory for Edge LMs: Persistent Context and Corpus Retrieval via O(1) SSM State Injection (PRECOG) | 2026-08-03 | requested; memory-state injection |
| 2610.15715 | History Replays Itself: Unleashing Long-Context Capability in Linear Attention (NoteBank) | 2026-10-11 | requested; linear attention memory |
| 2612.28608 | How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory | 2026-12-17 | attention/state split |
| 2612.25687 | Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers | 2026-12-16 | selective writes |
| 2612.04321 | Unwrite: Deleting Records from Linear Attention Memory without Replay | 2026-12-02 | memory editability |
| 2611.37471 | Scaling Laws for LLM Memory Sparsity | 2026-11-27 | memory capacity vs compute regime |
| 2611.24540 | Do Frontier Model Ingredients Add Up? A Replicated Factorial Study of Small LMs | 2026-11-18 | small-model component interactions |
| 2611.31790 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M | 2026-11-24 | byte-level vs token-level |
| 2611.39489 | Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM | 2026-11-29 | byte-level distillation |
| 2612.13575 | Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings | 2026-12-08 | memory layers / gating |
| 2608.27729 | Below the Noise Floor: Bimodal Seed Collapse and Distinct Failure Modes in Small-Model KD | 2026-08-27 | distillation stability |
| 2610.37680 | Artifact Distillation: Training-Free Transfer from Frontier to Small LMs | 2026-10-12 | externalized procedures |
| 2612.17062 | From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for SLMs | 2026-12-10 | head/embedding design |
| 2612.18111 | Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids | 2026-12-11 | attention placement / long context |
| 2612.28037 | How Much Can Small Language Models Learn on the Job? Notes, Retrieval and LoRA for Tool Use | 2026-12-17 | tool use / BFCL / abstention |
| 2608.04084 | SpecDrop: Parameter-Free Category-Conditioned Routing for Modular Specialization | 2026-09-27 | modular routing null result |
| 2612.28238 | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth | 2026-12-18 | specialist composition at depth |
| 2610.36794 | Select-TTT: Query-Conditioned Selective Fast Weight Updates for In-Place TTT | 2026-10-27 | selective memory writes |
| 2610.19210 | Titan-Llama: Retrofitting Pre-trained LLMs with External Neural Memory Modules | 2026-10-13 | neural memory retrofit |
| 2611.02104 | Consolidating Reasoning with Test-Time Training | 2026-11-01 | TTT consolidation |
| 2612.00790 | Latent Tools and Latent Context: Grounding Generation in Deterministic Sources | 2026-12-01 | deterministic organs + latent context |
| 2612.11854 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents | 2026-12-07 | tool-use RL null result |
| 2611.26084 | RL Can Only Reinforce What It Sees Succeed | 2026-11-19 | RL threshold at 1.3M-85M params |
| 2612.17231 | Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents | 2026-12-10 | verifier head |
| 2612.25461 | SkipStop: Self-Distilling Whether and How Long to Think without a Verifier | 2026-12-15 | self-supervised stopping |

## Scanned (abstract and/or partial read, not folded into findings)

| ID | Title | Date | Note |
|---|---|---|---|
| 2612.07603 | Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving | 2026-12 | serving/caching; orthogonal |
| 2612.07534 | VISTA: Efficient Multi-Teacher On-Policy Distillation via Routing-Preserving Importance Sampling | 2026-12 | related to Depth-MOPD; not read deeply |
| 2611.34397 | Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists | 2026-11 | related; not read deeply |
| 2612.25092 | Tokenizer Choice and the Measured AdamW-SGD Gap in Small Language Models | 2026-12 | optimizer/tokenizer interaction; not read deeply |
| 2610.16171 | DeepThink: A Conceptual Model for Knowledge-Addressable Recurrent Language Modeling | 2026-11 | conceptual framework, no new experiments |
| 2612.26566 | MoEP+: Enhancing Modular Expert Paths for Data-Efficient Language Modeling | 2026-12 | MoE routing |
| 2612.24945 | ENGRAM: Associative Recall for Prolonged Test-Time Adaptation | 2026-12 | downloaded; not read deeply |
| 2611.28356 | Engram: Multi-Stage Memory for Agentic Tuning of Heterogeneous Models | 2026-11 | scanned from search |
| 2611.37738 | Scaling Engram Inference with Tiered CXL Memory and Cross-Block Execution | 2026-11 | scanned from search |
| 2611.20771 | Nemotron 3.5 Bolt E4B 4GB: An Open and Efficient Small Language Model | 2026-11 | SLM report; not read deeply |
| 2612.28729 | Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks | 2026-12 | scanned from search |
| 2611.19913 | The Vocabulary Tax: Safely Trimming Unused Tokens from LLMs for On-Device Use | 2026-11 | cited in finding 13 |
| 2612.19580 | A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning | 2026-12 | scanned |
| 2612.20252 | From ICL to SFT: Rethinking Workload-Adapted Enterprise NL-to-SQL with Fine-Tuned SLMs | 2026-12 | scanned |
| 2612.21229 | Does Better Rationale Generation Improve Classification? Dual-Head Reasoning Distillation for SLMs | 2026-12 | scanned |
| 2612.24101 | Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training SLMs | 2026-12 | scanned |
| 2612.27546 | Mobilizing Patient Outcome Analysis by Small Language Models | 2026-12 | scanned |
| 2612.26774 | SCAMBRIDGE: Bridging LMs and Humans in Scam Detection | 2026-12 | scanned |
| 2612.25678 | Smaller, Cheaper, Faster: Small Language Models Are Competent Chest CT Report Generators | 2026-12 | scanned |
| 2612.16213 | Early Hallucination Detection in Small Language Models via Confidence Trajectories | 2026-12 | scanned |
| 2612.15995 | On the Robustness of Small Language Models for Smishing Detection | 2026-12 | scanned |
| 2610.25425 | Mixture-of-Memories: Low-Overhead Language Modeling with Modular Knowledge Injection | 2026-10 | scanned; modular memory |
| 2609.15528 | To Each Language Its Tokenizer: Modular Tokenizers for Efficient Multilingual LLMs | 2026-09 | scanned |
| 2610.29472 | OmniSimulator: Aligning Small Language Models for Authentic Heterogeneous Behavior Modeling | 2026-10 | scanned |
| 2609.34234 | MAS-OPD: On-Policy Distillation for Multi-agent Systems | 2026-09 | scanned |

## Queries used (arXiv API `search_query`)

1. `all:"small language model" AND cat:cs.CL`
2. `abs:"sub-1B" OR abs:"1B parameter" AND cat:cs.CL`
3. `ti:"modular" AND abs:"language model" AND cat:cs.CL`
4. `abs:"distillation" AND abs:"teacher" AND abs:"small model" AND cat:cs.CL`
5. `abs:"test-time training" AND cat:cs.CL`
6. `abs:"memory layers" OR ti:"Engram" OR abs:"conditional memory"`
7. `abs:"mixture of experts" AND abs:"small" AND cat:cs.CL`
8. `abs:"scaling law" AND cat:cs.CL`
9. `abs:"byte-level" OR abs:"tokenizer-free" OR abs:"byte latent"`
10. `abs:"linear attention" AND cat:cs.CL`
11. `abs:"state space" AND abs:"language model"`
12. `abs:"long context" AND abs:"small model"`
13. `abs:"verification" AND abs:"head" AND cat:cs.CL`
14. `abs:"tool calling" AND cat:cs.CL`
15. `abs:"self-play" AND cat:cs.CL`
16. `abs:"abstention" AND cat:cs.CL`
17. `abs:"reward model" AND abs:"small" AND cat:cs.CL`
18. `abs:"cross-layer" AND cat:cs.CL`
19. `abs:"specialist" AND abs:"policy" AND cat:cs.CL`
20. `abs:"adapter" AND abs:"small language model"`
21. `abs:"answer head" OR abs:"output head" AND cat:cs.CL`
22. `abs:"verifier" AND abs:"small model"`
23. `abs:"reinforcement learning" AND abs:"small language model"`
24. `abs:"self-distillation" AND cat:cs.CL`
25. `abs:"modular" AND abs:"routing" AND cat:cs.CL`
26. `abs:"tool use" AND abs:"small" AND cat:cs.CL`
27. `abs:"composition" AND abs:"experts" AND abs:"language model"`
28. `abs:"latent reasoning" AND cat:cs.CL`
29. `abs:"selective prediction" AND cat:cs.CL`
30. `abs:"confidence" AND abs:"head" AND cat:cs.CL`
31. `abs:"abstain" OR abs:"abstention"`
32. `abs:"calibration" AND abs:"small language model"`
33. `abs:"tool selection" AND cat:cs.CL`
34. `abs:"function calling" AND abs:"head"`
35. `abs:"routing" AND abs:"experts" AND abs:"small"`
36. `abs:"self-consistency" AND abs:"small"`
37. `abs:"composer" AND cat:cs.CL`
38. `abs:"multi-head" AND abs:"language model"`

## Notes

- All three requested papers exist and were read: Anchor 2611.04327, PRECOG 2608.02560,
  NoteBank 2610.15715.
- The arXiv API rate-limited (HTTP 429) intermittently; queries were spaced with retries.
- No local model servers, GPUs or inference frameworks were used. Only PDF/text reading and
  numpy-based toy experiments on CPU.
