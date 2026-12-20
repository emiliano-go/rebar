# Papers read: transformer research sweep

983 unique arXiv records from 28 topic queries (2025-12 to 2026-12 prioritized plus foundational). Depth: 38 full-text, 1 abstract, 944 metadata/title scans.

Depth key: `full` = method and results read from paper text; `abstract` = title and abstract; `metadata` = title, date, category triaged. Dates are submission months.

| # | arXiv | Date | Title | Themes | Depth | Note |
|---|---|---|---|---|---|---|
| 1 | 1701.06538 | 2017-01 | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | moe | full | sparsely-gated MoE (foundational) |
| 2 | 2602.01007 | 2026-02 | Distilling Token-Trained Models into Byte-Level Models | byte | full | distilling token-trained models into byte-level models |
| 3 | 2603.03583 | 2026-03 | ByteFlow: Language Modeling through Adaptive Byte Compression without a Tokenizer | byte | full | ByteFlow adaptive byte compression |
| 4 | 2604.07466 | 2026-04 | Cross-Tokenizer LLM Distillation through a Byte-Level Interface | byte | full | cross-tokenizer distillation via byte interface |
| 5 | 2604.21999 | 2026-04 | Universal Transformers Need Memory: Depth-State Trade-offs in Adaptive Recursive Reasoning | arch | full | Universal Transformers need memory |
| 6 | 2604.25930 | 2026-04 | Associative-State Universal Transformers: Sparse Retrieval Meets Structured Recurrence | arch,byte | full | associative-state Universal Transformers |
| 7 | 2604.27263 | 2026-04 | Decoupling the Benefits of Subword Tokenization for Language Model Training via Byte-level Simulation | byte | full | decoupling subword benefits via byte-level simulation |
| 8 | 2605.09630 | 2026-05 | Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models | byte | full | scratchpad patching, patch lag |
| 9 | 2606.07414 | 2026-06 | Sparsely gated tiny linear experts | moe | full | sparsely gated tiny linear experts (sgatlin) |
| 10 | 2607.02800 | 2026-07 | Induction Heads Interpolate N-Grams | mech | full | induction heads interpolate n-grams |
| 11 | 2608.06398 | 2026-07 | EntropyMoE: Entropy-Aware Sparse Expert Routing for Tokenizer-Free LLMs | byte | full | EntropyMoE, entropy-aware routing for byte patches |
| 12 | 2608.11805 | 2026-08 | Hybrid Gated Attention | arch | full | hybrid gated attention |
| 13 | 2608.15454 | 2026-08 | Dynamic Multi-Byte Prediction With Hierarchical Language Models | byte | full | dynamic multi-byte prediction (LCA-MBP) |
| 14 | 2608.16671 | 2026-08 | Does the LM Head Create a Harmful Gradient Bottleneck? A Causal Test | byte | full | LM head gradient bottleneck, causal test |
| 15 | 2608.27658 | 2026-08 | When Tokenizers Fail: Byte-Level Chunking for Zero-Shot Transfer to Low-Resource Languages | byte | full | byte-level chunking for low-resource transfer |
| 16 | 2608.30695 | 2026-08 | Liquid Gated Attention | arch | full | liquid gated attention |
| 17 | 2608.31067 | 2026-08 | Universal Transformers for Circuit Computations: Perfect Length Generalization in Tiny Transformers | arch | full | Universal Transformers for circuit computations |
| 18 | 2609.00463 | 2026-08 | Toppling the Hierarchy in Byte-level Language Modeling | byte | full | toppling the hierarchy in byte-level LM |
| 19 | 2609.29397 | 2026-09 | Baseline Shape Decides the Verdict: A Controlled Re-Examination of Ternary Language Models at 60K Parameters | byte | full | ternary LMs at 60K params, baseline shape dominates |
| 20 | 2610.12495 | 2026-09 | Kairos: Toward a Byte-Level Foundation Model for Every Modality | byte | full | byte-level multimodal foundation model, tiny-scale convergence |
| 21 | 2610.05238 | 2026-10 | The Law of DeepSeek | distill | full | Law of DeepSeek (policy; off-topic, read to classify) |
| 22 | 2610.05978 | 2026-10 | Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation | byte | full | byte LMs: scaling, emergent abstractions, information allocation |
| 23 | 2610.22796 | 2026-10 | Causal Latent Workspaces for Looped Transformers | byte | full | causal latent workspaces for looped transformers |
| 24 | 2610.39223 | 2026-10 | Where Position Matters: Profiling-Guided Layer-Wise RoPE Allocation in Transformers | pos | full | layer-wise RoPE allocation |
| 25 | 2611.03998 | 2026-11 | Dory1.0-4B: A Looped Normalized-GPT | data | full | Dory1.0-4B looped normalized GPT |
| 26 | 2611.12240 | 2026-11 | Prune, Don't Merge: Expert Compression of Mixture-of-Experts LLMs on Multilingual Production Tasks | ngram | full | prune vs merge for MoE compression |
| 27 | 2611.13607 | 2026-11 | One Byte, One Token: Byteifying a 27B Hybrid-Attention LLM with Self-Generated Data | byte | full | byteifying a 27B hybrid-attention LLM |
| 28 | 2611.20403 | 2026-11 | Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention | arch | full | attention sinks as spectral spikes |
| 29 | 2611.32782 | 2026-11 | Measuring Layer-wise Intrinsic Dimensionality of FFNs in LLMs via PCA | distill | full | layer-wise FFN intrinsic dimensionality |
| 30 | 2612.00773 | 2026-12 | PheromoneLM: Causal Ridge Memory and Higher-Order Binding for Fixed-State Language Modeling | data | full | PheromoneLM fixed-state memory |
| 31 | 2612.11533 | 2026-12 | LoopMax: Aggressive Speculative Decoding for Looped Transformers | speed | full | LoopMax speculative decoding for looped transformers |
| 32 | 2612.13575 | 2026-12 | Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings | ngram | full | per-layer n-gram embeddings (N-gram PLE) |
| 33 | 2612.13771 | 2026-12 | Async Attention | attn | full | async attention |
| 34 | 2612.21533 | 2026-12 | Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization | quant | full | SinkRound, learned sink rounding |
| 35 | 2612.21548 | 2026-12 | Attention Spoils Recurrence: Reversing Memory Roles in Hybrid Language Models | ssm | full | attention spoils recurrence |
| 36 | 2612.24932 | 2026-12 | Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory | ngram | full | looped delta n-gram memory |
| 37 | 2612.26243 | 2026-12 | Multi-Head Signed-Palette Attention: O(T * K) Decayed Linear Sequence Mixing That Outperforms RoPE + FlashAtte | pos,attn | full | multi-head signed-palette linear attention |
| 38 | 2612.27635 | 2026-12 | Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance | quant,pos | full | RoPE shift invariance under key quantization |
| 39 | 2611.40623 | 2026-11 | Explaining Length Extrapolation Across Attention Architectures | pos | abstract | length extrapolation (abstract only; HTML unavailable) |
| 40 | 1710.07958 | 2017-10 | Edge switching transformations of quantum graphs | moe | metadata |  |
| 41 | 1912.11984 | 2019-12 | MoEVC: A Mixture-of-experts Voice Conversion System with Sparse Gating Mechanism for Accelerating Online Compu | moe | metadata |  |
| 42 | 2006.13870 | 2020-06 | Spectral ordering and 2-switch transformations | moe | metadata |  |
| 43 | 2010.08514 | 2020-10 | Interpretable Structured Learning with Sparse Gated Sequence Encoder for Protein-Protein Interaction Predictio | moe | metadata |  |
| 44 | 2010.15397 | 2020-10 | The edge switch transformation in microwave networks | moe | metadata |  |
| 45 | 2101.03961 | 2021-01 | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | moe | metadata |  |
| 46 | 2102.08688 | 2021-02 | Switch Spaces: Learning Product Spaces with Sparse Gating | moe | metadata |  |
| 47 | 2112.05820 | 2021-12 | Building a great multi-lingual teacher with sparsely-gated mixture of experts for speech recognition | moe | metadata |  |
| 48 | 2112.14397 | 2021-12 | EvoMoE: An Evolutional Mixture-of-Experts Training Framework via Dense-To-Sparse Gate | moe | metadata |  |
| 49 | 2203.11703 | 2022-03 | Switching transformations for decentralized control of opinion patterns in signed networks: application to dyn | moe | metadata |  |
| 50 | 2204.02120 | 2022-04 | Event-based Navigation for Autonomous Drone Racing with Sparse Gated Recurrent Network | moe | metadata |  |
| 51 | 2204.10598 | 2022-04 | Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability | moe | metadata |  |
| 52 | 2209.08326 | 2022-09 | Parameter-Efficient Conformers via Sharing Sparsely-Gated Experts for End-to-End Speech Recognition | moe | metadata |  |
| 53 | 2210.11698 | 2022-10 | Learning Robust Dynamics through Variational Sparse Gating | moe | metadata |  |
| 54 | 2211.06493 | 2022-11 | Handling Trade-Offs in Speech Separation with Sparsely-Gated Mixture of Experts | moe | metadata |  |
| 55 | 2311.17401 | 2023-11 | Gene-MOE: A sparsely gated prognosis and classification framework exploiting pan-cancer genomic information | moe | metadata |  |
| 56 | 2312.14557 | 2023-12 | Aurora:Activating Chinese chat capability for Mixtral-8x7B sparse Mixture-of-Experts through Instruction-Tunin | moe | metadata |  |
| 57 | 2401.04088 | 2024-01 | Mixtral of Experts | moe | metadata |  |
| 58 | 2403.01851 | 2024-03 | Rethinking LLM Language Adaptation: A Case Study on Chinese Mixtral | moe | metadata |  |
| 59 | 2403.07449 | 2024-03 | Single-Switch Transformer-less Power Supply for Low Temperature Plasma Jet -- 3.3 kV SiC MOSFET opportunities | moe | metadata |  |
| 60 | 2409.14107 | 2024-09 | Routing in Sparsely-gated Language Models responds to Context | moe | metadata |  |
| 61 | 2510.25753 | 2025-10 | How Data Mixing Shapes In-Context Learning: Asymptotic Equivalence for Transformers with MLPs | mech | metadata |  |
| 62 | 2511.01033 | 2025-11 | On the Emergence of Induction Heads for In-Context Learning | mech | metadata |  |
| 63 | 2511.06376 | 2025-11 | Vocabulary In-Context Learning in Transformers: Benefits of Positional Encoding | mech | metadata |  |
| 64 | 2511.11758 | 2025-11 | Protein Structure Tokenization via Geometric Byte Pair Encoding | byte | metadata |  |
| 65 | 2511.16893 | 2025-11 | Predicting the Emergence of Induction Heads in Language Model Pretraining | mech | metadata |  |
| 66 | 2512.17262 | 2025-12 | SHARP-QoS: Sparsely-gated Hierarchical Adaptive Routing for Joint Prediction of QoS | moe | metadata |  |
| 67 | 2512.18634 | 2025-12 | From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers | mech | metadata |  |
| 68 | 2602.23372 | 2025-12 | Democratizing GraphRAG: Linear, CPU-Only Graph Retrieval for Multi-Hop QA | byte | metadata |  |
| 69 | 2601.05531 | 2026-01 | DNATokenizer: A GPU-First Byte-to-Identifier Tokenizer for High-Throughput DNA Language Models | byte | metadata |  |
| 70 | 2601.10058 | 2026-01 | Unlabeled Data Can Provably Enhance In-Context Learning of Transformers | mech | metadata |  |
| 71 | 2601.20796 | 2026-01 | Dissecting Multimodal In-Context Learning: Modality Asymmetries and Circuit Dynamics in modern Transformers | mech | metadata |  |
| 72 | 2602.03297 | 2026-02 | Lipschitz Multiscale Deep Equilibrium Models: A Theoretically Guaranteed and Accelerated Approach | arch | metadata |  |
| 73 | 2602.10603 | 2026-02 | dnaHNet: A Scalable and Hierarchical Foundation Model for Genomic Sequence Learning | byte | metadata |  |
| 74 | 2602.13091 | 2026-02 | BAAF: Universal Transformation of One-Class Classifiers for Unsupervised Image Anomaly Detection | arch | metadata |  |
| 75 | 2602.17027 | 2026-02 | Transforming Behavioral Neuroscience Discovery with In-Context Learning and AI-Enhanced Tensor Methods | mech | metadata |  |
| 76 | 2603.02531 | 2026-03 | Guidance Ends When Reading Ends: Retrieval-Gated Attention Guidance for Diffusion Models through a Hopfield Le | arch | metadata |  |
| 77 | 2603.02597 | 2026-03 | GPUTOK: GPU Accelerated Byte Level BPE Tokenization | byte | metadata |  |
| 78 | 2603.04348 | 2026-03 | RANGER: Sparsely-Gated Mixture-of-Experts with Adaptive Retrieval Re-ranking for Pathology Report Generation | moe | metadata |  |
| 79 | 2603.10963 | 2026-03 | Pointy - A Lightweight Transformer for Point Cloud Foundation Models | byte | metadata |  |
| 80 | 2603.13169 | 2026-03 | Circuit Optimization for Universality Transformation | arch | metadata |  |
| 81 | 2603.15953 | 2026-03 | A Family of LLMs Liberated from Static Vocabularies | byte | metadata |  |
| 82 | 2603.16917 | 2026-03 | HoloByte: Continuous Hyperspherical Distillation for Tokenizer-Free Modeling | byte | metadata |  |
| 83 | 2603.27281 | 2026-03 | HiFlow: Tokenization-Free Scale-Wise Autoregressive Policy Learning via Flow Matching | byte | metadata |  |
| 84 | 2603.28028 | 2026-03 | Efficient Domain Adaptation for Text Line Recognition via Decoupled Language Models | byte | metadata |  |
| 85 | 2604.09603 | 2026-03 | ECHO: Elastic Speculative Decoding with Sparse Gating for High-Concurrency Scenarios | moe | metadata |  |
| 86 | 2604.01094 | 2026-04 | Temporal Dependencies in In-Context Learning: The Role of Induction Heads | mech | metadata |  |
| 87 | 2604.02149 | 2026-04 | AEGIS: Adversarial Entropy-Guided Immune System -- Thermodynamic State Space Models for Zero-Day Network Evasi | byte | metadata |  |
| 88 | 2604.06356 | 2026-04 | In-Context Learning in Speech Language Models: Analyzing the Role of Acoustic Features, Linguistic Structure,  | mech | metadata |  |
| 89 | 2604.07969 | 2026-04 | Kathleen: Oscillator-Based Byte-Level Text Classification Without Tokenization or Attention | byte | metadata |  |
| 90 | 2604.11010 | 2026-04 | Byte-level generative predictions for forensics multimedia carving | byte | metadata |  |
| 91 | 2604.11279 | 2026-04 | A Deep Equilibrium Network for Hyperspectral Unmixing | arch | metadata |  |
| 92 | 2604.12151 | 2026-04 | Distinct mechanisms underlying in-context learning in transformers | mech | metadata |  |
| 93 | 2604.19344 | 2026-04 | Quadruped Agile Locomotion: Sparsely Gated Mixture of Experts with Visual Input | moe | metadata |  |
| 94 | 2604.20813 | 2026-04 | Adapting TrOCR for Printed Tigrinya Text Recognition: Word-Aware Loss Weighting for Cross-Script Transfer Lear | byte | metadata |  |
| 95 | 2604.25858 | 2026-04 | Investigation into In-Context Learning Capabilities of Transformers | mech | metadata |  |
| 96 | 2604.26353 | 2026-04 | GateMOT: Q-Gated Attention for Dense Multi-Object Tracking | arch | metadata |  |
| 97 | 2604.27607 | 2026-04 | JaiTTS: A Thai Voice Cloning Model | byte | metadata |  |
| 98 | 2606.05175 | 2026-04 | Generic Triple-Latent Compression with Gated Associative Retrieval | byte | metadata |  |
| 99 | 2605.02270 | 2026-05 | A Systematic Benchmark of Machine Transliteration Models for the Tajik-Farsi Language Pair: A Comparative Stud | byte | metadata |  |
| 100 | 2605.02296 | 2026-05 | Semantic Ordered Statistics Decoding | byte | metadata |  |
| 101 | 2605.05176 | 2026-05 | Understanding In-Context Learning for Nonlinear Regression with Transformers: Attention as Featurizer | mech | metadata |  |
| 102 | 2605.08044 | 2026-05 | Fast Byte Latent Transformer | byte | metadata |  |
| 103 | 2605.08288 | 2026-05 | UMEDA: Unified Multi-modal Efficient Data Fusion for Privacy-Preserving Graph Federated Learning via Spectral- | arch | metadata |  |
| 104 | 2605.11034 | 2026-05 | MambaNetBurst: Direct Byte-level Network Traffic Classification without Tokenization or Pretraining | byte | metadata |  |
| 105 | 2605.11753 | 2026-05 | Towards Visually Grounded Multimodal Summarization via Cross-Modal Transformer and Gated Attention | arch | metadata |  |
| 106 | 2605.14567 | 2026-05 | Scaling Laws from Sequential Feature Recovery: A Solvable Hierarchical Model | small | metadata |  |
| 107 | 2605.15523 | 2026-05 | Self-Prompting Diffusion Transformer for Open-Vocabulary Scene Text Editing via In-Context Learning | mech | metadata |  |
| 108 | 2605.19705 | 2026-05 | i-DEQ: A stable inertial deep equilibrium model for image restoration | arch | metadata |  |
| 109 | 2605.21842 | 2026-05 | Energy-Gated Attention: Spectral Salience as an Inductive Bias for Transformer Attention | arch | metadata |  |
| 110 | 2605.24270 | 2026-05 | Safety-Oriented Routing Analysis of Mixtral MoE Under Benign and Harmful Prompts | moe | metadata |  |
| 111 | 2605.26355 | 2026-05 | Energy-Gated Attention and Wavelet Positional Encoding: Complementary Inductive Biases for Transformer Attenti | arch | metadata |  |
| 112 | 2605.29459 | 2026-05 | Kronecker Embeddings: Byte-Level Structured Token Representations for Parameter-Efficient Language Models | byte | metadata |  |
| 113 | 2605.30080 | 2026-05 | Adaptive Targeted Dynamic Chunking for Tokenization-Free Hierarchical Model | byte | metadata |  |
| 114 | 2605.31423 | 2026-05 | Fixed Universal Transformers | arch | metadata |  |
| 115 | 2606.01806 | 2026-06 | ProbeScale: Probing Analysis to Optimize Neural Scaling Laws for Efficient Small Language Model Inference | small | metadata |  |
| 116 | 2606.02100 | 2026-06 | PortBERT: Navigating the Depths of Portuguese Language Models | byte | metadata |  |
| 117 | 2606.03180 | 2026-06 | GLINT: Sparsely Gated Vision-Language Alignment for Fine-Grained Radiology Representations | moe | metadata |  |
| 118 | 2606.04058 | 2026-06 | Spectral Scaling Laws of Muon | small | metadata |  |
| 119 | 2606.05257 | 2026-06 | Scaling Laws for Behavioral Foundation Models over User Event Sequences | small | metadata |  |
| 120 | 2606.05345 | 2026-06 | PJ-RoPE: A Fourier-Jet-Affine Position Space for Relative Attention | byte | metadata |  |
| 121 | 2606.05610 | 2026-06 | Predictable Scaling Laws of Optimal Hyperparameters for LLM Continued Pre-training | small | metadata |  |
| 122 | 2606.06725 | 2026-06 | Compute-Optimal Network Design for Echocardiography Myocardial Segmentation and Perfusion Quantification using | small | metadata |  |
| 123 | 2606.07484 | 2026-06 | A New Scaling Law for Non-Dipolar Magnetic Fields in Rapidly Rotating Stars and Planets | small | metadata |  |
| 124 | 2606.09490 | 2026-06 | Scaling laws and local enhancements of buoyancy flux in stratified turbulent flows | small | metadata |  |
| 125 | 2606.15044 | 2026-06 | Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual Large Language Models | byte | metadata |  |
| 126 | 2606.16694 | 2026-06 | When Does Depth Matter For In-Context Learning? Adaptive Inference in Deep Transformers | mech | metadata |  |
| 127 | 2606.20993 | 2026-06 | Phonemes to the Rescue: Multilingual Tokenization Based on International Phonetic Alphabet | byte | metadata |  |
| 128 | 2606.24722 | 2026-06 | Decentralised AI Training and Inference with BlockTrain | byte | metadata |  |
| 129 | 2606.25342 | 2026-06 | Lifelong In-Context Learning with Transformers Requires Parametric Forms of Attention | mech | metadata |  |
| 130 | 2606.26556 | 2026-06 | WQ-Fusion: Dynamic Gated Attention for Cross-Domain Audio Representation | arch | metadata |  |
| 131 | 2606.26618 | 2026-06 | Closing the Quality Gap in Low-Resource Text-to-Speech: LoRA Fine-Tuning of VoxCPM2 for Khmer and Korean | byte | metadata |  |
| 132 | 2606.29347 | 2026-06 | Does Regime-Gated Attention Help Stock Return Prediction? A Leakage-Controlled, Pre-Registered Evaluation | arch | metadata |  |
| 133 | 2606.31203 | 2026-06 | Nonlinear modeling of the scaling law for the m/n=3/2 error field penetration threshold | small | metadata |  |
| 134 | 2607.00479 | 2026-07 | Ghost in the Kernel: In-Context Learning with Efficient Transformers via Domain Generalization | mech | metadata |  |
| 135 | 2607.02344 | 2026-07 | Self-Gating Attention for Efficient Time Series Forecasting | arch | metadata |  |
| 136 | 2607.05016 | 2026-07 | Algorithmically Presented Numbers and Canonical Representations in Cryptographic Protocols | byte | metadata |  |
| 137 | 2607.06027 | 2026-07 | Fréchet Distance Loss on Speech Representations for Text-to-Speech Synthesis | byte | metadata |  |
| 138 | 2607.09530 | 2026-07 | FreyaTTS: A Compact Tokenizer-Free Flow-Matching Transformer for Turkish-First Speech Synthesis | byte | metadata |  |
| 139 | 2607.11116 | 2026-07 | The Equilibrium Is the Initialization: Lazy Identity Collapse in Physics-Structured Deep Equilibrium Reasoning | arch | metadata |  |
| 140 | 2607.14480 | 2026-07 | Lower-Resource, Higher Scores: Language Bias in LLM Evaluators | byte | metadata |  |
| 141 | 2607.15421 | 2026-07 | qZACH-ViT: Quantization-Aware Intrinsic Explanations with Recursive Attribution-Stabilized Optimization | byte | metadata |  |
| 142 | 2607.15819 | 2026-07 | In-context learning of closed form solution to simple linear regression task using transformer with linear sel | mech | metadata |  |
| 143 | 2607.16117 | 2026-07 | Rate-Utility Frontiers for Language Encodings: Comparing Tokens, Bytes, and Pixels Under Controlled Linguistic | byte | metadata |  |
| 144 | 2607.21752 | 2026-07 | Parameter-free Adaptive Sparse Attention via Compression-Based Content Selection | byte | metadata |  |
| 145 | 2607.21866 | 2026-07 | Scaling Laws for Classical Machine Learning on Tabular Data: A Benchmark Study | small | metadata |  |
| 146 | 2607.22334 | 2026-07 | Cross-Tokenizer On-Policy Distillation via Byte-Prefix Marginalization | byte | metadata |  |
| 147 | 2607.23377 | 2026-07 | Predict before you train: Scaling Laws for particle physics foundation models | small | metadata |  |
| 148 | 2607.26523 | 2026-07 | The Art of Not Forgetting A Local Learning Architecture for Continual Learning | byte | metadata |  |
| 149 | 2607.27832 | 2026-07 | The X-ray catalogue of FGK stars within 10 pc: The coronal temperature-brightness relation explained with the  | small | metadata |  |
| 150 | 2608.21384 | 2026-07 | Beyond Two Bytes per Letter: Tokenization Overhead in Cyrillic AI Systems | byte | metadata |  |
| 151 | 2608.00582 | 2026-08 | Writing-System-Level Tokenizer Adaptation for Byte-Level BPE | byte | metadata |  |
| 152 | 2608.00837 | 2026-08 | Pruned BPE: Post-training Visibility Pruning and Token Reallocation for Byte Pair Encoding | byte | metadata |  |
| 153 | 2608.04678 | 2026-08 | Kathleen Writes: Autoregressive Generation and Data Scaling Without Attention | byte | metadata |  |
| 154 | 2608.04944 | 2026-08 | A geometry-based deep equilibrium model for image restoration under multiplicative Gamma noise | arch | metadata |  |
| 155 | 2608.07897 | 2026-08 | Semantic-Aided Iterative Decoding for Uplink Non-Orthogonal Transmission | byte | metadata |  |
| 156 | 2608.08989 | 2026-08 | How Far Do Foundation Models Transfer to Infant Signals? A Cross-Dataset Transfer Audit with a Unified Need On | byte | metadata |  |
| 157 | 2608.10188 | 2026-08 | What Actually Serializes GPU LZ77 Decode: Three Decoders, Three Mechanisms, and an Encode-Time Lever That Remo | byte | metadata |  |
| 158 | 2608.11071 | 2026-08 | Scaling Laws for Majority-based Opinion Dynamics in the Presence of Stubborn Agents | small | metadata |  |
| 159 | 2608.14691 | 2026-08 | The Quantum Shortcut: Complex Phase-State Dynamics Reduce the Optimization Steps of Sequence Models | byte | metadata |  |
| 160 | 2608.15080 | 2026-08 | A Pilot Study of Autocompleting Tokenizers | byte | metadata |  |
| 161 | 2608.17325 | 2026-08 | What Tokens are Learned when Tokenization is Optimized Jointly with Language Modeling? | byte | metadata |  |
| 162 | 2608.21837 | 2026-08 | Towards Bitstream-corrupted Harsh Visual Understanding: Through Bitstream Language Modeling as Robust Semantic | byte | metadata |  |
| 163 | 2608.22760 | 2026-08 | ByteAction: Byte-space Action Recognition Foundation Model | byte | metadata |  |
| 164 | 2608.23725 | 2026-08 | Response Renormalization for Critical Deep Equilibrium Models | arch | metadata |  |
| 165 | 2608.26449 | 2026-08 | Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility | byte | metadata |  |
| 166 | 2608.28151 | 2026-08 | Nested Byte-Level Vocabularies Are Cheap to Deploy and Expensive to Share: A Pre-Registered Negative Result | byte | metadata |  |
| 167 | 2608.30092 | 2026-08 | Arkios: An Open Bilingual English-Nepali Language Model Trained From Scratch, with a Devanagari-Aware Tokenize | byte | metadata |  |
| 168 | 2608.30337 | 2026-08 | In-Context Learning with Tabular Foundation Models and Problem Transformations for Multilabel Antimicrobial Pr | mech | metadata |  |
| 169 | 2609.01431 | 2026-09 | Efficiently Estimating Optimal Hyperparameter Scaling Laws through Power-Law Entropy Search | small | metadata |  |
| 170 | 2609.02339 | 2026-09 | AGI Maze Prediction Datasets: A Compact Benchmark for Learning World Dynamics with Transformers | byte | metadata |  |
| 171 | 2609.03320 | 2026-09 | Beyond .WAV: Design and Software Verification of VocalCap, a Traceable Browser-Based Audio Capture System for  | byte | metadata |  |
| 172 | 2609.03747 | 2026-09 | Closing the Semantic-Edge Gap: Tiny Language Models for 6G Wireless Intelligence | distill | metadata |  |
| 173 | 2609.04262 | 2026-09 | Low-Latency Spell Correction for Japanese Music Search Queries | byte | metadata |  |
| 174 | 2609.04646 | 2026-09 | Importance-Aware Low-Rank Distillation of Diffusion Transformers | distill | metadata |  |
| 175 | 2609.05782 | 2026-09 | Distilling Vision-Language Models for On-Device Fire Understanding | distill | metadata |  |
| 176 | 2609.05801 | 2026-09 | Evidence-Aligned Local Composition of Discrete Experts for Sequence Restoration | byte | metadata |  |
| 177 | 2609.06974 | 2026-09 | Train Overcomplete, Deploy Compact: Scaling Recovery Capacity for Structured LLM Pruning | distill | metadata |  |
| 178 | 2609.09934 | 2026-09 | Collision-Free Schedule Acquisition through Slotted ALOHA: Scaling Laws and Fluctuations | small | metadata |  |
| 179 | 2609.09974 | 2026-09 | Towards Stress-Aware Sentence-Level Filipino G2P With Weakly-Supervised ByT5 Fine-Tuning | byte | metadata |  |
| 180 | 2609.10321 | 2026-09 | On-Policy Distillation for Vision-Language Model Adaptation, an Effective Paradigm on Low-Quality Multimodal D | distill | metadata |  |
| 181 | 2609.11231 | 2026-09 | A Voice-Interactive Multi-Agent System for Smart Operating Rooms: Architecture Design and Key Technologies | byte | metadata |  |
| 182 | 2609.12303 | 2026-09 | Breaking the Token Ceiling: Distilling Smaller, Stronger Byte Models | byte | metadata |  |
| 183 | 2609.12913 | 2026-09 | Parameter-Efficient Retrievers for Polish and European Languages | distill | metadata |  |
| 184 | 2609.13580 | 2026-09 | FLoKD: Adaptive Knowledge Distillation for Federated Low-Rank LLM over Wireless Networks | distill | metadata |  |
| 185 | 2609.14967 | 2026-09 | A Corpus-Aligned Uthmani-to-Standard Quranic Word Mapping and a Deterministic Recitation Validator | byte | metadata |  |
| 186 | 2609.16485 | 2026-09 | Certified Inference and Training for Deep Equilibrium Networks: A Continuation Framework with Polynomial Compl | arch | metadata |  |
| 187 | 2609.18304 | 2026-09 | Rollback the World, Keep the Reflection: Rollback-Induced Reflection for Long-Horizon LLM Agents | distill | metadata |  |
| 188 | 2609.18516 | 2026-09 | Align, Integrate, and Fire: Efficient Token-Level Alignment for Zero-Shot SpeechLLMs | distill | metadata |  |
| 189 | 2609.19622 | 2026-09 | Geometric Gain Graph: Zero-Token Graph Construction for Multi-Hop RAG | byte | metadata |  |
| 190 | 2609.21638 | 2026-09 | Detectability limits of scaling laws | small | metadata |  |
| 191 | 2609.22519 | 2026-09 | The Choreographic Genome: Amplifying the Silent Structure of Text into Dance | byte | metadata |  |
| 192 | 2609.23601 | 2026-09 | PREM: Prefix-Steered Recurrent Memory for Long-Video Understanding | byte | metadata |  |
| 193 | 2609.24042 | 2026-09 | Q-DEQ: Discrete Solving and Quantization for Deep Equilibrium Models in Time Series Forecasting under Edge Dep | arch | metadata |  |
| 194 | 2609.24177 | 2026-09 | Efficient LLM Distillation for Bangladesh Legal Context: A Smartphone-Compatible Retrieval-Augmented Generatio | distill | metadata |  |
| 195 | 2609.25081 | 2026-09 | ufakzeka-1: Building and Evaluating a 151M-Parameter Turkish Language Model from Scratch | byte | metadata |  |
| 196 | 2609.25643 | 2026-09 | Ladders of Thought: A Self-Evolving Curriculum of Progressively Simplified Reasoning Traces | distill | metadata |  |
| 197 | 2609.26893 | 2026-09 | ACTS: A multi-tier benchmark evaluating LLM cipher identification under controlled blind conditions | byte | metadata |  |
| 198 | 2609.29060 | 2026-09 | Transformers as Cross-Task Learners: Shared Structure Drives Sample Efficiency in In-Context Learning | mech | metadata |  |
| 199 | 2609.31003 | 2026-09 | Weaponizing Ground Truth: Data Poisoning Attacks by Exploiting Boundary Misalignment Between Antivirus Softwar | byte | metadata |  |
| 200 | 2609.31012 | 2026-09 | Breaking the Black Box: Byte-Level Boundary Inference of Real-World Antivirus Systems | byte | metadata |  |
| 201 | 2609.31224 | 2026-09 | Acoustic-to-Text KV Compression for Full-Duplex Speech Models | distill | metadata |  |
| 202 | 2609.31458 | 2026-09 | Nonparametric In-Context Learning under Growing Geometric Complexity: Minimax Optimality and Local Geometry-Ad | mech | metadata |  |
| 203 | 2609.32168 | 2026-09 | A Priority-Aware Dual-Channel Feature Fusion Method for Urban Rail Service Traffic Classification | byte | metadata |  |
| 204 | 2609.33395 | 2026-09 | Preserving Morphemes: Morphology-Guided Pre-Tokenization for Nepali | byte | metadata |  |
| 205 | 2609.33601 | 2026-09 | JustQuant: You Don't Need Smoothing, SVD, or Rotation for 4-Bit Activation Quantization | distill | metadata |  |
| 206 | 2609.33727 | 2026-09 | A Statistical Perspective on Knowledge Distillation: Foundations, Classical Methods, and Large Language Model  | distill | metadata |  |
| 207 | 2609.33791 | 2026-09 | Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models? | distill | metadata |  |
| 208 | 2609.34408 | 2026-09 | Distilling Visual Reasoning into Text Space | distill | metadata |  |
| 209 | 2609.34539 | 2026-09 | TSGate: Timestep-Aware Gated Attention for Diffusion Transformers | arch | metadata |  |
| 210 | 2609.35457 | 2026-09 | How Far Are We from Removing the Visual Encoder? Scaling Laws for Encoder-Free Multimodal Pretraining | small | metadata |  |
| 211 | 2609.35459 | 2026-09 | Compressed LLM Reprogramming for Vision-Aided Beam Prediction in Vehicular Networks | distill | metadata |  |
| 212 | 2609.35932 | 2026-09 | Same Bytes, Different Authority: Reserved-Token Representations in Chat-Template Prompt Injection | byte | metadata |  |
| 213 | 2609.36371 | 2026-09 | LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents | byte | metadata |  |
| 214 | 2609.36630 | 2026-09 | A Comprehensive Survey of Agent Distillation across Models, Artifacts, and Harnesses | distill | metadata |  |
| 215 | 2609.36695 | 2026-09 | Know Thyself, Teach Thyself: Internal Information Flow for Selective Self-Distillation | distill | metadata |  |
| 216 | 2609.36734 | 2026-09 | Distilling What Matters: Confidence-Aware Selective Distillation for Large Language Models | distill | metadata |  |
| 217 | 2609.36941 | 2026-09 | Practical Secrets Extraction against Black-box LLMs | distill | metadata |  |
| 218 | 2609.38668 | 2026-09 | Z-Sigil: A Public-Key Cryptosystem with Chained Selection over a Fiber Bundle of Module-Lattice Keys | byte | metadata |  |
| 219 | 2609.39001 | 2026-09 | The Invisible Language Tax: Token Premiums of French and Regional Languages in 2026 LLM Tokenizers, and a Fren | byte | metadata |  |
| 220 | 2609.39346 | 2026-09 | Offline Guidance, Online Reasoning: Reusing LLM Feedback for Small Language Models | distill | metadata |  |
| 221 | 2609.39920 | 2026-09 | MCD: Causal Distillation of Multimodal In-Context Learning in Large Vision-Language Models | distill | metadata |  |
| 222 | 2611.28001 | 2026-09 | Social-Qwen: From Individual Nonverbal Cues and Emotion to Multiparty Social Dynamics Understanding with Instr | distill | metadata |  |
| 223 | 2610.00997 | 2026-10 | Distilling Directional Verification | distill | metadata |  |
| 224 | 2610.01634 | 2026-10 | Yo-ByT5: High-Fidelity Yorùbá Diacritic Restoration and Its Robustness to Quantization | byte | metadata |  |
| 225 | 2610.01984 | 2026-10 | Universal Byte-Level Encoding: UTF-8/UTF-16 Routing to Reduce Cross-Script Token-Budget Disparities | byte | metadata |  |
| 226 | 2610.03463 | 2026-10 | Generalization of Transformer-Based Neural Quantum States via In-Context Learning | mech | metadata |  |
| 227 | 2610.03842 | 2026-10 | KVE-KD: Key Visual Evidence-Guided Knowledge Distillation for Vision-Language Models | distill | metadata |  |
| 228 | 2610.04898 | 2026-10 | A Systematic Analysis of the Predictive Power of LM Surprisal in Reading Chinese | ngram | metadata |  |
| 229 | 2610.04977 | 2026-10 | Do LLMs Understand Sequential Structure? A Controlled Study of Inference and Generation | ngram | metadata |  |
| 230 | 2610.05879 | 2026-10 | Learning to Learn a Language | byte | metadata |  |
| 231 | 2610.07247 | 2026-10 | Learning What to Distill: Bilevel Top-K Token Selection for Self-Distillation in Large Language Models | distill | metadata |  |
| 232 | 2610.07676 | 2026-10 | Exact-Solution Volume and Length Generalization in Transformers | pos | metadata |  |
| 233 | 2610.07706 | 2026-10 | WASD: Wasserstein-based Knowledge Distillation for Large Language Models | distill | metadata |  |
| 234 | 2610.07780 | 2026-10 | APEX: Speculate smarter, not deeper | ngram | metadata |  |
| 235 | 2610.07913 | 2026-10 | Multimodal Knowledge Distillation for Gastric Adenocarcinoma Classification from Whole-Slide Images | distill | metadata |  |
| 236 | 2610.07936 | 2026-10 | Pseudowords as probes: Large Language Models show little of the sublexical sensitivity that governs human pseu | ngram | metadata |  |
| 237 | 2610.08208 | 2026-10 | STRUCTURALCOST: A controlled reading time dataset for modeling human sentence processing difficulty | ngram | metadata |  |
| 238 | 2610.08540 | 2026-10 | Toward Alignment Scaling Laws: A Framework and First Preregistered Measurements | small | metadata |  |
| 239 | 2610.08592 | 2026-10 | CNet: A Complex-Valued Deep Learning Framework with Wirtinger Autodifferentiation and FFT--Hadamard Convolutio | byte | metadata |  |
| 240 | 2610.09124 | 2026-10 | Spatial Induction Heads: In-Context Learning of Multidimensional Cellular Automata | mech | metadata |  |
| 241 | 2610.09209 | 2026-10 | Multi-Objective Aligned Small Language Model Framework for SUD Patient Dialogue Generation | distill | metadata |  |
| 242 | 2610.10042 | 2026-10 | Learning to Accumulate Knowledge with Mutual Information | distill | metadata |  |
| 243 | 2610.10533 | 2026-10 | EngramEdit: Decoupled Knowledge Updates in LLMs through Conditional Memory | ngram | metadata |  |
| 244 | 2610.10630 | 2026-10 | Phase-HDC: Replacing Optimizer History with Gradient Thresholds in Discrete Phase Learning | byte | metadata |  |
| 245 | 2610.10854 | 2026-10 | KDFP: A first-principles approach to knowledge distillation in large language models | distill | metadata |  |
| 246 | 2610.11303 | 2026-10 | Efficient Multi-Granularity Knowledge Transfer for Radiology Report Generation | distill | metadata |  |
| 247 | 2610.11790 | 2026-10 | Easy to anticipate, hard to compute: boundary dependence finds the computed outputs that entropy patching miss | byte | metadata |  |
| 248 | 2610.12114 | 2026-10 | Universal Textual Teaching for LLMs | distill | metadata |  |
| 249 | 2610.12571 | 2026-10 | An all-transistor physical-learning transformer can be trained to perform in-context learning | mech | metadata |  |
| 250 | 2610.12806 | 2026-10 | Trainable Quantum-Native Language Models: Dissipative Memory, Capacity Limits, and Hardware Validation | byte,ngram | metadata |  |
| 251 | 2610.12998 | 2026-10 | Evaluating LLM Creativity through Long-Tail Performance | ngram | metadata |  |
| 252 | 2610.13134 | 2026-10 | Neurograf v1: An End-to-End Romanian-First Language Model Family | byte | metadata |  |
| 253 | 2610.13607 | 2026-10 | BLiMPPI: Benchmark of Linguistic Minimal Pairs for Polarity Items | ngram | metadata |  |
| 254 | 2610.13704 | 2026-10 | Benchmarking Content-Defined Chunking Algorithms for Data Deduplication | byte | metadata |  |
| 255 | 2610.14378 | 2026-10 | Tokenization-Invariant Watermarking: A Byte-Local Method for LLM Text | byte | metadata |  |
| 256 | 2610.14427 | 2026-10 | ByteMark: A Unified Byte-Level Watermark for Detection Across Language Models | byte | metadata |  |
| 257 | 2610.14921 | 2026-10 | Representation Drift in Continual Learning: LoRA versus N-gram Memory | ngram | metadata |  |
| 258 | 2610.15398 | 2026-10 | GA-SVD: Generation-aware Singular Value Decomposition for LLM Compression | distill | metadata |  |
| 259 | 2610.15431 | 2026-10 | Harnessing SPAD Noise: Test-Time Gated Attention for Indoor Depth Estimation | arch | metadata |  |
| 260 | 2610.16004 | 2026-10 | Integration of a CME Flux Rope Model with Magnetic Field Draping in Heliospheric Simulations | pos | metadata |  |
| 261 | 2610.16297 | 2026-10 | SLDBench v2: Active Scaling Law Discovery | small | metadata |  |
| 262 | 2610.16551 | 2026-10 | Aditya-L1 and SDO Observations of a Confined X-Class Flare with an EUV Late Phase: Thermal and Nonthermal Emis | pos | metadata |  |
| 263 | 2610.16597 | 2026-10 | DEFlow: Deep Equilibrium Flow Maximum-Entropy Reinforcement Learning | arch | metadata |  |
| 264 | 2610.17461 | 2026-10 | Distilling Text LMs into Speech-to-Speech LMs by Matching Internal Text Predictions | distill | metadata |  |
| 265 | 2610.17853 | 2026-10 | DVTR-KD: Distilling Vision-Language Models via Intermediate Visual Token Reconstruction | distill | metadata |  |
| 266 | 2610.18787 | 2026-10 | Bytes to Threats: Byte-Sequence Transformer For Malware Detection | byte | metadata |  |
| 267 | 2610.19348 | 2026-10 | Magnetic Reconnection Governs the Entire Lifecycle of Solar Eruptive Magnetic Flux Rope | pos | metadata |  |
| 268 | 2610.19601 | 2026-10 | PA1-OPD: One-Step Prefix-Augmented On-Policy Distillation for Language Model Pretraining | distill | metadata |  |
| 269 | 2610.20056 | 2026-10 | Flares and flux ropes: an entangled story | pos | metadata |  |
| 270 | 2610.20456 | 2026-10 | The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation | ngram | metadata |  |
| 271 | 2610.20570 | 2026-10 | Manacá-1B-Instruct-2: Reproducible Safety Alignment for a Native Brazilian-Portuguese LLM. Negative DPO Result | ngram | metadata |  |
| 272 | 2610.20586 | 2026-10 | Continuum Attention | byte | metadata |  |
| 273 | 2610.21810 | 2026-10 | N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models | ngram | metadata |  |
| 274 | 2610.21877 | 2026-10 | Aligning LLMs with Sparse Retrieval via Adaptive Sparse Supervision | distill | metadata |  |
| 275 | 2610.22071 | 2026-10 | The Right Byte First: How UTF-16 Helps Multilingual Boundary Prediction | byte | metadata |  |
| 276 | 2610.22529 | 2026-10 | Pearl-Chat: Engineering a native Luganda language model from first principles in JAX and Flax NNX | byte | metadata |  |
| 277 | 2610.22906 | 2026-10 | FederatedBytes: Tokenizer-Free, Byte-Level Small Language Models for Efficient Multimodal Federated Learning | byte | metadata |  |
| 278 | 2610.23051 | 2026-10 | Agentic In-Context Learning: What Algorithms Can Transformers Learn in Closed-Loop Interaction? | mech | metadata |  |
| 279 | 2610.23453 | 2026-10 | Predictable Scaling: Efficient Model Exploration via Scaling-Law Prediction | small | metadata |  |
| 280 | 2610.23455 | 2026-10 | HydraLLM: Adaptive Width Slicing for Elastic Text and Vision-Language Models | distill | metadata |  |
| 281 | 2610.23469 | 2026-10 | When Evidence Vanishes: Distilling Visual-Evidence Dependency in Medical Vision-Language Models | distill | metadata |  |
| 282 | 2610.24441 | 2026-10 | Transformers as Adaptive Kernel Learners across Tasks for In-Context Learning | mech | metadata |  |
| 283 | 2610.25836 | 2026-10 | Where RL Breaks: Localizing and Repairing Failures via Targeted Continued Pretraining | ngram | metadata |  |
| 284 | 2610.26181 | 2026-10 | Reading Time Modeling with Pixel-Based Language Models | byte | metadata |  |
| 285 | 2610.26974 | 2026-10 | Transformers Learn Two Competing Sorting Algorithms, and Only One Length-Generalizes | pos | metadata |  |
| 286 | 2610.27628 | 2026-10 | PAR: Progress-Aligned Recurrence for Length Generalization in State Tracking | pos | metadata |  |
| 287 | 2610.28385 | 2026-10 | RACE: RoPE-Aligned Attention Compression Based on Query-Key Activation Energies | pos | metadata |  |
| 288 | 2610.28576 | 2026-10 | The Token-Energy Law of LLM Decode: Active Bytes and Realized Time Account for Joules per Token | byte | metadata |  |
| 289 | 2610.28799 | 2026-10 | Where Do Legal Factors Live in LLMs? | distill | metadata |  |
| 290 | 2610.28914 | 2026-10 | D-Skill: Distilling Teacher Knowledge through Agent Skills | distill | metadata |  |
| 291 | 2610.28922 | 2026-10 | Constrained Tagging for Span Labeling | byte | metadata |  |
| 292 | 2610.29162 | 2026-10 | Why is AI-generated language so hard to understand? | ngram | metadata |  |
| 293 | 2610.30067 | 2026-10 | GoiBERT: Compact Vietnamese Language Models via Two-Stage Knowledge Distillation | distill | metadata |  |
| 294 | 2610.31125 | 2026-10 | Delta N-gram: Forward-Only Continual Writing into a Language Model's Native N-gram Memory | ngram | metadata |  |
| 295 | 2610.31646 | 2026-10 | Low-Bit N-Gram Embeddings for Language Models | ngram | metadata |  |
| 296 | 2610.32881 | 2026-10 | NgramRL: Accelerating RL Post-Training for Structured Generation via Rollout-Aware N-gram Speculative Decoding | ngram | metadata |  |
| 297 | 2610.33017 | 2026-10 | AdaptTok-Indic: Script-Aware Adaptive Tokenization for Indic Languages | byte | metadata |  |
| 298 | 2610.33583 | 2026-10 | When the Weakest Language Keeps Moving: ARMOR-DP for Multilingual BabyLM | byte | metadata |  |
| 299 | 2610.33740 | 2026-10 | A Distribution-Matching Perspective on LLM Training Algorithms | distill | metadata |  |
| 300 | 2610.33745 | 2026-10 | POD-RoPE: Rotary Position Encoding over Physical Observation Distributions for Embodied AI | pos | metadata |  |
| 301 | 2610.34103 | 2026-10 | T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding | distill | metadata |  |
| 302 | 2610.34199 | 2026-10 | SRA: Selective Residual Adaptation for LLM Reasoning Enhancement | distill | metadata |  |
| 303 | 2610.34563 | 2026-10 | Recursive CLIP: Vision-Language Distillation with Looped Transformer Blocks | distill | metadata |  |
| 304 | 2610.34729 | 2026-10 | Semantic SCL Decoding for Polar Codes | byte | metadata |  |
| 305 | 2610.34886 | 2026-10 | ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning | distill | metadata |  |
| 306 | 2610.35985 | 2026-10 | Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs | ngram | metadata |  |
| 307 | 2610.37019 | 2026-10 | V-LUMEN: Visual Lookup Memory for Embedding Scaling in Vision-Language Models | ngram | metadata |  |
| 308 | 2610.37157 | 2026-10 | What Survives Distillation? A Mechanistic Interpretability Study of GPT-2 and DistilGPT-2 | distill | metadata |  |
| 309 | 2610.37214 | 2026-10 | Coherent Radio Emission from Flux Rope Mergers in 3D Relativistic Reconnection | pos | metadata |  |
| 310 | 2610.37266 | 2026-10 | Watermark Basins: Black-Box Detection of Distilled LLMs | ngram | metadata |  |
| 311 | 2610.37729 | 2026-10 | Pooled Testing under Congestion: Operational Scaling Laws for Pool-Size Selection | small | metadata |  |
| 312 | 2610.37903 | 2026-10 | Think Twice: The Metis-1.6 Technical Report | ngram | metadata |  |
| 313 | 2610.38788 | 2026-10 | Gold vs.~Translation: Are We Measuring Language, Knowledge, or Locality in Translated Benchmarks? | data | metadata |  |
| 314 | 2610.38833 | 2026-10 | Discovering Jailbreaks via Curriculum of Models | data | metadata |  |
| 315 | 2610.38855 | 2026-10 | Semantic-Assisted Joint Channel Estimation and Symbol Detection for MU-MIMO Systems | byte | metadata |  |
| 316 | 2610.39056 | 2026-10 | When Does Closed-Loop Curriculum Adaptation Help GRPO? An Analysis on Countdown | data | metadata |  |
| 317 | 2610.40051 | 2026-10 | Rethinking Pre-pretraining | data | metadata |  |
| 318 | 2610.40394 | 2026-10 | Scaling Mathematical Proof Supervision from Structured Textbooks | data | metadata |  |
| 319 | 2610.41074 | 2026-10 | Where, When, and How Many Bits? Scaling Laws for SGD with Stochastic Rounding | small | metadata |  |
| 320 | 2610.41218 | 2026-10 | A Positional Realizability Theory of Length Generalization in Single-Head Attention | pos | metadata |  |
| 321 | 2610.41822 | 2026-10 | Trainable Vector Quantization for Large Language Models | distill | metadata |  |
| 322 | 2610.42149 | 2026-10 | Latent Reasoning in Continuous Space for Unified Multimodal Models | data | metadata |  |
| 323 | 2611.00573 | 2026-10 | Scaling Laws for Parameter Setting in Digitized Counterdiabatic QAOA | small | metadata |  |
| 324 | 2611.00590 | 2026-10 | State-Aware Activation Recomputation with Replay Contracts and Selective Preservation | byte | metadata |  |
| 325 | 2611.00737 | 2026-10 | Can Jev Improve Demonstration Retrieval for In-Context Learning? | distill | metadata |  |
| 326 | 2611.00892 | 2026-10 | Learning to Group and Order: Cross-Instance Self-Supervised RL for Vision-Centric MLLMs | data | metadata |  |
| 327 | 2611.01191 | 2026-10 | ArSciKids: Arabic Curriculum-Aligned Datasets for Scientific Experiment and Multiple-Choice Question Generatio | data | metadata |  |
| 328 | 2611.02011 | 2026-11 | MedPsy: State-of-the-Art Small Medical Language Models for Efficient Edge Deployment | data | metadata |  |
| 329 | 2611.02270 | 2026-11 | Hinted Scaling Laws | small | metadata |  |
| 330 | 2611.02330 | 2026-11 | Spatial Transfusion: From Structured Spatial Scene Understanding to Generation and Editing | data | metadata |  |
| 331 | 2611.02457 | 2026-11 | Multi-Teacher Reasoning Distillation for LLM Recommendation with Self-Exploration | distill | metadata |  |
| 332 | 2611.02810 | 2026-11 | TRIO: Task Refinement with Individual Optimization for Retrieval-Augmented Generation | data | metadata |  |
| 333 | 2611.02817 | 2026-11 | In-context learning of solution to simple linear regression task using transformer with masked linear self-att | mech | metadata |  |
| 334 | 2611.03125 | 2026-11 | SurgPace: Complexity-Aware Progressive Distillation for Surgical Multimodal Large Language Models | distill,data | metadata |  |
| 335 | 2611.04902 | 2026-11 | Attending to Memory Writes Reduces Seed Variability in Recurrent Length Generalization | pos | metadata |  |
| 336 | 2611.05255 | 2026-11 | Going Deeper With Memories | byte | metadata |  |
| 337 | 2611.05611 | 2026-11 | Hybrid Spark: Adaptive Speculative Decoding That Lets the Content Choose the Drafter | ngram | metadata |  |
| 338 | 2611.05643 | 2026-11 | Data-Efficient Scaling-Law Discovery for Recommendation Systems via Coupled Hyperparameter Scaling | small | metadata |  |
| 339 | 2611.06006 | 2026-11 | Familiar letters, not related languages, let unseen languages into a shared space of meaning | byte | metadata |  |
| 340 | 2611.06170 | 2026-11 | AssameseLM-E2B: An Open-Weight Assamese Language Model for Efficient Consumer-Grade Deployment | byte | metadata |  |
| 341 | 2611.07452 | 2026-11 | Understanding Self-Supervised Representation Learning for Encrypted Traffic | byte | metadata |  |
| 342 | 2611.07853 | 2026-11 | CANMentor: A Large-Small Model Collaboration Framework for CAN Bus Intrusion Detection | distill | metadata |  |
| 343 | 2611.07988 | 2026-11 | Compression Through a Context Lens: Evaluating Adaptation, Quantization, and Distillation in Arabic Legal LLMs | distill | metadata |  |
| 344 | 2611.09222 | 2026-11 | Khmer PFGen-Bench: Building a Judge-Free Benchmark for Open-Ended Generation in a Low-Resource Language | ngram | metadata |  |
| 345 | 2611.09252 | 2026-11 | Rethinking MoE Load Balancing as Feedback Control | data | metadata |  |
| 346 | 2611.09554 | 2026-11 | Query-Guided RoPE Modulation for Lost-in-the-Middle Mitigation in Long-Context LLMs | pos | metadata |  |
| 347 | 2611.10096 | 2026-11 | Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems | byte | metadata |  |
| 348 | 2611.10209 | 2026-11 | Compact Greek Language Models from Scratch: Pretraining 500M- and 1B-Parameter Decoder-Only Transformers | byte | metadata |  |
| 349 | 2611.11232 | 2026-11 | TLRS-DPO: Token-Level Risk Scoring for Better Direct Preference Optimization | data | metadata |  |
| 350 | 2611.11399 | 2026-11 | RoCoMark: Robust Code Watermarking Against LLM-Based Functionality-Preserving Rewriting Attacks | distill | metadata |  |
| 351 | 2611.11598 | 2026-11 | Perturbing Inputs Improves Pretraining Distillation | distill | metadata |  |
| 352 | 2611.11820 | 2026-11 | Exploiting Native Hardware Heterogeneity: Custom GPSIMD Operators for Accelerating Emerging LLM Memory on AWS  | ngram | metadata |  |
| 353 | 2611.12356 | 2026-11 | DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees | ngram | metadata |  |
| 354 | 2611.13059 | 2026-11 | A Multi-Word Tokenizer for 204 Languages That Needs Fewer Tokens Than GPT-4o's, Including on English | byte | metadata |  |
| 355 | 2611.13137 | 2026-11 | Byzantine-Robust Muon: Resilient Momentum Orthogonalization for Distributed Learning | byte | metadata |  |
| 356 | 2611.13334 | 2026-11 | Disentangling Multimodal Rotary Positional Embedding in Vision-Language Models | pos | metadata |  |
| 357 | 2611.13413 | 2026-11 | Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines | ngram | metadata |  |
| 358 | 2611.13539 | 2026-11 | Exploiting Feature-invariant Scaling Laws for Efficient A/B Experimentation in Recommendation Systems | small | metadata |  |
| 359 | 2611.13609 | 2026-11 | Post-OCR Correction of Mixed-Script Uzbek Text: Byte-Level ByT5 with an Empirical Homoglyph Noise Matrix | byte | metadata |  |
| 360 | 2611.13627 | 2026-11 | Curriculum proof repair with learned counterexamples | data | metadata |  |
| 361 | 2611.13689 | 2026-11 | Walrus Technical Report | data | metadata |  |
| 362 | 2611.13990 | 2026-11 | On the information rate of phones, syllables and words | ngram | metadata |  |
| 363 | 2611.14459 | 2026-11 | When does text encoding matter for language modeling? | byte | metadata |  |
| 364 | 2611.14774 | 2026-11 | An LLM Is All You Need: Data-Efficient Adaptation to Full-Duplex, Word-Level Spoken Dialogue | data | metadata |  |
| 365 | 2611.16843 | 2026-11 | Shortcuts or Memorisation? Revisiting Data Corruption in Natural Language Understanding with Large Language Mo | ngram | metadata |  |
| 366 | 2611.17772 | 2026-11 | Antidistillation is Cheap: Lightweight Distillation-Resistance via Stylistic Corruption | distill | metadata |  |
| 367 | 2611.18113 | 2026-11 | Folding Language Models into Themselves | distill | metadata |  |
| 368 | 2611.20254 | 2026-11 | VoxMel TTS Technical Report | byte | metadata |  |
| 369 | 2611.20409 | 2026-11 | Integrated GPU Core for Mamba-3 | long | metadata |  |
| 370 | 2611.20415 | 2026-11 | Augmenting Pretrained Language Models with N-gram Embeddings through Incremental Training | ngram | metadata |  |
| 371 | 2611.20524 | 2026-11 | GaugeRoPE: RoPE-Compatible Executable Latent Attention | pos | metadata |  |
| 372 | 2611.20564 | 2026-11 | Strict Capabilities with a PNVI Escape Hatch | byte | metadata |  |
| 373 | 2611.20612 | 2026-11 | Learning Design Taste through Verifiable Synthetic Environments and Agentic Reinforcement Learning | data | metadata |  |
| 374 | 2611.20705 | 2026-11 | Colours and Flavours: ropes and colour reconnection as string multiplets | pos | metadata |  |
| 375 | 2611.20969 | 2026-11 | AutoDiDact: Input Reduction over Inferred Structure | byte | metadata |  |
| 376 | 2611.22280 | 2026-11 | XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools | long | metadata |  |
| 377 | 2611.22310 | 2026-11 | EviDARL: Evidence-Centric Dual-Agent Reasoning via Alternating Reinforcement Learning for Multi-Table Question | long | metadata |  |
| 378 | 2611.22446 | 2026-11 | As Student Rollouts Continue, Visual Backdoors Keep Growing | distill | metadata |  |
| 379 | 2611.22541 | 2026-11 | From Perception to Simulation: Unveiling and Empowering Mental Spatial Dynamics in MLLMs | data | metadata |  |
| 380 | 2611.22746 | 2026-11 | LaFlash: Capacity-Driven Acceleration for Coding Agent Workflows via QLC-HBF | long | metadata |  |
| 381 | 2611.22842 | 2026-11 | SilverSpoon-KD: A General-Purpose Toolkit for Knowledge Distillation | distill | metadata |  |
| 382 | 2611.23093 | 2026-11 | What's in a Tree ? Hierarchical $n$-gram models as controlled approximators of language | ngram | metadata |  |
| 383 | 2611.23229 | 2026-11 | Ambient LLMs: Data-Efficient Supervised Fine-tuning via Temperature Matching | distill | metadata |  |
| 384 | 2611.23386 | 2026-11 | Chorus: Shared N-gram Embeddings with Layer-wise Adaptation | ngram | metadata |  |
| 385 | 2611.23633 | 2026-11 | Option-GRPO: Hierarchical RL Against AI Slop in Code Generation for Unseen SDKs | data | metadata |  |
| 386 | 2611.23674 | 2026-11 | Learning What to Degrade: A Recoverability-Aware Curriculum for Reliable Smart-Glasses Super-Resolution | data | metadata |  |
| 387 | 2611.23684 | 2026-11 | Variable Length Diffuse Everything: Arbitrary Length Generative Modeling on Arbitrary State Spaces | pos | metadata |  |
| 388 | 2611.24059 | 2026-11 | Replay, Don't Resample: Off-Policy Consolidation of Long-Horizon RL Experts | data | metadata |  |
| 389 | 2611.24301 | 2026-11 | LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers | long | metadata |  |
| 390 | 2611.24697 | 2026-11 | Depth Before Breadth: Reverse-to-Forward Curriculum with Advantage Decomposition for LLM Agent | data | metadata |  |
| 391 | 2611.24721 | 2026-11 | Induction Head Origins of SLAM-ASR Speech Recognition Models | mech | metadata |  |
| 392 | 2611.24959 | 2026-11 | ICARE: cross-domain text classification with incremental class-aware representation and distillation learning | distill | metadata |  |
| 393 | 2611.25151 | 2026-11 | Rate-distortion Assessment for Hierarchical Content Summarization | long | metadata |  |
| 394 | 2611.25537 | 2026-11 | Query-Aware vs. Query-Agnostic Training-Free Video Token Pruning in Multimodal LLMs | long | metadata |  |
| 395 | 2611.25810 | 2026-11 | Hard X-ray flux rope anchor points in the October 2024 X9 flare | pos | metadata |  |
| 396 | 2611.25938 | 2026-11 | DTS: Delta-Based Tile Scoring for Efficient Long-Context Sparse Attention | long | metadata |  |
| 397 | 2611.26106 | 2026-11 | AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling | long | metadata |  |
| 398 | 2611.26117 | 2026-11 | ChronoPatch: Black-Box Energy-Latency Attacks on Vision-Language Models | ngram | metadata |  |
| 399 | 2611.26268 | 2026-11 | Accelerating Mixture of Block Attention via Dynamic Routing, KV-Centric Execution and Runtime Pipelining | long | metadata |  |
| 400 | 2611.26363 | 2026-11 | HiSA: Sparsifying the Hidden Dimension of RoPE Attention in LLMs | pos | metadata |  |
| 401 | 2611.26584 | 2026-11 | Represented but misread: Post-training changes how language models read out what they represent | ngram | metadata |  |
| 402 | 2611.27064 | 2026-11 | Dynamic Token Merging for Efficient Vision-Language Models | byte | metadata |  |
| 403 | 2611.27233 | 2026-11 | LongCat Recall Sparse Attention: Co-Designing Key Organization and Retrieval for Long-Context Inference | long | metadata |  |
| 404 | 2611.27506 | 2026-11 | How Many Bytes Has a BPE Model Seen? Estimating Byte-Token Exposure in Pretraining from Corpus Statistics and  | byte | metadata |  |
| 405 | 2611.27620 | 2026-11 | Sketch2TikZ: Multi-Reward Reinforcement Learning for Converting Hand-Drawn Sketches to Executable TikZ | data | metadata |  |
| 406 | 2611.27701 | 2026-11 | FOREST: Coordinating Tree-based HBF, RRAM, and HBM for Efficient Speculative LLM Inference | long | metadata |  |
| 407 | 2611.28097 | 2026-11 | ORDO: Fine-Grained Motion Understanding in Video LLMs via Order-Dependent Supervision | data | metadata |  |
| 408 | 2611.28502 | 2026-11 | Shoonya: Zero-Socket In-Process Small Language Models for Graph Databases with Schema-Epoch KV Caching, Live C | distill | metadata |  |
| 409 | 2611.28603 | 2026-11 | Bridging Teacher-Student Capability Gaps with Recurrent Computation | distill | metadata |  |
| 410 | 2611.29062 | 2026-11 | HyperHarness: Learning to Generate Personalized Agent Harnesses from User Histories | long | metadata |  |
| 411 | 2611.29293 | 2026-11 | GALILEO: Geometric RoPE with Galilean Key Transport for Dynamic Scenes | pos | metadata |  |
| 412 | 2611.29400 | 2026-11 | HGDNA: Overlapping k-mer Tokenization for Efficient Autoregressive Genomic Language Models | long | metadata |  |
| 413 | 2611.29690 | 2026-11 | MedTimeQ: Query-guided fusion of time-series foundation models and LLMs for multi-lead ECG classification | distill | metadata |  |
| 414 | 2611.30119 | 2026-11 | Could This BE Any More Wrong? Teaching VLMs to Know What They Don't Know in Document Extraction | data | metadata |  |
| 415 | 2611.31439 | 2026-11 | Transformers with Signatures: Towards Universal In-Context Learning in Path Space | mech | metadata |  |
| 416 | 2611.31790 | 2026-11 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters | byte | metadata |  |
| 417 | 2611.32039 | 2026-11 | FlashQLA: Efficient Context Parallelism for Gated DeltaNet | long | metadata |  |
| 418 | 2611.32063 | 2026-11 | Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration | long | metadata |  |
| 419 | 2611.32171 | 2026-11 | Mind the Band: The Hidden Frequency Variable in Geometric RoPE | pos | metadata |  |
| 420 | 2611.32423 | 2026-11 | Factorized Context Attention: From Emulated to Native Grid Probing | long | metadata |  |
| 421 | 2611.32802 | 2026-11 | Sample-Efficient In-Context Adaptation via Sleep | long | metadata |  |
| 422 | 2611.33004 | 2026-11 | LEGOSpec: A Composable and Efficient Framework for Speculative Draft Design and Training | long | metadata |  |
| 423 | 2611.33227 | 2026-11 | Real Package, Wrong Controller: Static Auditing of Vendor--Protocol Mismatches in LLM-Generated PLC Code | ngram | metadata |  |
| 424 | 2611.33670 | 2026-11 | Rethinking Knowledge Distillation for Diffusion Language Models | distill | metadata |  |
| 425 | 2611.33962 | 2026-11 | DLaR: Dynamic Stochasticity Control for Latent Reasoning in Large Language Models | data | metadata |  |
| 426 | 2611.34009 | 2026-11 | Non-perturbative charm production from color ropes in relativistic heavy ion collisions | pos | metadata |  |
| 427 | 2611.34051 | 2026-11 | KDA+: Understanding and Mitigating Recurrent State Instability | long | metadata |  |
| 428 | 2611.34575 | 2026-11 | Sage-Med: Scaling Medical Multimodal Intelligence | data | metadata |  |
| 429 | 2611.34823 | 2026-11 | The Linguistic Knowledge Benchmark: Do Language Models Know the Foundations of Early-Grade Literacy? | data | metadata |  |
| 430 | 2611.34831 | 2026-11 | Repairing the Trustworthiness of Distilled Language Models | distill | metadata |  |
| 431 | 2611.35024 | 2026-11 | Finite-time geometric focusing and current-sheet precursors in helical magnetic flux ropes | pos | metadata |  |
| 432 | 2611.35119 | 2026-11 | Metric 4D Modeling for Embodied Perception | pos | metadata |  |
| 433 | 2611.35339 | 2026-11 | TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model | data | metadata |  |
| 434 | 2611.35584 | 2026-11 | Large Learning Rates Impair Length Generalization | pos | metadata |  |
| 435 | 2611.35686 | 2026-11 | Neural strategy of cognitive map representation informs position encoding in visual transformer | pos | metadata |  |
| 436 | 2611.36027 | 2026-11 | Fisher-Rao Geodesic Attention: Spherical and Hyperbolic Attention from Information Geometry | pos | metadata |  |
| 437 | 2611.36106 | 2026-11 | InfiniSearch: Retrieval from LLM-Scale Corpora Beyond Lexical Matching | ngram | metadata |  |
| 438 | 2611.36226 | 2026-11 | Sparsity-Adaptive Mixture-of-Depth for Efficient Vision-Language Models | long | metadata |  |
| 439 | 2611.36334 | 2026-11 | BoschDreams-7V: Controllable Surround-View Video World Model for Long-Horizon Autonomous Driving | pos | metadata |  |
| 440 | 2611.36893 | 2026-11 | WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs | long | metadata |  |
| 441 | 2611.37133 | 2026-11 | UniMap-Verify: One-Class Map-Image Consistency Verification with MLLM-Guided Semantic Hard Negatives | data | metadata |  |
| 442 | 2611.37471 | 2026-11 | Scaling Laws for LLM Memory Sparsity | small | metadata |  |
| 443 | 2611.37568 | 2026-11 | Temporal shortcuts confound non-invasive auditory language decoding and motivate shortcut-free evaluation | pos | metadata |  |
| 444 | 2611.37727 | 2026-11 | Granite Docling V2: Technical Report | data | metadata |  |
| 445 | 2611.37898 | 2026-11 | AnyStitch: Generative Large Parallax Image Stitching | pos | metadata |  |
| 446 | 2611.37952 | 2026-11 | Native Position Reindexing for Sparse Attention | pos,long | metadata |  |
| 447 | 2611.38102 | 2026-11 | TRITRANS: Spatial-Depth Transformer for 3D Computational Pathology | pos | metadata |  |
| 448 | 2611.38224 | 2026-11 | Multiplier-less Neural Network Inference for Low-Power Embedded LSTMs | pos | metadata |  |
| 449 | 2611.38228 | 2026-11 | Does Representation Matching Make Refusal Harder to Ablate? A Controlled Study of Iterated Linear Attacks | distill | metadata |  |
| 450 | 2611.38447 | 2026-11 | CaDiS: Causal Diffusion Transformer for Streaming Speech Generation | pos | metadata |  |
| 451 | 2611.38895 | 2026-11 | Preserving Short Visual Events for Video Question Answering Under Byte and Token Budgets | byte | metadata |  |
| 452 | 2611.38935 | 2026-11 | PhyScale: Physically Grounded Object Size Correction in Text-to-Image Generation | pos | metadata |  |
| 453 | 2611.39140 | 2026-11 | SpikeToken: Learning Subword Vocabularies and Tokenizing Bytes with Spiking Networks | byte | metadata |  |
| 454 | 2611.39147 | 2026-11 | Average-Case Lower Bounds For Sparse-Attention LLMs (Or: Why Open-Source LLMs Are Falling Behind?) | long | metadata |  |
| 455 | 2611.39341 | 2026-11 | Cryptanalytic Extraction on a Single Full Transformer Block with Arbitrary Precision | pos | metadata |  |
| 456 | 2611.39489 | 2026-11 | Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM | byte | metadata |  |
| 457 | 2611.39543 | 2026-11 | SplitVerify: CPU-GPU Speculative Verification for Exact Long-Context Decoding | long | metadata |  |
| 458 | 2611.39991 | 2026-11 | Language-Guided Hierarchical Locomotion for Small-Scale Bipedal Robots: From Reinforcement Learning to Voice-C | data | metadata |  |
| 459 | 2611.40264 | 2026-11 | PrefixChain: Compact Prefix Caching for Hybrid LLMs | long | metadata |  |
| 460 | 2611.40349 | 2026-11 | Does Positional Encoding Matter for Semantic ID-based Generative Recommendation? | pos | metadata |  |
| 461 | 2611.40433 | 2026-11 | Streaming Visual Memory for Generative World-Action Models | pos | metadata |  |
| 462 | 2611.40521 | 2026-11 | HyperGPT: Toward Hyperspectral Image Understanding via Multimodal Large Language Models | pos | metadata |  |
| 463 | 2611.40596 | 2026-11 | When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models | pos | metadata |  |
| 464 | 2611.40926 | 2026-11 | Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory | ngram | metadata |  |
| 465 | 2611.41127 | 2026-11 | IndexServe: Disaggregating the Indexer as a Service for Efficient Sparse-Attention LLM Serving | long | metadata |  |
| 466 | 2611.41131 | 2026-11 | Nonuniform Near-Extremal Limits of High-Order Kerr Photon Rings: Critical Inclination, Scaling Laws, and Sourc | small | metadata |  |
| 467 | 2611.41371 | 2026-11 | Parametric Recognizability over the Integers | pos | metadata |  |
| 468 | 2611.41443 | 2026-11 | Native View Attention: Training-Free Ultra-High-Resolution Image Generation in Linear Time | pos | metadata |  |
| 469 | 2611.41631 | 2026-11 | What Comes Next? Teens Learning About and Designing Markov Chains Through Unplugged AI Activities | ngram | metadata |  |
| 470 | 2611.41874 | 2026-11 | Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context | long | metadata |  |
| 471 | 2612.00091 | 2026-11 | Gradient-Aware Scheduling: Coupling Curriculum and Staleness for Async Reinforcement Learning | data | metadata |  |
| 472 | 2612.00223 | 2026-11 | Revisiting Rotary Frequencies for Multi-View Attention | pos | metadata |  |
| 473 | 2612.00471 | 2026-11 | TERIM: Curriculum-Induced Compositional Specialists for Auditable Cooperative Multi-Agent Reinforcement Learni | data | metadata |  |
| 474 | 2612.19103 | 2026-11 | RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persi | ngram | metadata |  |
| 475 | 2612.00675 | 2026-12 | Convolutional Dynamic Rotary Positional Encoding | pos | metadata |  |
| 476 | 2612.00790 | 2026-12 | Latent Tools and Latent Context: Grounding Generation in Deterministic Sources | byte | metadata |  |
| 477 | 2612.00817 | 2026-12 | Equal Importance, Not Equal Area: Quantile Tokenization for Vision Backbones | pos | metadata |  |
| 478 | 2612.00952 | 2026-12 | AID-CIF: An AI-Enhanced Dynamic Curriculum Integration Framework for Agent-Mediated Education | data | metadata |  |
| 479 | 2612.01682 | 2026-12 | A Hands-On Introduction to Modern Decoder-Only Transformers | byte,pos | metadata |  |
| 480 | 2612.01823 | 2026-12 | Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation | long | metadata |  |
| 481 | 2612.02334 | 2026-12 | The Cross-Entropy Gap: Scaling Laws for Sign Descent and Gradient Descent | small | metadata |  |
| 482 | 2612.02679 | 2026-12 | Identifiability of LLaMA-style decoders | pos | metadata |  |
| 483 | 2612.03029 | 2026-12 | Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error | quant | metadata |  |
| 484 | 2612.03052 | 2026-12 | Strassen-Winograd Matrix Multiplies and Apple Silicon: Two Fast Things That Go Fast Together | quant | metadata |  |
| 485 | 2612.03091 | 2026-12 | Distilling Model-Inherent Reasoning Circuit for Large Language Models | distill | metadata |  |
| 486 | 2612.03368 | 2026-12 | Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level | byte | metadata |  |
| 487 | 2612.03548 | 2026-12 | From World Dynamics to Task Progress: Task-State World Models for Embodied Decision-Making | data | metadata |  |
| 488 | 2612.03585 | 2026-12 | Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA)  | quant | metadata |  |
| 489 | 2612.03683 | 2026-12 | Looked Up, Not Reconstructed: Vision-Language Models Retrieve Each Box Coordinate at Its Own Decoding Steps | pos | metadata |  |
| 490 | 2612.03875 | 2026-12 | SP-ViSD: Student-Paced Visual Curriculum for Self-Distillation of Vision-Language Models | data | metadata |  |
| 491 | 2612.03958 | 2026-12 | Beyond Pseudo-Labeling: Retrieval-Augmented Visual Tuning for Semi-Supervised Learning in the Wild | ngram | metadata |  |
| 492 | 2612.04034 | 2026-12 | Sequential Stopping Rules for LLM Reasoning | long | metadata |  |
| 493 | 2612.04126 | 2026-12 | Standing on the Shoulders of Giants: Bug-Aware Automated GUI Testing via Retrieval Augmentation | ngram | metadata |  |
| 494 | 2612.04275 | 2026-12 | Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization | quant | metadata |  |
| 495 | 2612.04359 | 2026-12 | WAMderer: Spatially Grounded World-Action Model for Coherent Traversals | pos | metadata |  |
| 496 | 2612.04850 | 2026-12 | CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization | quant | metadata |  |
| 497 | 2612.04873 | 2026-12 | Qure-VL: Long-Tail Automated Radiology Report Generation | data | metadata |  |
| 498 | 2612.04978 | 2026-12 | Agent Memory Scaling Laws for Verified Trainium Kernel Generation | data | metadata |  |
| 499 | 2612.04985 | 2026-12 | A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application a | quant | metadata |  |
| 500 | 2612.05083 | 2026-12 | Turing Equivalence and Characterizing P with Chain of Continuous Thought Softmax Transformers | pos | metadata |  |
| 501 | 2612.05085 | 2026-12 | WSDD11: A Comprehensive Benchmark Dataset and Baseline for Wheat Disease Recognition | pos | metadata |  |
| 502 | 2612.05132 | 2026-12 | Training-Free Improvement with Translation-Instruction Soft-Token Injection for Indonesian Retrieval Augmented | ngram | metadata |  |
| 503 | 2612.05239 | 2026-12 | Belay That Token: Free Spatial Priors for Semi-Supervised Hierarchical Multi-Label Classification | byte | metadata |  |
| 504 | 2612.05714 | 2026-12 | Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls | quant | metadata |  |
| 505 | 2612.05921 | 2026-12 | XPool: A Zero-Redundancy, Near-Zero-Overhead Multi-Tier KV Pool for Sparse-Attention LLM Serving | attn | metadata |  |
| 506 | 2612.05940 | 2026-12 | MosaicAttention: Dual-Pooled Sparse Attention for Accelerating Multi-View 3D Geometry Transformers | attn | metadata |  |
| 507 | 2612.06203 | 2026-12 | Cost-Effective Maintenance of Requirements-Test Alignment via Quantized LLMs | quant | metadata |  |
| 508 | 2612.06227 | 2026-12 | HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding | speed | metadata |  |
| 509 | 2612.06276 | 2026-12 | Not Every Token Deserves Softmax | attn | metadata |  |
| 510 | 2612.06513 | 2026-12 | Small-Scale Magnetic Flux Ropes Near Earth with Hybrid Simulations: 2. Magnetospheric Impact | pos | metadata |  |
| 511 | 2612.06572 | 2026-12 | Pair-Decoupled Rotary Position Embeddings: Resolving Cross-Image Phase Collisions and 2D Collapse in Vision-La | pos | metadata |  |
| 512 | 2612.06673 | 2026-12 | Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization | quant | metadata |  |
| 513 | 2612.06770 | 2026-12 | AffineUp: Rethinking Feature Upsampling through Supervision and Representation | pos | metadata |  |
| 514 | 2612.06791 | 2026-12 | DeltaFlow: Extending Systolic Arrays from GEMM to Gated DeltaNet Attention | long | metadata |  |
| 515 | 2612.06913 | 2026-12 | Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention | attn | metadata |  |
| 516 | 2612.07240 | 2026-12 | GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs | quant | metadata |  |
| 517 | 2612.07324 | 2026-12 | From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation | ngram | metadata |  |
| 518 | 2612.07395 | 2026-12 | MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale | attn,long | metadata |  |
| 519 | 2612.07467 | 2026-12 | Lean-Blockchain Agentic Coding: Certifying Existing Python in Lean 4 | data | metadata |  |
| 520 | 2612.07603 | 2026-12 | Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving | attn,quant | metadata |  |
| 521 | 2612.07618 | 2026-12 | Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text | pos | metadata |  |
| 522 | 2612.07885 | 2026-12 | No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents | attn | metadata |  |
| 523 | 2612.08211 | 2026-12 | SPIRIT: Speed-Driven Online Adaptation for Self-Speculative Decoding | speed | metadata |  |
| 524 | 2612.08302 | 2026-12 | Towards Certified Robustness of Feature-Engineered Malware Detectors via Randomized Smoothing | byte | metadata |  |
| 525 | 2612.08388 | 2026-12 | Muon can fail silently on small blocks | attn | metadata |  |
| 526 | 2612.08392 | 2026-12 | Count what repeats, spell what is rare: memories filled by counting mostly recall seen text | ngram | metadata |  |
| 527 | 2612.08436 | 2026-12 | Online Penalty Parameter Adaptation for ADMM: From Convex Theory to Nonconvex AI Workloads | quant | metadata |  |
| 528 | 2612.08457 | 2026-12 | SPECTOR: Spectral Tree Operator Realization for Time-Series Priors | long | metadata |  |
| 529 | 2612.08469 | 2026-12 | LongShot: Query-Aware Embedding Spaces for Long-Tailed Image Search in Multimodal Retrieval-Augmented Generati | ngram | metadata |  |
| 530 | 2612.08480 | 2026-12 | SN-Bridge: Stabilizing Off-Policy LLM Reinforcement Learning via Joint Self-Normalization | quant | metadata |  |
| 531 | 2612.08622 | 2026-12 | DAPC: Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference | long | metadata |  |
| 532 | 2612.08694 | 2026-12 | FRESH: Keeping Residual Caches Fresh to Track Full Attention in Sparse Diffusion Transformers | attn | metadata |  |
| 533 | 2612.08728 | 2026-12 | Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention | attn | metadata |  |
| 534 | 2612.08952 | 2026-12 | GlanceAttn: Glance-Compensated Sparse Attention for Video Diffusion | attn | metadata |  |
| 535 | 2612.08990 | 2026-12 | NucEngram: Conditional n-gram Memory for DNA Language Models | ngram,data | metadata |  |
| 536 | 2612.09014 | 2026-12 | SARA: Spatially-Aware Relation Alignment with Dynamic Scope Control for Retrieval-Augmented Medical Vision-Lan | ngram | metadata |  |
| 537 | 2612.09048 | 2026-12 | Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs | attn | metadata |  |
| 538 | 2612.09079 | 2026-12 | LLMGD: Compressing LLMs with Layerwise Geodesic Distances | quant | metadata |  |
| 539 | 2612.09088 | 2026-12 | Fair Image Classifiers Under Unknown Distribution Shifts | distill | metadata |  |
| 540 | 2612.09221 | 2026-12 | TASC: Sparse Attention for Video Diffusion with User-Specified Speedup Targets | attn | metadata |  |
| 541 | 2612.09280 | 2026-12 | Tastiera: A Hybrid Lexicon and Language-Model Approach to Diacritic Restoration, Spelling Correction and Word  | ngram | metadata |  |
| 542 | 2612.09298 | 2026-12 | Once Generated, Many Times Served: Characterizing and Exploiting Content Recycling in Deep Research Agent Infe | speed | metadata |  |
| 543 | 2612.09422 | 2026-12 | EduRAG: A Retrieval-Augmented Chatbot for Open Educational Resource Discovery | ngram | metadata |  |
| 544 | 2612.09512 | 2026-12 | SPoC: Training-Free Selective Positional Control for High-Resolution Remote-Sensing Diffusion | pos | metadata |  |
| 545 | 2612.09539 | 2026-12 | BRIM: Beyond Reference for Identity-Preserving Makeup Synthesis | data | metadata |  |
| 546 | 2612.09566 | 2026-12 | EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding | speed | metadata |  |
| 547 | 2612.09588 | 2026-12 | MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving | attn | metadata |  |
| 548 | 2612.09634 | 2026-12 | Depth Hybrid Attention | long | metadata |  |
| 549 | 2612.09666 | 2026-12 | Gradient Eligibility Is Not Learning Utility: Hidden Curricula in Vision-Language RL | data | metadata |  |
| 550 | 2612.09748 | 2026-12 | ViPFixer: View-Aware Video Diffusion with Anchored Photographic Memory for Repairing 3D Gaussian Splatting Ren | pos | metadata |  |
| 551 | 2612.09773 | 2026-12 | Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds | quant | metadata |  |
| 552 | 2612.09934 | 2026-12 | MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment | attn,speed | metadata |  |
| 553 | 2612.09976 | 2026-12 | Depth as a Unified Knob: Hidden-State Rotation Co-Governs Reasoning and Safety in Loop LMs | ssm | metadata |  |
| 554 | 2612.09983 | 2026-12 | Averages Hide Needles: Tilted Chunk Summaries with Exact Outliers for Long-Context Attention | attn | metadata |  |
| 555 | 2612.10040 | 2026-12 | MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays | data | metadata |  |
| 556 | 2612.10082 | 2026-12 | RePDepth: Redesigning Lightweight Monocular Depth Estimation Beyond Straightforward Scaling | speed | metadata |  |
| 557 | 2612.10086 | 2026-12 | Sample-Efficient Self-Training and Self-Play for Large Language Models | data | metadata |  |
| 558 | 2612.10092 | 2026-12 | Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling | attn | metadata |  |
| 559 | 2612.10139 | 2026-12 | Which Tool Writes the Bytes? Measuring How AI Agents Produce PDF Documents | byte | metadata |  |
| 560 | 2612.10177 | 2026-12 | SealWM: Structured Visual World Model for Reinforcement Learning | ssm | metadata |  |
| 561 | 2612.10185 | 2026-12 | Compressed Yet More Agreeable? Evaluating and Understanding Impact of Quantization on Sycophancy in Large Lang | quant | metadata |  |
| 562 | 2612.10204 | 2026-12 | A Scaling Law for Injected Knowledge over Occurrence Frequency, Model Size, and Token Budget | small | metadata |  |
| 563 | 2612.10261 | 2026-12 | Every Token Counts: Mass-Preserving Visual Token Compression for Video LLMs | quant | metadata |  |
| 564 | 2612.10291 | 2026-12 | AI Token Economics: A Cross-Layer Cost Model for LLM Inference on GPU, Optical, and CXL Memory Infrastructure | quant | metadata |  |
| 565 | 2612.10375 | 2026-12 | EvECam: Joint Frame Synthesis and Exposure Fusion with Events and Video Diffusion | pos | metadata |  |
| 566 | 2612.10478 | 2026-12 | PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation | ngram | metadata |  |
| 567 | 2612.10504 | 2026-12 | Revealing Object Localization Mechanisms via Implicit Coordinates and Scale in LVLMs | pos | metadata |  |
| 568 | 2612.10513 | 2026-12 | LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models | speed | metadata |  |
| 569 | 2612.10526 | 2026-12 | Preferential dynamic modeling with forward-backward smoothing | ssm | metadata |  |
| 570 | 2612.10628 | 2026-12 | StudentProbe: What Survives Distillation in Training-Free Video Diffusion Acceleration | attn | metadata |  |
| 571 | 2612.10638 | 2026-12 | Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning | ngram,distill | metadata |  |
| 572 | 2612.10685 | 2026-12 | Extracting Parameters from Deep Transformers | pos | metadata |  |
| 573 | 2612.10718 | 2026-12 | HyProt: A Long-Context Hybrid Attention-SSM Protein Language Model and a Matched Comparison with Transformers | ssm,long | metadata |  |
| 574 | 2612.10750 | 2026-12 | P2Lane: Perspective-Guided Adaptive Polar Modeling for Monocular 3D Lane Detection | pos | metadata |  |
| 575 | 2612.10955 | 2026-12 | CrossReplay: Prefix Caching Across Hybrid Language Models | ssm | metadata |  |
| 576 | 2612.10981 | 2026-12 | Auditing and Extending Constant-Memory Hybrid Reasoning Models: Theory, Intervention-Based Diagnostics, and Tr | speed | metadata |  |
| 577 | 2612.11247 | 2026-12 | Complete Basis Canonicalization of Laplacian Eigenspaces with Moment n-Tuples | pos | metadata |  |
| 578 | 2612.11251 | 2026-12 | Cross-Token Linear Adapter Modules for Efficient Text-to-Image Finetuning of Diffusion Transformers | attn | metadata |  |
| 579 | 2612.11291 | 2026-12 | Input-Output Identification of Rhythmic Hybrid Dynamical Systems via Discrete-Time Harmonic Transfer Functions | ssm | metadata |  |
| 580 | 2612.11389 | 2026-12 | Just Point Transformers | pos | metadata |  |
| 581 | 2612.11484 | 2026-12 | MiniMax-M4: Scaling Model Intelligence Under Compute Constraints | attn,speed | metadata |  |
| 582 | 2612.11526 | 2026-12 | Co-RAG: Cognitive-Distortion-Aware Retrieval-Augmented Generation for Emotional Support | ngram | metadata |  |
| 583 | 2612.11575 | 2026-12 | SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors | speed | metadata |  |
| 584 | 2612.11602 | 2026-12 | MIRAGE: Unlocking Proactive Video Understanding from Image Streams | long | metadata |  |
| 585 | 2612.11674 | 2026-12 | Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill | attn | metadata |  |
| 586 | 2612.11688 | 2026-12 | Credit Without Context: Rethinking Execution Accuracy in Retrieval-Augmented Text-to-SQL | ngram | metadata |  |
| 587 | 2612.11856 | 2026-12 | Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Opt | data | metadata |  |
| 588 | 2612.11878 | 2026-12 | PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks | quant | metadata |  |
| 589 | 2612.12167 | 2026-12 | Bicameral: Memory-Efficient Transformer via Latent Tensor Rematerialization | quant | metadata |  |
| 590 | 2612.12326 | 2026-12 | Preserved Solar Flux-Rope Cores in Magnetic Clouds: Identification and Winding-Density Signatures | pos | metadata |  |
| 591 | 2612.12344 | 2026-12 | StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation | attn | metadata |  |
| 592 | 2612.12385 | 2026-12 | LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models | ssm,distill | metadata |  |
| 593 | 2612.12433 | 2026-12 | Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers | pos | metadata |  |
| 594 | 2612.12439 | 2026-12 | GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents | quant | metadata |  |
| 595 | 2612.12464 | 2026-12 | A Fix Is a Specification: Synthesizing Vulnerability Detection Rules with Provable Alert Bounds | ssm | metadata |  |
| 596 | 2612.12477 | 2026-12 | DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection | ssm | metadata |  |
| 597 | 2612.12664 | 2026-12 | Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese | ngram | metadata |  |
| 598 | 2612.12722 | 2026-12 | A Tile-Based Sparse Grouped-Query Attention Accelerator for Long-Context LLMs | attn,long | metadata |  |
| 599 | 2612.12740 | 2026-12 | FineDent: Findings-Centric Dental Vision-Language Representations through Joint Understanding and Generation | data | metadata |  |
| 600 | 2612.12791 | 2026-12 | NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Diseas | ngram | metadata |  |
| 601 | 2612.12889 | 2026-12 | Depth Is Not Enough: Compositional Generalization in Looped Transformers | pos | metadata |  |
| 602 | 2612.12939 | 2026-12 | Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention | attn | metadata |  |
| 603 | 2612.12952 | 2026-12 | Explainable Hallucination Detection for Critical Token Identification Based on Log-probs | ssm | metadata |  |
| 604 | 2612.12960 | 2026-12 | Architecture-aware Kimi Delta Attention Inference on AMX CPUs | attn | metadata |  |
| 605 | 2612.13092 | 2026-12 | Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M | pos | metadata |  |
| 606 | 2612.13310 | 2026-12 | Chemical Knowledge Distilled from Language Models Improves Environmental Biodegradability Prediction of Small  | distill | metadata |  |
| 607 | 2612.13358 | 2026-12 | Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3 | attn | metadata |  |
| 608 | 2612.13364 | 2026-12 | Retrieval-Augmented Activation Steering for Fine-Grained Molecule Editing | ngram | metadata |  |
| 609 | 2612.13432 | 2026-12 | From theoretical to practical identifiability in autoregressive state-space models | ssm | metadata |  |
| 610 | 2612.13455 | 2026-12 | ALiBi-Bench: Activity-Linked Inter-location Benchmark for Compositional Geo-Temporal Grounding in Urban Scenes | pos | metadata |  |
| 611 | 2612.13492 | 2026-12 | MobileMambaV2: Scaling Multi-Receptive Visual Mamba Networks | ssm | metadata |  |
| 612 | 2612.13531 | 2026-12 | The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse | pos | metadata |  |
| 613 | 2612.13613 | 2026-12 | VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms | speed | metadata |  |
| 614 | 2612.13625 | 2026-12 | FOVIS: FOveated VISion for Ultra-High-Resolution Remote Sensing Reasoning | speed | metadata |  |
| 615 | 2612.13790 | 2026-12 | BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores | long | metadata |  |
| 616 | 2612.13901 | 2026-12 | ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum | speed | metadata |  |
| 617 | 2612.13933 | 2026-12 | Scalable Rollout Generation for Generative Driving Simulators | speed | metadata |  |
| 618 | 2612.13965 | 2026-12 | Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-A | ngram | metadata |  |
| 619 | 2612.13987 | 2026-12 | Learning to Route with Fuzzy Radial Sets for Text-Guided Segmentation | attn | metadata |  |
| 620 | 2612.14019 | 2026-12 | KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression | byte | metadata |  |
| 621 | 2612.14177 | 2026-12 | Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell | attn | metadata |  |
| 622 | 2612.14224 | 2026-12 | Is Bias-Free Architecture Really Free? | attn,pos,quant | metadata |  |
| 623 | 2612.14231 | 2026-12 | QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation | attn | metadata |  |
| 624 | 2612.14279 | 2026-12 | AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference | long | metadata |  |
| 625 | 2612.14382 | 2026-12 | GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Em | ngram | metadata |  |
| 626 | 2612.14418 | 2026-12 | RAM-i-DEQ: Physics-Informed Warm-Starting of Deep Equilibrium Models for Accelerated MRI Reconstruction | arch | metadata |  |
| 627 | 2612.14420 | 2026-12 | HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV | speed | metadata |  |
| 628 | 2612.14422 | 2026-12 | Rhapsody: Efficient LLM Decoding at Scale via GPU-CSD Orchestration | attn,long | metadata |  |
| 629 | 2612.14543 | 2026-12 | Jumpin' Jack Flash: Enabling Long-context Decoding at Scale with ASU | attn,long | metadata |  |
| 630 | 2612.14568 | 2026-12 | Mono4D: Lifting Single-Image 3D Gaussian Reconstruction to Coherent 4D Scenes from Monocular Videos | speed | metadata |  |
| 631 | 2612.14597 | 2026-12 | Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation | ngram | metadata |  |
| 632 | 2612.14598 | 2026-12 | VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents | speed,pos | metadata |  |
| 633 | 2612.14706 | 2026-12 | Data-Driven Predictive Control for Autonomous Driving | ssm | metadata |  |
| 634 | 2612.14712 | 2026-12 | Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model | ssm | metadata |  |
| 635 | 2612.14777 | 2026-12 | Object Anchor:Scaling Instance-Centric Generative Video Rendering | pos | metadata |  |
| 636 | 2612.14817 | 2026-12 | SRNLJSCC: Adaptive Deep Joint Source-Channel Coding with Self-Referential Nested Learning | ssm | metadata |  |
| 637 | 2612.14857 | 2026-12 | Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk  | ngram | metadata |  |
| 638 | 2612.14895 | 2026-12 | BeamMamba: Multi-Scale State Space Modeling for Efficient Wi-Fi Beamforming Feedback Classification | ssm | metadata |  |
| 639 | 2612.15005 | 2026-12 | LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models | ssm,speed | metadata |  |
| 640 | 2612.15035 | 2026-12 | Fine-Grained Wind Turbine Reliability Analytics and a Quantitative FMEA Foundation Enabled by Corroborating Se | ssm | metadata |  |
| 641 | 2612.15038 | 2026-12 | ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG | pos | metadata |  |
| 642 | 2612.15153 | 2026-12 | RFspkSSM: Spiking State Space Models for Efficient Radar Target Recognition | ssm | metadata |  |
| 643 | 2612.15158 | 2026-12 | RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing | pos | metadata |  |
| 644 | 2612.15197 | 2026-12 | UnifiedSparse: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving | attn | metadata |  |
| 645 | 2612.15303 | 2026-12 | Can a Language Model Lose Its Global Workspace Without Changing Its Behavior? | quant | metadata |  |
| 646 | 2612.15310 | 2026-12 | Activation Steering and the Dynamics of Language Model Sampling | pos | metadata |  |
| 647 | 2612.15311 | 2026-12 | Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for Recurrent Language Models | ssm | metadata |  |
| 648 | 2612.15338 | 2026-12 | C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis | data | metadata |  |
| 649 | 2612.15364 | 2026-12 | DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation | ngram | metadata |  |
| 650 | 2612.15379 | 2026-12 | FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs | quant | metadata |  |
| 651 | 2612.15467 | 2026-12 | MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design | ssm | metadata |  |
| 652 | 2612.15728 | 2026-12 | SparseHBF: Efficient KV Management for Native Sparse Attention on High-Bandwidth Flash | attn,long | metadata |  |
| 653 | 2612.15731 | 2026-12 | HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference | attn,long | metadata |  |
| 654 | 2612.15798 | 2026-12 | Beyond the Homogeneity Wall: A System-Level Perspective on Emerging Accelerators for Heterogeneous Agent Servi | speed | metadata |  |
| 655 | 2612.15803 | 2026-12 | vCheck: Formally Verified Checkpointing for LLM Training | byte | metadata |  |
| 656 | 2612.15818 | 2026-12 | Healing Unlocks Deep Cross-Layer KV Cache Compression | quant | metadata |  |
| 657 | 2612.15928 | 2026-12 | LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine | quant | metadata |  |
| 658 | 2612.15938 | 2026-12 | Recurrent Vision in Parallel: Spectral Convolutional State Space Models | ssm | metadata |  |
| 659 | 2612.15968 | 2026-12 | MEMO: Memory-Guided Error Momentum for Prompt Optimization in Long-Context Reasoning | long | metadata |  |
| 660 | 2612.16026 | 2026-12 | Stand Alone, Improve Together: Distributed Error-Aware Collaborative Inference for Edge Large Language Models | quant | metadata |  |
| 661 | 2612.16054 | 2026-12 | A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Sy | ngram | metadata |  |
| 662 | 2612.16055 | 2026-12 | CanonSparse: Replaying Sparse Computation Patterns for Efficient Long-Context Reinforcement Learning | attn,long | metadata |  |
| 663 | 2612.16070 | 2026-12 | FedVLA: Resource-Aware Sparse Attention for VLA Inference over Distributed Networks | attn | metadata |  |
| 664 | 2612.16095 | 2026-12 | Teaching Masked Diffusion Language Models to Say Nothing | pos | metadata |  |
| 665 | 2612.16102 | 2026-12 | Don't Waste Tokens: Relaxed Resampling Speculative Decoding (RRSD) for Autoregressive Image Generation | speed | metadata |  |
| 666 | 2612.16121 | 2026-12 | Understanding Neural Network Reparameterization in Geophysical Inversion from an Optimization Perspective | pos | metadata |  |
| 667 | 2612.16158 | 2026-12 | AutoMind-DCAD: Precise Geometric Question Answering on Engineering Drawings with DXF-Native Geometric Understa | data | metadata |  |
| 668 | 2612.16195 | 2026-12 | Differentiable renewal networks for learning interpretable non-Markovian dynamics | ssm | metadata |  |
| 669 | 2612.16213 | 2026-12 | Early Hallucination Detection in Small Language Models via Confidence Trajectories | ssm | metadata |  |
| 670 | 2612.16247 | 2026-12 | BadRoute: Content-Agnostic Backdoor Attacks on Vision-Language Retrieval-Augmented Generation | ngram | metadata |  |
| 671 | 2612.16326 | 2026-12 | Beyond Isolated Speedups: Agentic Co-Optimization for VLM Inference | quant | metadata |  |
| 672 | 2612.16348 | 2026-12 | Auditing Biological Plausibility Claims in Neural Architectures with Structural--Functional Connectomic Assays | ssm | metadata |  |
| 673 | 2612.16349 | 2026-12 | Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion | attn | metadata |  |
| 674 | 2612.16395 | 2026-12 | Thinking is Talking: Looped Transformers Natively Support Latent Communication | ssm | metadata |  |
| 675 | 2612.16417 | 2026-12 | Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Im | ssm | metadata |  |
| 676 | 2612.16462 | 2026-12 | Near-Miss Detection Verification with Retrieval-Augmented Vision Language Models | ngram | metadata |  |
| 677 | 2612.16478 | 2026-12 | Outlier-Preserved Quantization for Speculative Decoding | speed | metadata |  |
| 678 | 2612.16618 | 2026-12 | MAGNET: Accurate and Efficient Multi-Hop Question Answering via Evidence-Conditioned State Tracking | long | metadata |  |
| 679 | 2612.16626 | 2026-12 | Relaxation of the electron excitation energy in a quantum well in a tilted quantizing magnetic field | quant | metadata |  |
| 680 | 2612.16864 | 2026-12 | Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention | attn | metadata |  |
| 681 | 2612.16914 | 2026-12 | StackEvolve: How Much Faster Can AI Make State-of-the-Art LLM Systems? | speed | metadata |  |
| 682 | 2612.16925 | 2026-12 | Accessible History, Execution Strategy, and Training Energy of Recurrent Attention | ssm | metadata |  |
| 683 | 2612.16999 | 2026-12 | Unlocking 3D in Video DiTs: Camera Adapters with SfM Supervision | pos | metadata |  |
| 684 | 2612.17109 | 2026-12 | Coling-UniA at GermEval 2025 Shared Task on Candy Speech Detection: Retrieval Augmented Generation for Identif | ngram | metadata |  |
| 685 | 2612.17140 | 2026-12 | Gabor transform on the two-sphere: covariant positive quantization and optimal windows | quant | metadata |  |
| 686 | 2612.17562 | 2026-12 | Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement | attn | metadata |  |
| 687 | 2612.17664 | 2026-12 | Configuring Project-then-Quantize Embedding Compression: An Exact Distortion-Rate Law and Recall Prediction | quant | metadata |  |
| 688 | 2612.17671 | 2026-12 | Benchmarking Neural Architectures and Conditioning Strategies for Virtual Analog Modeling of Guitar Overdrive  | ssm | metadata |  |
| 689 | 2612.17676 | 2026-12 | Fix the Code, Tune the Gain: A Gain--Shape Family for Embedding Quantization | quant | metadata |  |
| 690 | 2612.17704 | 2026-12 | Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning | ssm | metadata |  |
| 691 | 2612.17739 | 2026-12 | Reducing Verification and Drafting Costs in Lossless Speculative Decoding | speed | metadata |  |
| 692 | 2612.17838 | 2026-12 | Robust Multi-Exposure HDR Reconstruction via Hierarchical Bracket Synthesis and Feature Adaptation | attn | metadata |  |
| 693 | 2612.17856 | 2026-12 | Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Expert | attn | metadata |  |
| 694 | 2612.17862 | 2026-12 | Where Does 4-Bit Quantization Break the Safety of Vision-Language Models? | quant | metadata |  |
| 695 | 2612.17884 | 2026-12 | NIQIA: A General Non-Intrusive Framework for Speech Quality and Intelligibility Assessment | pos | metadata |  |
| 696 | 2612.17917 | 2026-12 | QuantEL: Quantization-Informed Activation Editing Localization for Hallucination Mitigation in Quantized LLMs | quant | metadata |  |
| 697 | 2612.17946 | 2026-12 | Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Posi | ssm | metadata |  |
| 698 | 2612.18073 | 2026-12 | PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding | speed | metadata |  |
| 699 | 2612.18091 | 2026-12 | Code$\times$KT: A Unified Framework for Programming Knowledge Tracing by Bridging Code Semantics and Collabora | pos | metadata |  |
| 700 | 2612.18111 | 2026-12 | Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids | attn,ssm,pos | metadata |  |
| 701 | 2612.18196 | 2026-12 | EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning | speed | metadata |  |
| 702 | 2612.18252 | 2026-12 | DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models | quant | metadata |  |
| 703 | 2612.18308 | 2026-12 | FlowMamba: Efficient and High-Fidelity Packet Attribute Generation for Network Flow Synthesis | ssm | metadata |  |
| 704 | 2612.18434 | 2026-12 | Surface-Anchored Correspondence Injection for Video Reshooting | pos | metadata |  |
| 705 | 2612.18502 | 2026-12 | Scale-Weighted Lloyd-Max Activation Codebooks for Low-Bit LLM Quantization | quant | metadata |  |
| 706 | 2612.18591 | 2026-12 | Bias in Quantized MLLMs: Abstention Shifts and Output Instability | quant | metadata |  |
| 707 | 2612.18604 | 2026-12 | How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding | speed | metadata |  |
| 708 | 2612.18626 | 2026-12 | Cypher2Text: Schema-Guided Generation with Structural Encoding and Large Language Models | pos | metadata |  |
| 709 | 2612.18699 | 2026-12 | Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Langu | quant | metadata |  |
| 710 | 2612.19022 | 2026-12 | PolyCoSci: A Recurrent Agent Harness for Polymer Discovery with Molecular Dynamics | ssm | metadata |  |
| 711 | 2612.19110 | 2026-12 | Skip-RoPE: understanding long-range genomic interactions using skip-wise training | pos | metadata |  |
| 712 | 2612.19204 | 2026-12 | LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models | speed | metadata |  |
| 713 | 2612.19228 | 2026-12 | Sphota-240M Technical Report: Meaning-First Language Modelling at Sub-Billion Scale | long,data | metadata |  |
| 714 | 2612.19368 | 2026-12 | ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization | quant | metadata |  |
| 715 | 2612.19412 | 2026-12 | Consolidating Specialized Drafters for Multi-Domain Speculative Decoding | speed | metadata |  |
| 716 | 2612.19421 | 2026-12 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models | speed,ssm | metadata |  |
| 717 | 2612.19518 | 2026-12 | PoFormer: Recurrent Pointer Addressing for Length Generalization | pos | metadata |  |
| 718 | 2612.19633 | 2026-12 | Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in LLM Weight-Space Editi | ssm | metadata |  |
| 719 | 2612.19655 | 2026-12 | BENI Parkour: Depth-Based Obstacle Crossing for a Wheel-Legged Robot | ssm,data | metadata |  |
| 720 | 2612.19683 | 2026-12 | CapKV: Caption-Indexed Sparse Visual KV Memory for Streaming Video Understanding | pos | metadata |  |
| 721 | 2612.19690 | 2026-12 | Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models | attn | metadata |  |
| 722 | 2612.19702 | 2026-12 | CKKStream: Memory-Efficient Fully Homomorphic LLM Inference via Quantized Plaintext Streaming | quant | metadata |  |
| 723 | 2612.19709 | 2026-12 | Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV | quant,pos | metadata |  |
| 724 | 2612.19715 | 2026-12 | EASE: Guiding Vision-Language-Action Model Quantization with Execution-Aware Sensitivity | quant | metadata |  |
| 725 | 2612.19754 | 2026-12 | When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybr | speed | metadata |  |
| 726 | 2612.19820 | 2026-12 | SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs | speed | metadata |  |
| 727 | 2612.19850 | 2026-12 | SHINE: Uncertainty-Aware Specular Reflection Removal in Endoscopic Imaging with Cascaded State-Space Models | ssm | metadata |  |
| 728 | 2612.19852 | 2026-12 | DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention | attn | metadata |  |
| 729 | 2612.19859 | 2026-12 | BASIL: Breaking the Autoregressive Bandwidth Limit with Co-Designed Speculative Inference on Edge FPGAs | speed | metadata |  |
| 730 | 2612.20047 | 2026-12 | MonoS6VO: Efficient Mamba-Based Monocular Visual Odometry for Forest Environments | ssm | metadata |  |
| 731 | 2612.20068 | 2026-12 | ReMemGeo: Recurrent Memory of Geometry for UAV Navigation | ssm | metadata |  |
| 732 | 2612.20089 | 2026-12 | Visual Reasoning in Foundation Models: A Unified Decision-Theoretic Framework, Empirical Analysis, and Researc | speed | metadata |  |
| 733 | 2612.20186 | 2026-12 | One Learning Rate, Many Positional Steps: Position-Aware RoPE Preconditioning | pos | metadata |  |
| 734 | 2612.20204 | 2026-12 | Fixing the Errors That Flip Answers: Output-Weighted Low-Rank Correction for Quantized Vision-Language Models | quant | metadata |  |
| 735 | 2612.20298 | 2026-12 | Processing EAGLE-I outage data to extract resilience events and metrics | speed | metadata |  |
| 736 | 2612.20316 | 2026-12 | ReCoIL: Recognition-Control Inertia in Looped Language Models | ngram | metadata |  |
| 737 | 2612.20328 | 2026-12 | Transformers Learn to Optimize In-Context Harnesses | attn | metadata |  |
| 738 | 2612.20444 | 2026-12 | Computation-In-Transit with Programmable Integrated Photonics | quant | metadata |  |
| 739 | 2612.20456 | 2026-12 | AttestMoE: Adaptive and Efficient Attestation Framework for Mixture-of-Experts LLMs | speed | metadata |  |
| 740 | 2612.20491 | 2026-12 | MORE-MoE: Memory-Optimized Route Expansion for Collaborative MoE Inference at the Edge | attn | metadata |  |
| 741 | 2612.20540 | 2026-12 | Composite fermion theory of quantum-geometry-driven fractional quantization and transition beyond Landau-level | quant | metadata |  |
| 742 | 2612.20546 | 2026-12 | Fisher-Hessian Based Mixed-Format Quantization | quant | metadata |  |
| 743 | 2612.20571 | 2026-12 | AU-MambaFER: Anatomically Grounded Prototypes with Mamba Temporal Modeling for Imbalanced Dynamic Facial Expre | ssm | metadata |  |
| 744 | 2612.20573 | 2026-12 | Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs | ssm | metadata |  |
| 745 | 2612.20623 | 2026-12 | Clocked HRM: A Two-Timescale Hierarchical Reasoning Model | ssm | metadata |  |
| 746 | 2612.20748 | 2026-12 | Digit-Budget Quantization: Cheap Weights for Hardwired Language Models | quant | metadata |  |
| 747 | 2612.20757 | 2026-12 | Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization | data | metadata |  |
| 748 | 2612.20965 | 2026-12 | Curriculum-Aligned Formal Program Specification Using a Locally Fine-Tuned Small Language Model: Benchmark Eva | data | metadata |  |
| 749 | 2612.21200 | 2026-12 | Medusa: Towards Personalizing Tumor-Treating Field Treatments using Flexible Waveguides | speed | metadata |  |
| 750 | 2612.21222 | 2026-12 | Passive, Frequency-Coded Wireless Moisture Sensors Enabled by High-Performance Guided-SAW Resonators | attn | metadata |  |
| 751 | 2612.21306 | 2026-12 | Contrastive Representation Learning and Semantic State Substitution for Improved Out-of-Sample Performance and | attn | metadata |  |
| 752 | 2612.21308 | 2026-12 | LatentJoin: Subspace RoPE-Phase Repair and Spectral Anomaly Governance for Fork-Join KV Reuse in Autonomous Ne | pos | metadata |  |
| 753 | 2612.21316 | 2026-12 | Temporal Evidence Structuring for Long-Video Question Answering | ssm | metadata |  |
| 754 | 2612.21345 | 2026-12 | VLE-Quant: Accurate Quantization of Vision-Language Encoders via Diversity-Aware Calibration and Representatio | quant | metadata |  |
| 755 | 2612.21447 | 2026-12 | Precision Complexity of Algebraic Computation: From Border Rank to Quantization and Dropout | quant | metadata |  |
| 756 | 2612.21462 | 2026-12 | Geometric Constraints on Hamiltonians in Affine Holonomy Group Quantization | quant | metadata |  |
| 757 | 2612.21465 | 2026-12 | Enhancing the performance of quantum Otto engines driven by evolution-pause synthesis | attn | metadata |  |
| 758 | 2612.21489 | 2026-12 | Lease: Certified Reuse of Sparse Attention Routes for Long-Context Decoding | attn | metadata |  |
| 759 | 2612.21506 | 2026-12 | Joint Optimization of Multi-Cell Representation and Flash Channels for Processing-in-Memory | quant | metadata |  |
| 760 | 2612.21541 | 2026-12 | Corporate Bond Valuation with Machine Learning: Model Choice and Investment Performance | attn | metadata |  |
| 761 | 2612.21597 | 2026-12 | Low-Rank Recurrent Spiking Encoder for Implantable Speech Brain-Computer Interfaces | ssm | metadata |  |
| 762 | 2612.21620 | 2026-12 | Can Sparse Attention Prove What It Keeps? Coarse-to-Fine Mass Bounds for Memory-Constrained Long-Context Infer | attn | metadata |  |
| 763 | 2612.21664 | 2026-12 | Fish Audio Realtime1-Mini Technical Report | attn | metadata |  |
| 764 | 2612.21705 | 2026-12 | Functional Evidence Routing for Retrieval-Augmented Open-Vocabulary Segmentation | ngram | metadata |  |
| 765 | 2612.21712 | 2026-12 | Reusing Sparse Attention Routes Across Depth and Position with Hashed Challengers | attn | metadata |  |
| 766 | 2612.21769 | 2026-12 | Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses | quant | metadata |  |
| 767 | 2612.21777 | 2026-12 | Reshaping RoPE Phase of Sink Frames for Consistent Autoregressive Video Generation | pos | metadata |  |
| 768 | 2612.21793 | 2026-12 | Optuna GPSampler: Fast yet High-Performing Gaussian Process-Based Bayesian Optimization | attn | metadata |  |
| 769 | 2612.21809 | 2026-12 | Policy-Conditioned Agentic Teaching: LLMs as Teachers that Improve VLA Performance at the Competence Frontier | attn | metadata |  |
| 770 | 2612.21827 | 2026-12 | Numerical Approaches to Canonical Transformations in the Second-Quantized Representation | quant | metadata |  |
| 771 | 2612.21828 | 2026-12 | Diagonal State Space Models Are Rational Dictionaries: Closed-Form Orthogonalization Removes Kernel-Bank Colla | ssm | metadata |  |
| 772 | 2612.21876 | 2026-12 | WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding | speed | metadata |  |
| 773 | 2612.21969 | 2026-12 | Quantization-Aware Non-Linear Primitives: A Self-Contained RVV ISA Extension for AI Inference | quant | metadata |  |
| 774 | 2612.21992 | 2026-12 | Optimal Performance of Cooperative Energy-Replenishment in Robot Swarms | attn | metadata |  |
| 775 | 2612.22004 | 2026-12 | Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models | quant | metadata |  |
| 776 | 2612.22039 | 2026-12 | When to Remember: Working-Set Scheduling for Agentic RL Rollouts | pos | metadata |  |
| 777 | 2612.22110 | 2026-12 | SEE-Attn: Simple, Effective, and Efficient Attention for MiniMax-H3 Video Generation | attn,speed | metadata |  |
| 778 | 2612.22227 | 2026-12 | GeoPilot: Pretrained Geometry Transformers as Endpoint Predictors for Iterative 3D Reconstruction | pos | metadata |  |
| 779 | 2612.22243 | 2026-12 | Energy quantization identity for n-Laplace equations and refined blow-up analysis for the Trudinger-Moser func | quant | metadata |  |
| 780 | 2612.22271 | 2026-12 | Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving | speed | metadata |  |
| 781 | 2612.22274 | 2026-12 | Tight VC-Dimension Bounds for Delta Linear Attention | attn | metadata |  |
| 782 | 2612.22325 | 2026-12 | CrackConcord: Evidence-Negotiated Semi-Supervised Vision-RWKV for Lightweight Multimodal Crack Segmentation | attn | metadata |  |
| 783 | 2612.22444 | 2026-12 | MambaSplat-4D: Rotation-Invariant 4D Classification of Gaussian Splatting Sequences | ssm | metadata |  |
| 784 | 2612.22496 | 2026-12 | Mamba-TADL: Long-Term Temporal Audio Description Localization | attn | metadata |  |
| 785 | 2612.22620 | 2026-12 | Do AI Learning Modes Improve Learning Outcomes? An Empirical Study in AI Education | ssm | metadata |  |
| 786 | 2612.22625 | 2026-12 | BCA: Bidirectional Causal Attention | attn,long | metadata |  |
| 787 | 2612.22688 | 2026-12 | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading | attn,long,speed | metadata |  |
| 788 | 2612.22714 | 2026-12 | DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving | long | metadata |  |
| 789 | 2612.22737 | 2026-12 | Quantization Law for Magic Angles in Chiral Twisted Bilayer Graphene | quant | metadata |  |
| 790 | 2612.22843 | 2026-12 | Test-Beam Performance of Monolithic PicoAD Sensors Irradiated with Protons up to $1\times10^{16}$ n$_{\rm eq}$ | attn | metadata |  |
| 791 | 2612.23074 | 2026-12 | Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input | quant,ngram | metadata |  |
| 792 | 2612.23086 | 2026-12 | Can a weight editor still identify its target after quantization? | quant | metadata |  |
| 793 | 2612.23087 | 2026-12 | Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression | quant | metadata |  |
| 794 | 2612.23213 | 2026-12 | Few-Shot Design Matters: Understanding the Impact on LLM Performance and Cost - A Case Study on GitHub Issue C | attn | metadata |  |
| 795 | 2612.23239 | 2026-12 | SoloSpec: Turning Any LLM into Its Own Diffusion Drafter | attn | metadata |  |
| 796 | 2612.23267 | 2026-12 | AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System | attn | metadata |  |
| 797 | 2612.23378 | 2026-12 | Understanding LLM Failures in Cyberbullying Detection and Participant-Role Classification | ssm | metadata |  |
| 798 | 2612.23488 | 2026-12 | SPECTER3: Embeddings for Scientific Search and Patent Retrieval | quant | metadata |  |
| 799 | 2612.23549 | 2026-12 | Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF | quant | metadata |  |
| 800 | 2612.23558 | 2026-12 | Bridge-Duplex: Bridging Semantic and Generative Streams for Full-Duplex Speech-to-Speech Dialogue | speed | metadata |  |
| 801 | 2612.23595 | 2026-12 | Residual Geometry as a Diagnostic for Hidden Failure Modes in Fast Language Model Compression | quant | metadata |  |
| 802 | 2612.23653 | 2026-12 | Beyond Voting: Learning Internal Correction from Answer Competition | ssm | metadata |  |
| 803 | 2612.23668 | 2026-12 | Rigid Positional Encoding for Multi-View Transformers | pos | metadata |  |
| 804 | 2612.23679 | 2026-12 | CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention | speed,attn | metadata |  |
| 805 | 2612.23699 | 2026-12 | Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding | speed | metadata |  |
| 806 | 2612.23758 | 2026-12 | Beyond Local Reconstruction: Transition Reconstruction for Quantizing Diffusion Models | quant | metadata |  |
| 807 | 2612.23791 | 2026-12 | SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation | distill | metadata |  |
| 808 | 2612.23802 | 2026-12 | NS-SES: Query-Anchored Sparse Evidence Selection with Null-Sink Anti-Contamination for Multi-Turn Jailbreak Gu | long | metadata |  |
| 809 | 2612.23828 | 2026-12 | Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation | distill | metadata |  |
| 810 | 2612.23864 | 2026-12 | Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning | quant | metadata |  |
| 811 | 2612.23875 | 2026-12 | High-performance computing of atomic nuclei with NuLattice | attn | metadata |  |
| 812 | 2612.23876 | 2026-12 | Graph-Looped Transformer | ssm | metadata |  |
| 813 | 2612.23878 | 2026-12 | Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling | distill | metadata |  |
| 814 | 2612.23894 | 2026-12 | SIFT-VLA: Attention-Map-Free Relevance-Diversity Pruning for FlashAttention-Compatible Vision-Language-Action  | attn | metadata |  |
| 815 | 2612.23896 | 2026-12 | Rebase, Don't Re-Anchor: Exact Route Reuse for Long-Context Decoding without Full Rescoring | attn | metadata |  |
| 816 | 2612.23910 | 2026-12 | Certify with Cheap Keys, Attend with Exact Ones: Shadow-Key Mass Certificates for Sparse Attention | attn | metadata |  |
| 817 | 2612.23918 | 2026-12 | SpeCo: Unifying Draft Model Training for Speculative Decoding | speed | metadata |  |
| 818 | 2612.23920 | 2026-12 | Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models | ssm | metadata |  |
| 819 | 2612.23924 | 2026-12 | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding | speed | metadata |  |
| 820 | 2612.23927 | 2026-12 | Facet: Query-Anchored Tangent Summaries of Skipped Chunks for Long-Context Attention | attn | metadata |  |
| 821 | 2612.23940 | 2026-12 | Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing | attn,speed | metadata |  |
| 822 | 2612.23953 | 2026-12 | Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream | attn | metadata |  |
| 823 | 2612.23966 | 2026-12 | Where Does More Computation Help? Investigating Spatial Heterogeneity in Geospatial Forecasting with Looped Tr | ssm | metadata |  |
| 824 | 2612.24012 | 2026-12 | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters | speed | metadata |  |
| 825 | 2612.24036 | 2026-12 | Optimal Operation Strategy III: Transient Performance for the Optimal Cost | attn | metadata |  |
| 826 | 2612.24052 | 2026-12 | Quantization of electric charge and electrostrong interaction | quant | metadata |  |
| 827 | 2612.24078 | 2026-12 | Entanglement Distillation via Hybrid Coherent Control of Paths and Causal Order | distill | metadata |  |
| 828 | 2612.24148 | 2026-12 | Inefficiency and Redistribution in a Partial-Information Relative-Performance Portfolio Game | attn | metadata |  |
| 829 | 2612.24159 | 2026-12 | The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in  | quant | metadata |  |
| 830 | 2612.24270 | 2026-12 | Deep State Space Model Predictive Control for Quadrotor Trajectory Tracking | ssm | metadata |  |
| 831 | 2612.24277 | 2026-12 | Performance Estimation Reveals Worst-Case Limitations of Finite-Horizon LQR | attn | metadata |  |
| 832 | 2612.24291 | 2026-12 | ConciseQuant: Suppressing Redundant Reflection in Post-Training Quantization for Reasoning Models | quant | metadata |  |
| 833 | 2612.24319 | 2026-12 | From Prediction to Discovery: Learning Climate Teleconnections with Graph-Guided State Space Models | ssm | metadata |  |
| 834 | 2612.24323 | 2026-12 | Generalised Autoregressive Gamma Processes | ssm | metadata |  |
| 835 | 2612.24349 | 2026-12 | Performance of a monolithic stitched sensor with timing: the ALICE ITS3 MOST | attn | metadata |  |
| 836 | 2612.24351 | 2026-12 | From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Dis | distill | metadata |  |
| 837 | 2612.24385 | 2026-12 | SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning | quant | metadata |  |
| 838 | 2612.24441 | 2026-12 | EgoAhead: Egocentric Human Motion Understanding with Joint Video-Motion Prediction | speed | metadata |  |
| 839 | 2612.24448 | 2026-12 | Beyond the Diagram: Probing VLMs on Bangla Geometry | data | metadata |  |
| 840 | 2612.24451 | 2026-12 | A Multi-Node Performance Evaluation of Shared Edge AI Inference | attn | metadata |  |
| 841 | 2612.24527 | 2026-12 | All Distillable States are Multi-Copy Bell Nonlocal | distill | metadata |  |
| 842 | 2612.24553 | 2026-12 | Distillation-Based CTDE for Collaborative Transportation of Unknown Objects Across Team Sizes with Local Colli | distill | metadata |  |
| 843 | 2612.24572 | 2026-12 | IwaPE: Symplectic Positional Encoding via the Iwasawa Decomposition | pos | metadata |  |
| 844 | 2612.24603 | 2026-12 | EvoDRL: Evolve, Distill, and Reinforce -- From Self-Evolving LLM Portfolios to Compact Students under Sparse F | distill | metadata |  |
| 845 | 2612.24630 | 2026-12 | Agentic visual retrieval-augmented generation for evidence-grounded land-use characterization | ngram | metadata |  |
| 846 | 2612.24808 | 2026-12 | TOPSPIN: A Domain-Specific Choreographic Language for Performance Analysis of Distributed Systems | attn | metadata |  |
| 847 | 2612.24951 | 2026-12 | Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective | ssm,pos | metadata |  |
| 848 | 2612.25102 | 2026-12 | Two-way assisted quantum and secret-key capacities from bipartite state distillation | distill | metadata |  |
| 849 | 2612.25117 | 2026-12 | World Model Planning for Autonomous Mobile Energy Storage in Distribution Network Restoration | ssm | metadata |  |
| 850 | 2612.25128 | 2026-12 | Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry | pos | metadata |  |
| 851 | 2612.25270 | 2026-12 | Calibrating Rydberg atom quantum simulator from many-body dynamics using diffusion transformer | pos | metadata |  |
| 852 | 2612.25271 | 2026-12 | Inverse Grounding Under Attack: The Recurrent State of VLMs as a Security Surface | attn,ssm | metadata |  |
| 853 | 2612.25280 | 2026-12 | Zero Entropy Speculative Decoding | speed | metadata |  |
| 854 | 2612.25365 | 2026-12 | Exploring Hardware Support for Ternary LLMs in CPUs | quant | metadata |  |
| 855 | 2612.25461 | 2026-12 | SkipStop: Self-Distilling Whether and How Long to Think without a Verifier | distill | metadata |  |
| 856 | 2612.25579 | 2026-12 | SafeServe: Securing LLM Agents via Introspective Serving | attn,long | metadata |  |
| 857 | 2612.25581 | 2026-12 | Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering | ngram | metadata |  |
| 858 | 2612.25582 | 2026-12 | Performance Analysis of Differential Space-Time Line Code | attn | metadata |  |
| 859 | 2612.25599 | 2026-12 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models | ssm,speed | metadata |  |
| 860 | 2612.25683 | 2026-12 | Stationary non-ideal cylindrical flux ropes: orthogonal decomposition, Maxwell locking and magnetic helicity | pos | metadata |  |
| 861 | 2612.25687 | 2026-12 | Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers | attn,ssm | metadata |  |
| 862 | 2612.25692 | 2026-12 | ECG-CAST: Pretraining an ECG Foundation Model on Machine-Generated Interpretations | ssm | metadata |  |
| 863 | 2612.25731 | 2026-12 | O-MoE: Oblivious Mixture-of-Experts in Confidential LLM Inference | byte | metadata |  |
| 864 | 2612.25732 | 2026-12 | Learned Rotations for Low-Bandwidth Pipeline-Parallel GRPO | quant | metadata |  |
| 865 | 2612.25814 | 2026-12 | CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers | attn | metadata |  |
| 866 | 2612.25816 | 2026-12 | Internalizing the Unspoken: Test-Time Self-Distillation for Implicit Response Control in Speech Language Model | distill | metadata |  |
| 867 | 2612.25854 | 2026-12 | Tensor Restriction and Next-Token Response in Power Law Graph Attention | pos | metadata |  |
| 868 | 2612.25899 | 2026-12 | Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers | pos | metadata |  |
| 869 | 2612.25909 | 2026-12 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding | speed | metadata |  |
| 870 | 2612.25912 | 2026-12 | RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric F | attn,long | metadata |  |
| 871 | 2612.25948 | 2026-12 | Few-Shot Cross-Day Neural Decoding of Attempted Handwriting | ssm | metadata |  |
| 872 | 2612.25956 | 2026-12 | Fast-SAM3Dv2: 3Dfy Anything in Images Faster with High-Fidelity Reconstruction | attn | metadata |  |
| 873 | 2612.25958 | 2026-12 | Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation | attn | metadata |  |
| 874 | 2612.25962 | 2026-12 | TOSS: Test-Time On-Policy Self-Distillation for Continual Self-Improvement | distill | metadata |  |
| 875 | 2612.26034 | 2026-12 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference | speed | metadata |  |
| 876 | 2612.26075 | 2026-12 | Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation | distill | metadata |  |
| 877 | 2612.26076 | 2026-12 | First-principles investigation of exciton binding energies, photovoltaic performance, and band alignment of ni | attn | metadata |  |
| 878 | 2612.26096 | 2026-12 | Better Selection, Worse Recognition? Joint Relative and Absolute Supervision for N-Best ASR Distillation | distill | metadata |  |
| 879 | 2612.26111 | 2026-12 | Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillatio | distill | metadata |  |
| 880 | 2612.26137 | 2026-12 | TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models | pos | metadata |  |
| 881 | 2612.26162 | 2026-12 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding | speed | metadata |  |
| 882 | 2612.26164 | 2026-12 | TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans | ssm | metadata |  |
| 883 | 2612.26169 | 2026-12 | DJSCC-DiVeQ: Differentiable Hard Quantization for Constellation-Constrained Semantic Image Transmission | quant | metadata |  |
| 884 | 2612.26217 | 2026-12 | Adaptive Knot Quantization with Usage-Weighted Error for Efficient Look-Up Table Compression in Image Super-Re | quant | metadata |  |
| 885 | 2612.26285 | 2026-12 | Optimizing RAG Performance through Regime-Dependent Causal Modeling | attn | metadata |  |
| 886 | 2612.26322 | 2026-12 | Distribution Matching for Long-tailed Dataset Distillation | distill | metadata |  |
| 887 | 2612.26335 | 2026-12 | Distillability Implies Many-Copy Bell Nonlocality | distill | metadata |  |
| 888 | 2612.26350 | 2026-12 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models | speed | metadata |  |
| 889 | 2612.26372 | 2026-12 | Online Context Distillation: Learning from a Single Forward Pass | distill | metadata |  |
| 890 | 2612.26384 | 2026-12 | Estimating Operator Fatigue During Manual Assembly with a State-Space Model of Wearable Eye-Tracking Signals | ssm | metadata |  |
| 891 | 2612.26402 | 2026-12 | Quantum HiPPO State-Space Memory via Schrödingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Pi | ssm | metadata |  |
| 892 | 2612.26480 | 2026-12 | HPIC: A High Performance Instruction Cache for RISC-V manycores | attn | metadata |  |
| 893 | 2612.26484 | 2026-12 | CHORD: A State-Space EEG Foundation Model with Low-Rank Cross-Channel Coupling | ssm | metadata |  |
| 894 | 2612.26528 | 2026-12 | SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models | ssm | metadata |  |
| 895 | 2612.26563 | 2026-12 | Sixteen-Point Quantizers of the Standard Gaussian: Symmetric Codes and Certified Bounds | quant | metadata |  |
| 896 | 2612.26590 | 2026-12 | Locking Two-Way Distillable Entanglement and the Secret Key Rate with One Classical Bit | distill | metadata |  |
| 897 | 2612.26601 | 2026-12 | Implicit Neural Tokenizers | long | metadata |  |
| 898 | 2612.26609 | 2026-12 | PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving | attn | metadata |  |
| 899 | 2612.26615 | 2026-12 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving | speed | metadata |  |
| 900 | 2612.26631 | 2026-12 | Panova 1.0: A Foundation Model for Panoramic Image Generation | pos | metadata |  |
| 901 | 2612.26645 | 2026-12 | READit: Rapid and Efficient Attention-based Distillation for Irregularly Sampled Light Curves | attn,distill | metadata |  |
| 902 | 2612.26647 | 2026-12 | Performance Evaluation of VibeCodeHPC with a Supervisor LLM | attn | metadata |  |
| 903 | 2612.26652 | 2026-12 | The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in | quant | metadata |  |
| 904 | 2612.26675 | 2026-12 | Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation | distill | metadata |  |
| 905 | 2612.26712 | 2026-12 | Vibe-Anime: Making 2D Performances Programmable through a Unified Object Model and Synchronized Spatial Comput | attn | metadata |  |
| 906 | 2612.26724 | 2026-12 | Hierarchical Cross-Modal Distillation for Cancer Survival Prediction from Whole Slide Images | distill | metadata |  |
| 907 | 2612.26797 | 2026-12 | Predicting Bivariate Bicycle Code Performance | attn | metadata |  |
| 908 | 2612.26839 | 2026-12 | General-to-Specific Knowledge Transfer: Modality-Aware On-Policy Distillation for Compact RGB-T Vision-Languag | distill | metadata |  |
| 909 | 2612.26854 | 2026-12 | Malicious Thoughts: Compiling Malware into Language Models without Training | quant | metadata |  |
| 910 | 2612.26865 | 2026-12 | Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students | distill | metadata |  |
| 911 | 2612.26885 | 2026-12 | Climbing the Ladder: Quantile-based Curricula for the Distributional Approximation of LLMs under Rare Constrai | data | metadata |  |
| 912 | 2612.26897 | 2026-12 | Cross-validation Inference for Comparing Procedures with Similar Predictive Performance | attn | metadata |  |
| 913 | 2612.26899 | 2026-12 | Fast Block Diffusion Training via Multi-Mask Context Sharing | attn | metadata |  |
| 914 | 2612.26952 | 2026-12 | Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference | quant | metadata |  |
| 915 | 2612.26966 | 2026-12 | Agensh 1.5: Advancing the Cost-Performance Pareto Frontier with Multi-Agent Intelligence | attn | metadata |  |
| 916 | 2612.26988 | 2026-12 | FeatMode: Conditional Distillation of Visual Representations | distill | metadata |  |
| 917 | 2612.26991 | 2026-12 | AquaMamba: Physics-Guided Residual Learning for Underwater Image Enhancement | ssm | metadata |  |
| 918 | 2612.27012 | 2026-12 | Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work | ssm | metadata |  |
| 919 | 2612.27025 | 2026-12 | Integrability and quantization of decorated quiver varieties | quant | metadata |  |
| 920 | 2612.27029 | 2026-12 | Fast Weight External Memory | long | metadata |  |
| 921 | 2612.27041 | 2026-12 | GXSplat: High performance GPU accelerated 3DGS-based X-ray imaging | attn | metadata |  |
| 922 | 2612.27072 | 2026-12 | Towards Performance Evaluation of Object Tracking for Rapid Drone Motion in LWIR | attn | metadata |  |
| 923 | 2612.27074 | 2026-12 | Improved Local Performance Robustness of the XMSE-matching Bayes Estimator over the Empirical Bayes Estimator | attn | metadata |  |
| 924 | 2612.27095 | 2026-12 | Science Performance of the INO Telescope: Results from Commissioning | attn | metadata |  |
| 925 | 2612.27170 | 2026-12 | You Only Denoise Once: $L_1$ Fine-Tuning for One-Step Action Prediction in World Action Models | speed | metadata |  |
| 926 | 2612.27215 | 2026-12 | Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation | distill | metadata |  |
| 927 | 2612.27306 | 2026-12 | Performance Analysis of Multi-RIS-assisted Integrated Sensing and Communication Networks | attn | metadata |  |
| 928 | 2612.27335 | 2026-12 | Model Compression and Inference Acceleration for Large Language Models: A Survey | quant,speed | metadata |  |
| 929 | 2612.27517 | 2026-12 | Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models | pos | metadata |  |
| 930 | 2612.27544 | 2026-12 | Arma: a high-performance BFT ordering service for Chaguar | attn | metadata |  |
| 931 | 2612.27569 | 2026-12 | Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals | quant | metadata |  |
| 932 | 2612.27765 | 2026-12 | Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression | quant | metadata |  |
| 933 | 2612.27785 | 2026-12 | Your Cache Leaves a Trail: Prompt Leakage through CPU-GPU KV-Cache Management | long | metadata |  |
| 934 | 2612.27824 | 2026-12 | PanoViT: Applying Spherical Geometry to Vision Transformers for Efficient 360° Panoramic Understanding | pos | metadata |  |
| 935 | 2612.27861 | 2026-12 | How Far Does the First Post Go? LLM and Human Diagnosis of Performance Problems Reported by FPGA HLS Developer | attn | metadata |  |
| 936 | 2612.27876 | 2026-12 | Unpaired Image Denoising via Iterative Multi-Mask Distillation | speed,distill | metadata |  |
| 937 | 2612.27884 | 2026-12 | NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents | speed | metadata |  |
| 938 | 2612.27896 | 2026-12 | NOMUS-preview, A Neural Operator Model for Universal Simulation | ssm | metadata |  |
| 939 | 2612.27926 | 2026-12 | E-SDS: Energy-guided Score Distillation Sampling for Realistic Text-to-3D Synthesis | distill | metadata |  |
| 940 | 2612.27978 | 2026-12 | BLoCS-GDN: Block-Level Streaming and Cooperative Scheduling for Efficient Gated DeltaNet | attn,ssm,long | metadata |  |
| 941 | 2612.27980 | 2026-12 | A Lightweight Model with Structured Actuation Memory for Full-Centerline Prediction of a Tendon-Driven Continu | ssm | metadata |  |
| 942 | 2612.27995 | 2026-12 | MICA: Multi-resolution Inference via Curvature-adaptive Scheduling and Entropy-aware Attention | attn | metadata |  |
| 943 | 2612.28002 | 2026-12 | What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU | quant | metadata |  |
| 944 | 2612.28013 | 2026-12 | StreamDelta: Computing Only What Changes in Streaming Video LLMs | ssm | metadata |  |
| 945 | 2612.28051 | 2026-12 | SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts | quant | metadata |  |
| 946 | 2612.28085 | 2026-12 | Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes | long | metadata |  |
| 947 | 2612.28098 | 2026-12 | Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task | attn | metadata |  |
| 948 | 2612.28115 | 2026-12 | Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox in Long-Term Conversations | ngram | metadata |  |
| 949 | 2612.28156 | 2026-12 | IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation | distill | metadata |  |
| 950 | 2612.28157 | 2026-12 | Timing performance of a double-sided 3D silicon sensor with square electrode geometry using MIP-like laser sig | attn | metadata |  |
| 951 | 2612.28168 | 2026-12 | Spike-guided Distillation Enables Energy-Efficient Multimodal Reasoning | distill | metadata |  |
| 952 | 2612.28220 | 2026-12 | SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models | ssm | metadata |  |
| 953 | 2612.28221 | 2026-12 | Koopman-Guided Diffusion for Probabilistic Time Series Forecasting | speed | metadata |  |
| 954 | 2612.28227 | 2026-12 | Composable and Exact Context Parallelism for Million-Token LLM Training | attn,ngram | metadata |  |
| 955 | 2612.28238 | 2026-12 | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth | distill | metadata |  |
| 956 | 2612.28250 | 2026-12 | PhotoDAgger: On-Policy Distillation of Self-Play Driving Policies into End-to-End Planners via Render-to-Photo | distill | metadata |  |
| 957 | 2612.28253 | 2026-12 | Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents | distill | metadata |  |
| 958 | 2612.28261 | 2026-12 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding | speed | metadata |  |
| 959 | 2612.28284 | 2026-12 | Anchor-Conditioned On-Policy Distillation for Concept Erasure in Text-to-Image Generative Models | distill | metadata |  |
| 960 | 2612.28346 | 2026-12 | PeekTok: Pre-Encoder Nested Tokenization for High-Resolution Transformers | pos | metadata |  |
| 961 | 2612.28370 | 2026-12 | Enhancing 3D Medical MLLM via Reverse Chain-of-Thought Reasoning | data | metadata |  |
| 962 | 2612.28382 | 2026-12 | WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation | distill | metadata |  |
| 963 | 2612.28478 | 2026-12 | Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation | distill | metadata |  |
| 964 | 2612.28503 | 2026-12 | On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score | attn | metadata |  |
| 965 | 2612.28510 | 2026-12 | QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation | ngram | metadata |  |
| 966 | 2612.28533 | 2026-12 | A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended M | attn | metadata |  |
| 967 | 2612.28536 | 2026-12 | Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding | byte | metadata |  |
| 968 | 2612.28608 | 2026-12 | How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory | attn,ssm | metadata |  |
| 969 | 2612.28620 | 2026-12 | Decentralized Software-based EMT Stability Enhancement for Power-electronics-rich Microgrids | ssm | metadata |  |
| 970 | 2612.28663 | 2026-12 | On-the-fly Knowledge Distillation of Vision Foundation Models on Ultra-low-power MCUs | distill | metadata |  |
| 971 | 2612.28714 | 2026-12 | Don't Drop the Weak Pairs: Alignment-Aware Distillation of Vision-Language Models | distill | metadata |  |
| 972 | 2612.28719 | 2026-12 | Certifying Segmentation Performance Gains Under Benchmark Reweighting | attn | metadata |  |
| 973 | 2612.28739 | 2026-12 | FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding | attn,long | metadata |  |
| 974 | 2612.28757 | 2026-12 | VLMVaccine: A Defense Against Jailbreak Attacks on Vision-Language Models Preserving Legitimate Functionality  | speed | metadata |  |
| 975 | 2612.28771 | 2026-12 | COMAP Galactic science II: Observations of spinning-dust emission at 30 GHz in the Eagle and Omega nebulae | speed | metadata |  |
| 976 | 2612.28822 | 2026-12 | ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting | pos | metadata |  |
| 977 | 2612.28848 | 2026-12 | Kwen: From Post-Trained Qwen to Fixed-State Recurrence | ssm | metadata |  |
| 978 | 2612.28947 | 2026-12 | Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3- | quant,data | metadata |  |
| 979 | 2612.28988 | 2026-12 | SGNet: A Scan-then-Gaze Network for Efficient Moving Object Detection in Satellite Videos | speed | metadata |  |
| 980 | 2612.29026 | 2026-12 | What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning? | distill | metadata |  |
| 981 | 2612.29078 | 2026-12 | How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks | ssm | metadata |  |
| 982 | 2612.29214 | 2026-12 | Logical Distillation of Transformer Encoders | distill | metadata |  |
| 983 | 2612.29311 | 2026-12 | ReAdam: Reformulating Adam for Low-bit Quantization | quant | metadata |  |
