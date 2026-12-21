# Papers read: transformer research sweep

4965 unique arXiv records from 28 topic queries (2025-12 to 2026-12 prioritized plus foundational). Depth: 41 full-text, 1 abstract, 4923 metadata/title scans.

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
| 11 | 2608.06398 | 2026-07 | EntropyMoE: Entropy-Aware Sparse Expert Routing for Tokenizer-Free LLMs | byte,fresh6 | full | EntropyMoE, entropy-aware routing for byte patches |
| 12 | 2608.11805 | 2026-08 | Hybrid Gated Attention | arch | full | hybrid gated attention |
| 13 | 2608.15454 | 2026-08 | Dynamic Multi-Byte Prediction With Hierarchical Language Models | byte,fresh6 | full | dynamic multi-byte prediction (LCA-MBP) |
| 14 | 2608.16671 | 2026-08 | Does the LM Head Create a Harmful Gradient Bottleneck? A Causal Test | byte,fresh6 | full | LM head gradient bottleneck, causal test |
| 15 | 2608.27658 | 2026-08 | When Tokenizers Fail: Byte-Level Chunking for Zero-Shot Transfer to Low-Resource Languages | byte,fresh6 | full | byte-level chunking for low-resource transfer |
| 16 | 2608.30695 | 2026-08 | Liquid Gated Attention | arch | full | liquid gated attention |
| 17 | 2608.31067 | 2026-08 | Universal Transformers for Circuit Computations: Perfect Length Generalization in Tiny Transformers | arch | full | Universal Transformers for circuit computations |
| 18 | 2609.00463 | 2026-08 | Toppling the Hierarchy in Byte-level Language Modeling | byte,fresh6 | full | toppling the hierarchy in byte-level LM |
| 19 | 2609.29397 | 2026-09 | Baseline Shape Decides the Verdict: A Controlled Re-Examination of Ternary Language Models at 60K Parameters | byte,fresh6 | full | ternary LMs at 60K params, baseline shape dominates |
| 20 | 2610.12495 | 2026-09 | Kairos: Toward a Byte-Level Foundation Model for Every Modality | byte,fresh6 | full | byte-level multimodal foundation model, tiny-scale convergence |
| 21 | 2610.05238 | 2026-10 | The Law of DeepSeek | distill | full | Law of DeepSeek (policy; off-topic, read to classify) |
| 22 | 2610.05978 | 2026-10 | Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation | byte | full | byte LMs: scaling, emergent abstractions, information allocation |
| 23 | 2610.22796 | 2026-10 | Causal Latent Workspaces for Looped Transformers | byte | full | causal latent workspaces for looped transformers |
| 24 | 2610.39223 | 2026-10 | Where Position Matters: Profiling-Guided Layer-Wise RoPE Allocation in Transformers | pos | full | layer-wise RoPE allocation |
| 25 | 2611.03998 | 2026-11 | Dory1.0-4B: A Looped Normalized-GPT | data | full | Dory1.0-4B looped normalized GPT |
| 26 | 2611.12240 | 2026-11 | Prune, Don't Merge: Expert Compression of Mixture-of-Experts LLMs on Multilingual Production Tasks | ngram,fresh6 | full | prune vs merge for MoE compression |
| 27 | 2611.13607 | 2026-11 | One Byte, One Token: Byteifying a 27B Hybrid-Attention LLM with Self-Generated Data | byte | full | byteifying a 27B hybrid-attention LLM |
| 28 | 2611.20403 | 2026-11 | Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention | arch | full | attention sinks as spectral spikes |
| 29 | 2611.32782 | 2026-11 | Measuring Layer-wise Intrinsic Dimensionality of FFNs in LLMs via PCA | distill,fresh6 | full | layer-wise FFN intrinsic dimensionality |
| 30 | 2611.38368 | 2026-11 | Margin-Gated Cascade Reranking: Does Per-Query Depth Selection Beat a Fixed Top-k? | fresh6 | full | margin-gated cascade reranking vs fixed top-k |
| 31 | 2612.00773 | 2026-12 | PheromoneLM: Causal Ridge Memory and Higher-Order Binding for Fixed-State Language Modeling | data | full | PheromoneLM fixed-state memory |
| 32 | 2612.11533 | 2026-12 | LoopMax: Aggressive Speculative Decoding for Looped Transformers | speed,fresh6 | full | LoopMax speculative decoding for looped transformers |
| 33 | 2612.13575 | 2026-12 | Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings | ngram | full | per-layer n-gram embeddings (N-gram PLE) |
| 34 | 2612.13771 | 2026-12 | Async Attention | attn | full | async attention |
| 35 | 2612.17062 | 2026-12 | From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models | fresh6 | full | vocabulary-free output heads on a frozen semantic manifold (IsoLM) |
| 36 | 2612.21533 | 2026-12 | Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization | quant | full | SinkRound, learned sink rounding |
| 37 | 2612.21548 | 2026-12 | Attention Spoils Recurrence: Reversing Memory Roles in Hybrid Language Models | ssm | full | attention spoils recurrence |
| 38 | 2612.24932 | 2026-12 | Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory | ngram,fresh6 | full | looped delta n-gram memory |
| 39 | 2612.26243 | 2026-12 | Multi-Head Signed-Palette Attention: O(T * K) Decayed Linear Sequence Mixing That Outperforms RoPE + FlashAtte | pos,attn | full | multi-head signed-palette linear attention |
| 40 | 2612.27635 | 2026-12 | Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance | quant,pos | full | RoPE shift invariance under key quantization |
| 41 | 2612.30771 | 2026-12 | When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Su | fresh6 | full | when contrastive distillation helps: strategy and student architecture |
| 42 | 2611.40623 | 2026-11 | Explaining Length Extrapolation Across Attention Architectures | pos | abstract | length extrapolation (abstract only; HTML unavailable) |
| 43 | cmp-lg/9506021 | 1995-06 | Prepositional Phrase Attachment through a Backed-Off Model | fresh6 | metadata |  |
| 44 | cmp-lg/9606002 | 1996-06 | Clustered Language Models with Context-Equivalent States | fresh6 | metadata |  |
| 45 | cmp-lg/9606011 | 1996-06 | An Empirical Study of Smoothing Techniques for Language Modeling | s2cited:2612.13575 | metadata |  |
| 46 | cs/0006025 | 2000-06 | Entropy-based Pruning of Backoff Language Models | fresh6 | metadata |  |
| 47 | cs/0108005 | 2001-08 | A Bit of Progress in Language Modeling | fresh6 | metadata |  |
| 48 | math/0403022 | 2004-03 | Phase transition of the largest eigenvalue for non-null complex sample covariance matrices | s2cited:2611.20403 | metadata |  |
| 49 | cs/0407028 | 2004-07 | Effects of Language Modeling on Speech-driven Question Answering | fresh6 | metadata |  |
| 50 | hep-ph/0703049 | 2007-03 | Muon g-2: Review of Theory and Experiment | fresh6 | metadata |  |
| 51 | 0704.3708 | 2007-04 | Network statistics on early English Syntax: Structural criteria | fresh6 | metadata |  |
| 52 | 0803.4355 | 2008-03 | Grammar-Based Random Walkers in Semantic Networks | fresh6 | metadata |  |
| 53 | 0902.0133 | 2009-02 | New Algorithms and Lower Bounds for Sequential-Access Data Compression | fresh6 | metadata |  |
| 54 | 0902.2206 | 2009-02 | Feature Hashing for Large Scale Multitask Learning | s2cited:2612.13575 | metadata |  |
| 55 | 1009.0670 | 2010-09 | Grammar-Based Geodesics in Semantic Networks | fresh6 | metadata |  |
| 56 | 1103.2221 | 2011-03 | The singular values and vectors of low rank perturbations of large rectangular random matrices | s2cited:2611.20403 | metadata |  |
| 57 | 1105.2868 | 2011-05 | Semantic Vector Machines | fresh6 | metadata |  |
| 58 | 1206.6426 | 2012-06 | A Fast and Simple Algorithm for Training Neural Probabilistic Language Models | fresh6 | metadata |  |
| 59 | 1207.6720 | 2012-07 | A low memory, highly concurrent multigrid algorithm | fresh6 | metadata |  |
| 60 | 1209.3824 | 2012-09 | Interference Mitigation via Interference-Aware Successive Decoding | fresh6 | metadata |  |
| 61 | 1211.6887 | 2012-11 | Automating rule generation for grammar checkers | fresh6 | metadata |  |
| 62 | 1306.2267 | 2013-06 | Let's Annotate to Let Our Code Run in Parallel | fresh6 | metadata |  |
| 63 | 1307.0032 | 2013-06 | Memory Limited, Streaming PCA | s2cited:2612.28739 | metadata |  |
| 64 | 1308.3432 | 2013-08 | Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation | s2cited:2612.06276 | metadata |  |
| 65 | 1310.4546 | 2013-10 | Distributed Representations of Words and Phrases and their Compositionality | s2cited:2612.13575 | metadata |  |
| 66 | 1403.2152 | 2014-03 | Parsing using a grammar of word association vectors | fresh6 | metadata |  |
| 67 | 1412.6650 | 2014-12 | Incremental Adaptation Strategies for Neural Network Language Models | fresh6 | metadata |  |
| 68 | 1412.7119 | 2014-12 | Pragmatic Neural Language Modelling in Machine Translation | fresh6 | metadata |  |
| 69 | 1502.05698 | 2015-02 | Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks | s2cited:2612.24932 | metadata |  |
| 70 | 1507.04808 | 2015-07 | Building End-To-End Dialogue Systems Using Generative Hierarchical Neural Network Models | fresh6 | metadata |  |
| 71 | 1507.08610 | 2015-07 | Fast, Flexible, and Declarative Construction of Abstract Syntax Trees with PEGs | fresh6 | metadata |  |
| 72 | 1508.07909 | 2015-08 | Neural Machine Translation of Rare Words with Subword Units | s2cited:2608.06398 | metadata |  |
| 73 | 1511.01574 | 2015-11 | Multinomial Loss on Held-out Data for the Sparse Non-negative Matrix Language Model | fresh6 | metadata |  |
| 74 | 1511.03406 | 2015-11 | Implementing a Small Parsing Virtual Machine on Embedded Systems | fresh6 | metadata |  |
| 75 | 1511.08307 | 2015-11 | Nez: practical open grammar language | fresh6 | metadata |  |
| 76 | 1512.03385 | 2015-12 | Deep Residual Learning for Image Recognition | s2cited:2610.12495 | metadata |  |
| 77 | 1602.07803 | 2016-02 | Automated Word Prediction in Bangla Language Using Stochastic Language Models | fresh6 | metadata |  |
| 78 | 1603.08983 | 2016-03 | Adaptive Computation Time for Recurrent Neural Networks | cited:2611.38368 | metadata |  |
| 79 | 1606.00499 | 2016-06 | Generalizing and Hybridizing Count-based and Neural Language Models | fresh6 | metadata |  |
| 80 | 1606.05250 | 2016-06 | SQuAD: 100,000+ Questions for Machine Comprehension of Text | s2cited:2612.24932 | metadata |  |
| 81 | 1606.05679 | 2016-06 | Two Discourse Driven Language Models for Semantics | fresh6 | metadata |  |
| 82 | 1606.06031 | 2016-06 | The LAMBADA dataset: Word prediction requiring a broad discourse context | s2cited:2612.17062 | metadata |  |
| 83 | 1606.07470 | 2016-06 | NN-grams: Unifying neural network and n-gram language models for Speech Recognition | fresh6 | metadata |  |
| 84 | 1607.04606 | 2016-07 | Enriching Word Vectors with Subword Information | s2cited:2612.13575 | metadata |  |
| 85 | 1608.01465 | 2016-08 | Enumerations, Forbidden Subgraph Characterizations, and the Split-Decomposition | fresh6 | metadata |  |
| 86 | 1608.05859 | 2016-08 | Using the Output Embedding to Improve Language Models | s2cited:2612.17062 | metadata |  |
| 87 | 1608.06993 | 2016-08 | Densely Connected Convolutional Networks | s2cited:2610.12495 | metadata |  |
| 88 | 1609.07843 | 2016-09 | Pointer Sentinel Mixture Models | s2cited:2612.17062 | metadata |  |
| 89 | 1611.09268 | 2016-11 | MS MARCO: A Human Generated MAchine Reading COmprehension Dataset | cited:2611.38368 | metadata |  |
| 90 | 1702.05419 | 2017-02 | A Random Matrix Approach to Neural Networks | s2cited:2611.20403 | metadata |  |
| 91 | 1704.04683 | 2017-04 | RACE: Large-scale ReAding Comprehension Dataset From Examinations | s2cited:2612.13575 | metadata |  |
| 92 | 1705.03551 | 2017-05 | TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension | s2cited:2612.06276 | metadata |  |
| 93 | 1706.03762 | 2017-06 | Attention Is All You Need | s2cited:2611.38368 | metadata |  |
| 94 | 1707.06209 | 2017-07 | Crowdsourcing Multiple Choice Science Questions | s2cited:2612.20448 | metadata |  |
| 95 | 1708.03421 | 2017-08 | N-gram and Neural Language Models for Discriminating Similar Languages | fresh6 | metadata |  |
| 96 | 1709.00541 | 2017-09 | Patterns versus Characters in Subword-aware Neural Language Modeling | fresh6 | metadata |  |
| 97 | 1709.03933 | 2017-09 | Hash Embeddings for Efficient Word Representations | s2cited:2612.13575 | metadata |  |
| 98 | 1709.04057 | 2017-09 | Parallelizing Linear Recurrent Neural Nets Over Sequence Length | s2cited:2611.32063 | metadata |  |
| 99 | 1710.07958 | 2017-10 | Edge switching transformations of quantum graphs | moe | metadata |  |
| 100 | 1711.06301 | 2017-11 | One Model for the Learning of Language | fresh6 | metadata |  |
| 101 | 1712.07040 | 2017-12 | The NarrativeQA Reading Comprehension Challenge | s2cited:2611.32063 | metadata |  |
| 102 | 1803.05407 | 2018-03 | Averaging Weights Leads to Wider Optima and Better Generalization | s2cited:2611.32063 | metadata |  |
| 103 | 1803.05457 | 2018-03 | Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge | s2cited:2612.13575 | metadata |  |
| 104 | 1804.07705 | 2018-04 | Lightweight Adaptive Mixture of Neural and N-gram Language Models | fresh6 | metadata |  |
| 105 | 1804.08881 | 2018-04 | Assessing Language Models with Scaling Properties | fresh6 | metadata |  |
| 106 | 1805.02867 | 2018-05 | Online normalizer calculation for softmax | s2cited:2612.06276 | metadata |  |
| 107 | 1805.12185 | 2018-05 | Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks | s2cited:2612.04520 | metadata |  |
| 108 | 1806.03287 | 2018-06 | Slalom: Fast, Verifiable and Private Execution of Neural Networks in Trusted Hardware | s2cited:2612.20456 | metadata |  |
| 109 | 1806.03822 | 2018-06 | Know What You Don't Know: Unanswerable Questions for SQuAD | s2cited:2612.06276 | metadata |  |
| 110 | 1807.03819 | 2018-07 | Universal Transformers | s2cited:2611.03998 | metadata |  |
| 111 | 1808.06226 | 2018-08 | SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing | s2cited:2608.06398 | metadata |  |
| 112 | 1809.02789 | 2018-09 | Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering | s2cited:2611.20403 | metadata |  |
| 113 | 1809.09600 | 2018-09 | HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering | s2cited:2612.24932 | metadata |  |
| 114 | 1809.10853 | 2018-09 | Adaptive Input Representations for Neural Language Modeling | s2cited:2612.17062 | metadata |  |
| 115 | 1810.01075 | 2018-10 | Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for  | s2cited:2611.20403 | metadata |  |
| 116 | 1810.04805 | 2018-10 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | s2cited:2611.38368 | metadata |  |
| 117 | 1812.04616 | 2018-12 | Von Mises-Fisher Loss for Training Sequence to Sequence Models with Continuous Outputs | s2cited:2612.17062 | metadata |  |
| 118 | 1812.04647 | 2018-12 | Scalable language model adaptation for spoken dialogue systems | fresh6 | metadata |  |
| 119 | 1901.02860 | 2019-01 | Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context | s2cited:2610.12495 | metadata |  |
| 120 | 1901.04085 | 2019-01 | Passage Re-ranking with BERT | cited:2611.38368 | metadata |  |
| 121 | 1901.07715 | 2019-01 | Enhancing MapReduce Fault Recovery Through Binocular Speculation | fresh6 | metadata |  |
| 122 | 1903.00161 | 2019-03 | DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs | s2cited:2612.06276 | metadata |  |
| 123 | 1904.07094 | 2019-04 | CEDR: Contextualized Embeddings for Document Ranking | s2cited:2611.38368 | metadata |  |
| 124 | 1904.10509 | 2019-04 | Generating Long Sequences with Sparse Transformers | s2cited:2612.01823 | metadata |  |
| 125 | 1905.00414 | 2019-05 | Similarity of Neural Network Representations Revisited | s2cited:2612.27951 | metadata |  |
| 126 | 1905.07830 | 2019-05 | HellaSwag: Can a Machine Really Finish Your Sentence? | s2cited:2612.13575 | metadata |  |
| 127 | 1905.08701 | 2019-05 | Approximating probabilistic models as weighted finite automata | fresh6 | metadata |  |
| 128 | 1905.10044 | 2019-05 | BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions | s2cited:2611.20403 | metadata |  |
| 129 | 1905.11786 | 2019-05 | Putting An End to End-to-End: Gradient-Isolated Learning of Representations | fresh6 | metadata |  |
| 130 | 1906.01345 | 2019-06 | SPECCFI: Mitigating Spectre Attacks using CFI Informed Speculation | fresh6 | metadata |  |
| 131 | 1906.09379 | 2019-06 | Evaluating Computational Language Models with Scaling Properties of Natural Language | fresh6 | metadata |  |
| 132 | 1907.00494 | 2019-06 | The University of Sydney's Machine Translation System for WMT19 | fresh6 | metadata |  |
| 133 | 1907.00748 | 2019-07 | Creek: Low-latency, Mixed-Consistency Transactional Replication Scheme | fresh6 | metadata |  |
| 134 | 1907.01030 | 2019-07 | LSTM Language Models for LVCSR in First-Pass Decoding and Lattice-Rescoring | fresh6 | metadata |  |
| 135 | 1907.01560 | 2019-07 | The Fundamental Relation between Halo Mass and Galaxy Group Properties | fresh6 | metadata |  |
| 136 | 1907.01677 | 2019-07 | Scalable Multi Corpora Neural Language Models for ASR | fresh6 | metadata |  |
| 137 | 1907.05242 | 2019-07 | Large Memory Layers with Product Keys | s2cited:2612.13575 | metadata |  |
| 138 | 1907.05340 | 2019-07 | Neural or Statistical: An Empirical Study on Language Models for Chinese Input Recommendation on Mobile | fresh6 | metadata |  |
| 139 | 1907.08610 | 2019-07 | Lookahead Optimizer: k steps forward, 1 step back | s2cited:2611.32063 | metadata |  |
| 140 | 1907.12009 | 2019-07 | Representation Degeneration Problem in Training Natural Language Generation Models | s2cited:2612.17062 | metadata |  |
| 141 | 1908.10084 | 2019-08 | Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks | s2cited:2611.38368 | metadata |  |
| 142 | 1909.00512 | 2019-09 | How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embedd | s2cited:2612.17062 | metadata |  |
| 143 | 1909.02107 | 2019-09 | Compositional Embeddings Using Complementary Partitions for Memory-Efficient Recommendation Systems | s2cited:2612.13575 | metadata |  |
| 144 | 1909.03368 | 2019-09 | Designing and Interpreting Probes with Control Tasks | s2cited:2612.23653 | metadata |  |
| 145 | 1909.04892 | 2019-09 | Sublinear Latency for Simplified Successive Cancellation Decoding of Polar Codes | fresh6 | metadata |  |
| 146 | 1909.08053 | 2019-09 | Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism | s2cited:2612.13575 | metadata |  |
| 147 | 1909.08663 | 2019-09 | Do We Need Neural Models to Explain Human Judgments of Acceptability? | fresh6 | metadata |  |
| 148 | 1910.07467 | 2019-10 | Root Mean Square Layer Normalization | s2cited:2610.12495 | metadata |  |
| 149 | 1910.10683 | 2019-10 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer | s2cited:2612.20456 | metadata |  |
| 150 | 1910.10687 | 2019-10 | Context-Aware Sentence/Passage Term Importance Estimation For First Stage Retrieval | cited:2611.38368 | metadata |  |
| 151 | 1910.11450 | 2019-10 | An Empirical Study of Efficient ASR Rescoring with Transformers | fresh6 | metadata |  |
| 152 | 1910.14424 | 2019-10 | Multi-Stage Document Ranking with BERT | cited:2611.38368 | metadata |  |
| 153 | 1911.00172 | 2019-11 | Generalization through Memorization: Nearest Neighbor Language Models | s2cited:2612.24932 | metadata |  |
| 154 | 1911.02150 | 2019-11 | Fast Transformer Decoding: One Write-Head is All You Need | s2cited:2612.06276 | metadata |  |
| 155 | 1911.02972 | 2019-11 | Blockwise Self-Attention for Long Document Understanding | s2cited:2612.01823 | metadata |  |
| 156 | 1911.05507 | 2019-11 | Compressive Transformers for Long-Range Sequence Modelling | s2cited:2612.28739 | metadata |  |
| 157 | 1911.11641 | 2019-11 | PIQA: Reasoning about Physical Commonsense in Natural Language | s2cited:2611.20403 | metadata |  |
| 158 | 1912.00582 | 2019-12 | BLiMP: The Benchmark of Linguistic Minimal Pairs for English | s2cited:2612.17062 | metadata |  |
| 159 | 1912.11984 | 2019-12 | MoEVC: A Mixture-of-experts Voice Conversion System with Sparse Gating Mechanism for Accelerating Online Compu | moe | metadata |  |
| 160 | 2001.08361 | 2020-01 | Scaling Laws for Neural Language Models | cited:2608.06398 | metadata |  |
| 161 | 2002.05202 | 2020-02 | GLU Variants Improve Transformer | s2cited:2612.26243 | metadata |  |
| 162 | 2002.08909 | 2020-02 | REALM: Retrieval-Augmented Language Model Pre-Training | s2cited:2612.13575 | metadata |  |
| 163 | 2002.09832 | 2020-02 | Sequence Preserving Network Traffic Generation | fresh6 | metadata |  |
| 164 | 2002.10957 | 2020-02 | MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers | s2cited:2611.38368 | metadata |  |
| 165 | 2003.05997 | 2020-03 | Efficient Content-Based Sparse Attention with Routing Transformers | s2cited:2612.01823 | metadata |  |
| 166 | 2003.06713 | 2020-03 | Document Ranking with a Pretrained Sequence-to-Sequence Model | s2cited:2611.38368 | metadata |  |
| 167 | 2003.07820 | 2020-03 | Overview of the TREC 2019 deep learning track | cited:2611.38368 | metadata |  |
| 168 | 2004.01655 | 2020-04 | Aligned Cross Entropy for Non-Autoregressive Machine Translation | fresh6 | metadata |  |
| 169 | 2004.04906 | 2020-04 | Dense Passage Retrieval for Open-Domain Question Answering | s2cited:2611.38368 | metadata |  |
| 170 | 2004.05067 | 2020-04 | Overestimation of Syntactic Representationin Neural Language Models | fresh6 | metadata |  |
| 171 | 2004.05150 | 2020-04 | Longformer: The Long-Document Transformer | s2cited:2612.06276 | metadata |  |
| 172 | 2004.07453 | 2020-04 | The Right Tool for the Job: Matching Model and Instance Complexities | s2cited:2611.38368 | metadata |  |
| 173 | 2004.12832 | 2020-04 | ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT | s2cited:2611.38368 | metadata |  |
| 174 | 2004.12993 | 2020-04 | DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference | s2cited:2611.38368 | metadata |  |
| 175 | 2004.13012 | 2020-04 | Choppy: Cut Transformer For Ranked List Truncation | s2cited:2611.38368 | metadata |  |
| 176 | 2004.14974 | 2020-04 | Fact or Fiction: Verifying Scientific Claims | s2cited:2611.38368 | metadata |  |
| 177 | 2005.02534 | 2020-05 | The Cascade Transformer: an Application for Efficient Answer Sentence Selection | s2cited:2611.38368 | metadata |  |
| 178 | 2005.10058 | 2020-05 | On embedding Lambek calculus into commutative categorial grammars | fresh6 | metadata |  |
| 179 | 2005.12826 | 2020-05 | BHN: A Brain-like Heterogeneous Network | fresh6 | metadata |  |
| 180 | 2005.14165 | 2020-05 | Language Models are Few-Shot Learners | s2cited:2608.06398 | metadata |  |
| 181 | 2006.01912 | 2020-06 | On the Predictive Power of Neural Language Models for Human Real-Time Comprehension Behavior | fresh6 | metadata |  |
| 182 | 2006.05129 | 2020-06 | On the Effectiveness of Neural Text Generation based Data Augmentation for Recognition of Morphologically Rich | fresh6 | metadata |  |
| 183 | 2006.09054 | 2020-06 | Quantization of Acoustic Model Parameters in Automatic Speech Recognition Framework | fresh6 | metadata |  |
| 184 | 2006.11140 | 2020-06 | Clarity: Machine Learning Challenges to Revolutionise Hearing Device Processing | fresh6 | metadata |  |
| 185 | 2006.13870 | 2020-06 | Spectral ordering and 2-switch transformations | moe | metadata |  |
| 186 | 2006.16236 | 2020-06 | Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention | s2cited:2612.26243 | metadata |  |
| 187 | 2006.16668 | 2020-06 | GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding | s2cited:2608.06398 | metadata |  |
| 188 | 2007.00808 | 2020-07 | Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval | s2cited:2611.38368 | metadata |  |
| 189 | 2007.04825 | 2020-07 | Fast Transformers with Clustered Attention | s2cited:2612.01823 | metadata |  |
| 190 | 2007.06677 | 2020-07 | Gradient Descent over Metagrammars for Syntax-Guided Synthesis | fresh6 | metadata |  |
| 191 | 2007.14062 | 2020-07 | Big Bird: Transformers for Longer Sequences | s2cited:2612.01823 | metadata |  |
| 192 | 2007.14523 | 2020-07 | Model Size Reduction Using Frequency Based Double Hashing for Recommender Systems | s2cited:2612.13575 | metadata |  |
| 193 | 2008.01342 | 2020-08 | LoCo: Local Contrastive Representation Learning | fresh6 | metadata |  |
| 194 | 2008.02385 | 2020-08 | Efficient MDI Adaptation for n-gram Language Models | fresh6 | metadata |  |
| 195 | 2008.08186 | 2020-08 | Prevalence of Neural Collapse during the terminal phase of deep learning training | s2cited:2611.20403 | metadata |  |
| 196 | 2009.03300 | 2020-09 | Measuring Massive Multitask Language Understanding | s2cited:2612.13575 | metadata |  |
| 197 | 2009.08478 | 2020-09 | PhenoTagger: A Hybrid Method for Phenotype Concept Recognition using Human Phenotype Ontology | fresh6 | metadata |  |
| 198 | 2009.14794 | 2020-09 | Rethinking Attention with Performers | s2cited:2612.06276 | metadata |  |
| 199 | 2010.00819 | 2020-10 | Hypergraph Lambek Calculus | fresh6 | metadata |  |
| 200 | 2010.01917 | 2020-10 | Multi-Loss Sub-Ensembles for Accurate Classification with Uncertainty Estimation | fresh6 | metadata |  |
| 201 | 2010.02921 | 2020-10 | Attention augmented differentiable forest for tabular data | fresh6 | metadata |  |
| 202 | 2010.04245 | 2020-10 | Query-Key Normalization for Transformers | s2cited:2612.06276 | metadata |  |
| 203 | 2010.05725 | 2020-10 | Structural Supervision Improves Few-Shot Learning and Syntactic Generalization in Neural Language Models | fresh6 | metadata |  |
| 204 | 2010.08514 | 2020-10 | Interpretable Structured Learning with Sparse Gated Sequence Encoder for Protein-Protein Interaction Predictio | moe | metadata |  |
| 205 | 2010.09652 | 2020-10 | Verifying Correct Usage of Context-Free API Protocols (Extended Version) | fresh6 | metadata |  |
| 206 | 2010.10784 | 2020-10 | Learning to Embed Categorical Features without Embedding Tables for Recommendation | s2cited:2612.13575 | metadata |  |
| 207 | 2010.11349 | 2020-10 | LSTM-LM with Long-Term History for First-Pass Decoding in Conversational Speech Recognition | fresh6 | metadata |  |
| 208 | 2010.14477 | 2020-10 | Input-distribution-aware successive cancellation list decoding of polar codes | fresh6 | metadata |  |
| 209 | 2010.14481 | 2020-10 | Fast Interleaved Bidirectional Sequence Generation | fresh6 | metadata |  |
| 210 | 2010.15397 | 2020-10 | The edge switch transformation in microwave networks | moe | metadata |  |
| 211 | 2012.02144 | 2020-12 | Do We Really Need That Many Parameters In Transformer For Extractive Summarization? Discourse Can Help ! | fresh6 | metadata |  |
| 212 | 2012.06847 | 2020-12 | AffectON: Incorporating Affect Into Dialog Generation | fresh6 | metadata |  |
| 213 | 2012.14913 | 2020-12 | Transformer Feed-Forward Layers Are Key-Value Memories | s2cited:2612.13575 | metadata |  |
| 214 | 2012.15613 | 2020-12 | How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models | s2cited:2608.06398 | metadata |  |
| 215 | 2101.03961 | 2021-01 | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | moe | metadata |  |
| 216 | 2101.03967 | 2021-01 | Real-Time Optimized N-gram For Mobile Devices | fresh6 | metadata |  |
| 217 | 2101.07853 | 2021-01 | Rapid Convergence: The Outcomes of Making PPE during a Healthcare Crisis | fresh6 | metadata |  |
| 218 | 2101.10832 | 2021-01 | Revisiting Locally Supervised Learning: an Alternative to End-to-end Training | fresh6 | metadata |  |
| 219 | 2101.12729 | 2021-01 | BCN2BRNO: ASR System Fusion for Albayzin 2020 Speech to Text Challenge | fresh6 | metadata |  |
| 220 | 2101.12736 | 2021-01 | N-grams Bayesian Differential Privacy | fresh6 | metadata |  |
| 221 | 2102.08688 | 2021-02 | Switch Spaces: Learning Product Spaces with Sparse Gating | moe | metadata |  |
| 222 | 2102.09379 | 2021-02 | UnibucKernel: Geolocating Swiss German Jodels Using Ensemble Learning | fresh6 | metadata |  |
| 223 | 2102.11174 | 2021-02 | Linear Transformers Are Secretly Fast Weight Programmers | s2cited:2612.24932 | metadata |  |
| 224 | 2103.02143 | 2021-03 | Random Feature Attention | s2cited:2611.32063 | metadata |  |
| 225 | 2103.02711 | 2021-03 | Malware Classification with Word Embedding Features | fresh6 | metadata |  |
| 226 | 2103.03874 | 2021-03 | Measuring Mathematical Problem Solving With the MATH Dataset | s2cited:2612.13575 | metadata |  |
| 227 | 2103.06874 | 2021-03 | CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation | s2cited:2608.06398 | metadata |  |
| 228 | 2103.15316 | 2021-03 | Whitening Sentence Representations for Better Semantics and Faster Retrieval | cited:2612.17062 | metadata |  |
| 229 | 2103.16091 | 2021-03 | Symbolic Music Generation with Diffusion Models | fresh6 | metadata |  |
| 230 | 2103.16858 | 2021-03 | SpecAugment++: A Hidden Space Data Augmentation Method for Acoustic Scene Classification | fresh6 | metadata |  |
| 231 | 2104.02112 | 2021-04 | Efficient Attentions for Long Document Summarization | s2cited:2611.32063 | metadata |  |
| 232 | 2104.04552 | 2021-04 | Lookup-Table Recurrent Language Models for Long Tail Speech Recognition | s2cited:2612.13575 | metadata |  |
| 233 | 2104.06967 | 2021-04 | Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling | s2cited:2611.38368 | metadata |  |
| 234 | 2104.08253 | 2021-04 | Condenser: a Pre-training Architecture for Dense Retrieval | s2cited:2611.38368 | metadata |  |
| 235 | 2104.08663 | 2021-04 | BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models | s2cited:2611.38368 | metadata |  |
| 236 | 2104.08696 | 2021-04 | Knowledge Neurons in Pretrained Transformers | s2cited:2612.13575 | metadata |  |
| 237 | 2104.09864 | 2021-04 | RoFormer: Enhanced Transformer with Rotary Position Embedding | s2cited:2612.26243 | metadata |  |
| 238 | 2104.11070 | 2021-04 | Adapting Long Context NLM for ASR Rescoring in Conversational Agents | fresh6 | metadata |  |
| 239 | 2105.03011 | 2021-05 | A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers | s2cited:2611.32063 | metadata |  |
| 240 | 2105.03842 | 2021-05 | FastCorrect: Fast Error Correction with Edit Alignment for Automatic Speech Recognition | fresh6 | metadata |  |
| 241 | 2105.13626 | 2021-05 | ByT5: Towards a token-free future with pre-trained byte-to-byte models | s2cited:2608.06398 | metadata |  |
| 242 | 2106.06228 | 2021-06 | From Paraphrasing to Semantic Parsing: Unsupervised Semantic Parsing via Synchronous Semantic Decoding | fresh6 | metadata |  |
| 243 | 2106.06981 | 2021-06 | Thinking Like Transformers | s2cited:2612.04520 | metadata |  |
| 244 | 2106.09685 | 2021-06 | LoRA: Low-Rank Adaptation of Large Language Models | s2cited:2612.27951 | metadata |  |
| 245 | 2106.12672 | 2021-06 | Charformer: Fast Character Transformers via Gradient-based Subword Tokenization | s2cited:2608.06398 | metadata |  |
| 246 | 2107.03006 | 2021-07 | Structured Denoising Diffusion Models in Discrete State-Spaces | s2cited:2610.12495 | metadata |  |
| 247 | 2107.03374 | 2021-07 | Evaluating Large Language Models Trained on Code | s2cited:2612.13575 | metadata |  |
| 248 | 2107.05720 | 2021-07 | SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking | s2cited:2611.38368 | metadata |  |
| 249 | 2107.14795 | 2021-07 | Perceiver IO: A General Architecture for Structured Inputs & Outputs | s2cited:2610.12495 | metadata |  |
| 250 | 2108.00573 | 2021-08 | MuSiQue: Multihop Questions via Single-hop Question Composition | s2cited:2612.23653 | metadata |  |
| 251 | 2108.07732 | 2021-08 | Program Synthesis with Large Language Models | s2cited:2612.13575 | metadata |  |
| 252 | 2108.10168 | 2021-08 | CGEMs: A Metric Model for Automatic Code Generation using GPT-3 | fresh6 | metadata |  |
| 253 | 2108.12409 | 2021-08 | Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation | s2cited:2612.26243 | metadata |  |
| 254 | 2109.06126 | 2021-09 | Neural Network Guided Evolutionary Fuzzing for Finding Traffic Violations of Autonomous Vehicles | fresh6 | metadata |  |
| 255 | 2109.08668 | 2021-09 | Primer: Searching for Efficient Transformers for Language Modeling | s2cited:2612.13575 | metadata |  |
| 256 | 2110.06051 | 2021-10 | Efficient Neural Ranking using Forward Indexes | s2cited:2611.38368 | metadata |  |
| 257 | 2110.09324 | 2021-10 | Automatic Learning of Subword Dependent Model Scales | fresh6 | metadata |  |
| 258 | 2110.13711 | 2021-10 | Hierarchical Transformers Are More Efficient Language Models | s2cited:2610.12495 | metadata |  |
| 259 | 2110.14168 | 2021-10 | Training Verifiers to Solve Math Word Problems | s2cited:2612.13575 | metadata |  |
| 260 | 2111.00396 | 2021-10 | Efficiently Modeling Long Sequences with Structured State Spaces | s2cited:2611.32063 | metadata |  |
| 261 | 2111.06741 | 2021-11 | A Quantum Natural Language Processing Approach to Musical Intelligence | fresh6 | metadata |  |
| 262 | 2111.09509 | 2021-11 | How much do language models copy from their training data? Evaluating linguistic novelty in text generation us | fresh6 | metadata |  |
| 263 | 2112.01488 | 2021-12 | ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction | s2cited:2611.38368 | metadata |  |
| 264 | 2112.04426 | 2021-12 | Improving language models by retrieving from trillions of tokens | s2cited:2612.13575 | metadata |  |
| 265 | 2112.05820 | 2021-12 | Building a great multi-lingual teacher with sparsely-gated mixture of experts for speech recognition | moe | metadata |  |
| 266 | 2112.06244 | 2021-12 | SHGNN: Structure-Aware Heterogeneous Graph Neural Network | fresh6 | metadata |  |
| 267 | 2112.06905 | 2021-12 | GLaM: Efficient Scaling of Language Models with Mixture-of-Experts | s2cited:2608.06398 | metadata |  |
| 268 | 2112.14397 | 2021-12 | EvoMoE: An Evolutional Mixture-of-Experts Training Framework via Dense-To-Sparse Gate | moe | metadata |  |
| 269 | 2201.03993 | 2022-01 | A Novel Home-Built Metrology to Analyze Oral Fluid Droplets and Quantify the Efficacy of Masks | fresh6 | metadata |  |
| 270 | 2201.12431 | 2022-01 | Neuro-Symbolic Language Modeling with Automaton-augmented Retrieval | s2cited:2612.24932 | metadata |  |
| 271 | 2202.01128 | 2022-02 | Language Models Explain Word Reading Times Better Than Empirical Predictability | fresh6 | metadata |  |
| 272 | 2202.04003 | 2022-02 | Differentiable N-gram Objective on Abstractive Summarization | fresh6 | metadata |  |
| 273 | 2202.05262 | 2022-02 | Locating and Editing Factual Associations in GPT | s2cited:2612.13575 | metadata |  |
| 274 | 2202.10447 | 2022-02 | Transformer Quality in Linear Time | s2cited:2611.32063 | metadata |  |
| 275 | 2202.12172 | 2022-02 | Overcoming a Theoretical Limitation of Self-Attention | s2cited:2612.18111 | metadata |  |
| 276 | 2203.01813 | 2022-03 | Computation offloading to hardware accelerators in Intel SGX and Gramine Library OS | s2cited:2612.20456 | metadata |  |
| 277 | 2203.11703 | 2022-03 | Switching transformations for decentralized control of opinion patterns in signed networks: application to dyn | moe | metadata |  |
| 278 | 2203.15556 | 2022-03 | Training Compute-Optimal Large Language Models | cited:2608.06398 | metadata |  |
| 279 | 2203.16634 | 2022-03 | Transformer Language Models without Positional Encodings Still Learn Positional Information | s2cited:2612.18111 | metadata |  |
| 280 | 2204.02120 | 2022-04 | Event-based Navigation for Autonomous Drone Racing with Sparse Gated Recurrent Network | moe | metadata |  |
| 281 | 2204.02311 | 2022-04 | PaLM: Scaling Language Modeling with Pathways | s2cited:2608.06398 | metadata |  |
| 282 | 2204.02626 | 2022-04 | A Weakly Supervised Propagation Model for Rumor Verification and Stance Detection with Multiple Instance Learn | fresh6 | metadata |  |
| 283 | 2204.04370 | 2022-04 | QuiKo: A Quantum Beat Generation Application | fresh6 | metadata |  |
| 284 | 2204.10598 | 2022-04 | Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability | moe | metadata |  |
| 285 | 2204.12186 | 2022-04 | Faster and Better Grammar-based Text-to-SQL Parsing via Clause-level Parallel Decoding and Alignment Loss | fresh6 | metadata |  |
| 286 | 2204.12802 | 2022-04 | GTNet: A Tree-Based Deep Graph Learning Architecture | fresh6 | metadata |  |
| 287 | 2205.12209 | 2022-05 | EdiT5: Semi-Autoregressive Text-Editing with T5 Warm-Start | fresh6 | metadata |  |
| 288 | 2205.13147 | 2022-05 | Matryoshka Representation Learning | s2cited:2612.17062 | metadata |  |
| 289 | 2205.14135 | 2022-05 | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | s2cited:2612.26243 | metadata |  |
| 290 | 2205.14374 | 2022-05 | Syntax-Guided Program Reduction for Understanding Neural Code Intelligence Models | fresh6 | metadata |  |
| 291 | 2206.03318 | 2022-06 | LegoNN: Building Modular Encoder-Decoder Models | fresh6 | metadata |  |
| 292 | 2206.05096 | 2022-06 | LTL-Transfer: Skill Transfer for Temporal Task Specification | fresh6 | metadata |  |
| 293 | 2206.05735 | 2022-06 | Fusing Feature Engineering and Deep Learning: A Case Study for Malware Classification | fresh6 | metadata |  |
| 294 | 2206.06672 | 2022-06 | Semi-Autoregressive Energy Flows: Exploring Likelihood-Free Training of Normalizing Flows | fresh6 | metadata |  |
| 295 | 2207.00729 | 2022-07 | The Parallelism Tradeoff: Limitations of Log-Precision Transformers | fresh6 | metadata |  |
| 296 | 2207.06366 | 2022-07 | N-Grammer: Augmenting Transformers with latent n-grams | s2cited:2612.13575 | metadata |  |
| 297 | 2207.07061 | 2022-07 | Confident Adaptive Language Modeling | s2cited:2612.20448 | metadata |  |
| 298 | 2208.04202 | 2022-08 | Analog Bits: Generating Discrete Data using Diffusion Models with Self-Conditioning | s2cited:2610.12495 | metadata |  |
| 299 | 2208.06835 | 2022-08 | Block Orthogonal Sparse Superposition Codes for Ultra-Reliable Low-Latency Communications | fresh6 | metadata |  |
| 300 | 2208.06916 | 2022-08 | Synthesis of Semantic Actions in Attribute Grammars | fresh6 | metadata |  |
| 301 | 2208.08942 | 2022-08 | Adaptive Re-Ranking with a Corpus Graph | s2cited:2611.38368 | metadata |  |
| 302 | 2209.00099 | 2022-08 | Efficient Methods for Natural Language Processing: A Survey | s2cited:2611.38368 | metadata |  |
| 303 | 2209.00610 | 2022-09 | Heterogeneous Graph Tree Networks | fresh6 | metadata |  |
| 304 | 2209.08326 | 2022-09 | Parameter-Efficient Conformers via Sharing Sparsely-Gated Experts for End-to-End Speech Recognition | moe | metadata |  |
| 305 | 2209.11895 | 2022-09 | In-context Learning and Induction Heads | s2cited:2612.24932 | metadata |  |
| 306 | 2210.01296 | 2022-10 | Recitation-Augmented Language Models | s2cited:2612.24932 | metadata |  |
| 307 | 2210.05168 | 2022-10 | LARF: Two-level Attention-based Random Forests with a Mixture of Contamination Models | fresh6 | metadata |  |
| 308 | 2210.07229 | 2022-10 | Mass-Editing Memory in a Transformer | s2cited:2612.13575 | metadata |  |
| 309 | 2210.09261 | 2022-10 | Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them | s2cited:2612.11533 | metadata |  |
| 310 | 2210.10495 | 2022-10 | ADPS: Asymmetric Distillation Post-Segmentation for Image Anomaly Detection | fresh6 | metadata |  |
| 311 | 2210.10634 | 2022-10 | RankT5: Fine-Tuning T5 for Text Ranking with Ranking Losses | s2cited:2611.38368 | metadata |  |
| 312 | 2210.11698 | 2022-10 | Learning Robust Dynamics through Variational Sparse Gating | moe | metadata |  |
| 313 | 2210.12353 | 2022-10 | Leveraging Large Language Models for Multiple Choice Question Answering | s2cited:2612.27951 | metadata |  |
| 314 | 2210.13938 | 2022-10 | Dual Mechanism Priming Effects in Hindi Word Order | fresh6 | metadata |  |
| 315 | 2210.15097 | 2022-10 | Contrastive Decoding: Open-ended Text Generation as Optimization | fresh6 | metadata |  |
| 316 | 2210.17323 | 2022-10 | GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | s2cited:2612.20456 | metadata |  |
| 317 | 2211.06493 | 2022-11 | Handling Trade-Offs in Speech Separation with Sparsely-Gated Mixture of Experts | moe | metadata |  |
| 318 | 2211.06862 | 2022-11 | WR-ONE2SET: Towards Well-Calibrated Keyphrase Generation | fresh6 | metadata |  |
| 319 | 2211.11501 | 2022-11 | DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation | s2cited:2612.20456 | metadata |  |
| 320 | 2211.17192 | 2022-11 | Fast Inference from Transformers via Speculative Decoding | s2cited:2612.11533 | metadata |  |
| 321 | 2212.09748 | 2022-12 | Scalable Diffusion Models with Transformers | s2cited:2612.01823 | metadata |  |
| 322 | 2301.00066 | 2022-12 | Memory Augmented Lookup Dictionary based Language Modeling for Automatic Speech Recognition | s2cited:2612.13575 | metadata |  |
| 323 | 2301.05062 | 2023-01 | Tracr: Compiled Transformers as a Laboratory for Interpretability | s2cited:2612.04520 | metadata |  |
| 324 | 2302.00093 | 2023-01 | Large Language Models Can Be Easily Distracted by Irrelevant Context | s2cited:2612.23653 | metadata |  |
| 325 | 2302.01318 | 2023-02 | Accelerating Large Language Model Decoding with Speculative Sampling | s2cited:2612.11533 | metadata |  |
| 326 | 2302.06675 | 2023-02 | Symbolic Discovery of Optimization Algorithms | s2cited:2612.13575 | metadata |  |
| 327 | 2302.07863 | 2023-02 | Speculative Decoding with Big Little Decoder | fresh6 | metadata |  |
| 328 | 2302.13971 | 2023-02 | LLaMA: Open and Efficient Foundation Language Models | cited:2608.06398 | metadata |  |
| 329 | 2303.03800 | 2023-03 | Lformer: Text-to-Image Generation with L-shape Block Parallel Decoding | fresh6 | metadata |  |
| 330 | 2303.06349 | 2023-03 | Resurrecting Recurrent Neural Networks for Long Sequences | s2cited:2611.32063 | metadata |  |
| 331 | 2303.06865 | 2023-03 | FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU | s2cited:2612.15197 | metadata |  |
| 332 | 2303.14770 | 2023-03 | Koala: An Index for Quantifying Overlaps with Pre-training Corpora | fresh6 | metadata |  |
| 333 | 2303.15540 | 2023-03 | Intel TDX Demystified: A Top-Down Approach | s2cited:2612.20456 | metadata |  |
| 334 | 2304.01373 | 2023-04 | Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling | s2cited:2611.20403 | metadata |  |
| 335 | 2304.04487 | 2023-04 | Inference with Reference: Lossless Acceleration of Large Language Models | s2cited:2612.24932 | metadata |  |
| 336 | 2304.08467 | 2023-04 | Learning to Compress Prompts with Gist Tokens | s2cited:2612.24932 | metadata |  |
| 337 | 2304.09433 | 2023-04 | Language Models Enable Simple Systems for Generating Structured Views of Heterogeneous Data Lakes | s2cited:2612.06276 | metadata |  |
| 338 | 2304.09542 | 2023-04 | Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents | s2cited:2611.38368 | metadata |  |
| 339 | 2304.13103 | 2023-04 | HyMo: Vulnerability Detection in Smart Contracts using a Novel Multi-Modal Hybrid Model | fresh6 | metadata |  |
| 340 | 2305.01210 | 2023-05 | Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Genera | s2cited:2612.13575 | metadata |  |
| 341 | 2305.02156 | 2023-05 | Zero-Shot Listwise Document Reranking with a Large Language Model | cited:2611.38368 | metadata |  |
| 342 | 2305.07185 | 2023-05 | MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers | cited:2608.06398 | metadata |  |
| 343 | 2305.07759 | 2023-05 | TinyStories: How Small Can Language Models Be and Still Speak Coherent English? | cited:2612.17062 | metadata |  |
| 344 | 2305.07901 | 2023-05 | Morpheus: Automated Safety Verification of Data-dependent Parser Combinator Programs | fresh6 | metadata |  |
| 345 | 2305.08322 | 2023-05 | C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models | s2cited:2612.00773 | metadata |  |
| 346 | 2305.09781 | 2023-05 | SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Veri | fresh6 | metadata |  |
| 347 | 2305.11627 | 2023-05 | LLM-Pruner: On the Structural Pruning of Large Language Models | s2cited:2612.20448 | metadata |  |
| 348 | 2305.12084 | 2023-05 | Revisiting Entropy Rate Constancy in Text | fresh6 | metadata |  |
| 349 | 2305.12102 | 2023-05 | Unified Embedding: Battle-Tested Feature Representations for Web-Scale ML Systems | s2cited:2612.13575 | metadata |  |
| 350 | 2305.13048 | 2023-05 | RWKV: Reinventing RNNs for the Transformer Era | s2cited:2612.26243 | metadata |  |
| 351 | 2305.13245 | 2023-05 | GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints | s2cited:2612.06276 | metadata |  |
| 352 | 2305.13971 | 2023-05 | Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning | fresh6 | metadata |  |
| 353 | 2305.17118 | 2023-05 | Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time | s2cited:2612.28739 | metadata |  |
| 354 | 2305.17304 | 2023-05 | External Language Model Integration for Factorized Neural Transducers | fresh6 | metadata |  |
| 355 | 2305.19466 | 2023-05 | The Impact of Positional Encoding on Length Generalization in Transformers | s2cited:2612.06276 | metadata |  |
| 356 | 2305.20050 | 2023-05 | Let's Verify Step by Step | s2cited:2612.13575 | metadata |  |
| 357 | 2306.03341 | 2023-06 | Inference-Time Intervention: Eliciting Truthful Answers from a Language Model | s2cited:2612.23653 | metadata |  |
| 358 | 2306.05685 | 2023-06 | Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena | s2cited:2612.11533 | metadata |  |
| 359 | 2306.07174 | 2023-06 | Augmenting Language Models with Long-Term Memory | s2cited:2612.24932 | metadata |  |
| 360 | 2306.14048 | 2023-06 | H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models | s2cited:2612.28739 | metadata |  |
| 361 | 2306.15006 | 2023-06 | DNABERT-2: Efficient Foundation Model and Benchmark For Multi-Species Genome | s2cited:2612.08990 | metadata |  |
| 362 | 2306.15595 | 2023-06 | Extending Context Window of Large Language Models via Positional Interpolation | s2cited:2612.18111 | metadata |  |
| 363 | 2307.03170 | 2023-07 | Focused Transformer: Contrastive Training for Context Scaling | s2cited:2612.24932 | metadata |  |
| 364 | 2307.03172 | 2023-07 | Lost in the Middle: How Language Models Use Long Contexts | s2cited:2612.23653 | metadata |  |
| 365 | 2307.06945 | 2023-07 | In-context Autoencoder for Context Compression in a Large Language Model | s2cited:2612.24932 | metadata |  |
| 366 | 2307.08621 | 2023-07 | Retentive Network: A Successor to Transformer for Large Language Models | s2cited:2612.28608 | metadata |  |
| 367 | 2307.08691 | 2023-07 | FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning | s2cited:2612.26243 | metadata |  |
| 368 | 2307.09288 | 2023-07 | Llama 2: Open Foundation and Fine-Tuned Chat Models | s2cited:2612.20448 | metadata |  |
| 369 | 2307.09458 | 2023-07 | Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla | s2cited:2612.27951 | metadata |  |
| 370 | 2307.14850 | 2023-07 | Turkish Native Language Identification V2 | fresh6 | metadata |  |
| 371 | 2308.00294 | 2023-08 | Patch Space Exploration using Static Analysis Feedback | fresh6 | metadata |  |
| 372 | 2308.07772 | 2023-08 | MOLE: MOdular Learning FramEwork via Mutual Information Maximization | fresh6 | metadata |  |
| 373 | 2308.10248 | 2023-08 | Steering Language Models With Activation Engineering | s2cited:2612.23653 | metadata |  |
| 374 | 2308.12066 | 2023-08 | Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference | s2cited:2612.20456 | metadata |  |
| 375 | 2308.14352 | 2023-08 | EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices | s2cited:2612.20456 | metadata |  |
| 376 | 2308.14508 | 2023-08 | LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding | s2cited:2612.28739 | metadata |  |
| 377 | 2308.15030 | 2023-08 | SwapMoE: Serving Off-the-shelf MoE-based Large Language Models with Tunable Memory Budget | s2cited:2612.20456 | metadata |  |
| 378 | 2308.16137 | 2023-08 | LM-Infinite: Zero-Shot Extreme Length Generalization for Large Language Models | s2cited:2612.01823 | metadata |  |
| 379 | 2309.00071 | 2023-08 | YaRN: Efficient Context Window Extension of Large Language Models | s2cited:2612.18111 | metadata |  |
| 380 | 2309.00135 | 2023-08 | Construction Grammar and Artificial Intelligence | fresh6 | metadata |  |
| 381 | 2309.03883 | 2023-09 | DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models | s2cited:2612.20448 | metadata |  |
| 382 | 2309.04255 | 2023-09 | LLMCad: Fast and Scalable On-device Large Language Model Inference | fresh6 | metadata |  |
| 383 | 2309.06180 | 2023-09 | Efficient Memory Management for Large Language Model Serving with PagedAttention | s2cited:2612.22714 | metadata |  |
| 384 | 2309.07597 | 2023-09 | C-Pack: Packed Resources For General Chinese Embeddings | s2cited:2611.38368 | metadata |  |
| 385 | 2309.10299 | 2023-09 | Using fine-tuning and min lookahead beam search to improve Whisper | fresh6 | metadata |  |
| 386 | 2309.10926 | 2023-09 | Semi-Autoregressive Streaming ASR With Label Context | fresh6 | metadata |  |
| 387 | 2309.12499 | 2023-09 | CodePlan: Repository-level Coding using LLMs and Planning | s2cited:2612.01823 | metadata |  |
| 388 | 2309.15088 | 2023-09 | RankVicuna: Zero-Shot Listwise Document Reranking with Open-Source Large Language Models | cited:2611.38368 | metadata |  |
| 389 | 2309.16042 | 2023-09 | Towards Best Practices of Activation Patching in Language Models: Metrics and Methods | s2cited:2612.28608 | metadata |  |
| 390 | 2309.16609 | 2023-09 | Qwen Technical Report | s2cited:2612.20456 | metadata |  |
| 391 | 2309.17453 | 2023-09 | Efficient Streaming Language Models with Attention Sinks | s2cited:2611.20403 | metadata |  |
| 392 | 2310.00867 | 2023-10 | Do Compressed LLMs Forget Knowledge? An Experimental Study with Practical Implications | s2cited:2612.27951 | metadata |  |
| 393 | 2310.01382 | 2023-10 | Compressing LLMs: The Truth is Rarely Pure and Never Simple | s2cited:2612.20448 | metadata |  |
| 394 | 2310.01405 | 2023-10 | Representation Engineering: A Top-Down Approach to AI Transparency | s2cited:2612.23653 | metadata |  |
| 395 | 2310.03693 | 2023-10 | Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To! | s2cited:2612.04520 | metadata |  |
| 396 | 2310.06770 | 2023-10 | SWE-bench: Can Language Models Resolve Real-World GitHub Issues? | s2cited:2611.03998 | metadata |  |
| 397 | 2310.06824 | 2023-10 | The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Dataset | s2cited:2612.23653 | metadata |  |
| 398 | 2310.06825 | 2023-10 | Mistral 7B | s2cited:2612.01823 | metadata |  |
| 399 | 2310.07152 | 2023-10 | No Privacy Left Outside: On the (In-)Security of TEE-Shielded DNN Partition for On-Device ML | s2cited:2612.20456 | metadata |  |
| 400 | 2310.10348 | 2023-10 | Attribution Patching Outperforms Automated Circuit Discovery | s2cited:2612.28608 | metadata |  |
| 401 | 2310.12072 | 2023-10 | SPEED: Speculative Pipelined Execution for Efficient Decoding | s2cited:2612.11533 | metadata |  |
| 402 | 2310.12670 | 2023-10 | Fault-Tolerant Hybrid-Parallel Training at Scale with Reliable and Efficient In-memory Checkpointing | fresh6 | metadata |  |
| 403 | 2310.15141 | 2023-10 | SpecTr: Fast Speculative Decoding via Optimal Transport | fresh6 | metadata |  |
| 404 | 2310.16834 | 2023-10 | Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution | s2cited:2610.12495 | metadata |  |
| 405 | 2310.17389 | 2023-10 | ToxicChat: Unveiling Hidden Challenges of Toxicity Detection in Real-World User-AI Conversation | s2cited:2612.20456 | metadata |  |
| 406 | 2311.00286 | 2023-11 | JADE: A Linguistics-based Safety Evaluation Platform for Large Language Models | fresh6 | metadata |  |
| 407 | 2311.05020 | 2023-11 | First Tragedy, then Parse: History Repeats Itself in the New Era of Large Language Models | fresh6 | metadata |  |
| 408 | 2311.05912 | 2023-11 | BPCoach: Exploring Hero Drafting in Professional MOBA Tournaments via Visual Analytics | fresh6 | metadata |  |
| 409 | 2311.12022 | 2023-11 | GPQA: A Graduate-Level Google-Proof Q&A Benchmark | s2cited:2612.22714 | metadata |  |
| 410 | 2311.15077 | 2023-11 | Multilingual self-supervised speech representations improve the speech recognition of low-resource African lan | fresh6 | metadata |  |
| 411 | 2311.16258 | 2023-11 | An Exploration of Left-Corner Transformations | fresh6 | metadata |  |
| 412 | 2311.17401 | 2023-11 | Gene-MOE: A sparsely gated prognosis and classification framework exploiting pan-cancer genomic information | moe | metadata |  |
| 413 | 2311.17982 | 2023-11 | VBench: Comprehensive Benchmark Suite for Video Generative Models | s2cited:2612.01823 | metadata |  |
| 414 | 2311.18677 | 2023-11 | Splitwise: Efficient generative LLM inference using phase splitting | s2cited:2612.15197 | metadata |  |
| 415 | 2312.00752 | 2023-12 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | s2cited:2612.26243 | metadata |  |
| 416 | 2312.02724 | 2023-12 | RankZephyr: Effective and Robust Zero-Shot Listwise Reranking is a Breeze! | cited:2611.38368 | metadata |  |
| 417 | 2312.04234 | 2023-12 | Graph Convolutions Enrich the Self-Attention in Transformers! | s2cited:2611.20403 | metadata |  |
| 418 | 2312.04927 | 2023-12 | Zoology: Measuring and Improving Recall in Efficient Language Models | s2cited:2612.28608 | metadata |  |
| 419 | 2312.04985 | 2023-12 | SparQ Attention: Bandwidth-Efficient LLM Inference | s2cited:2612.01823 | metadata |  |
| 420 | 2312.06635 | 2023-12 | Gated Linear Attention Transformers with Hardware-Efficient Training | s2cited:2612.26243 | metadata |  |
| 421 | 2312.06681 | 2023-12 | Steering Llama 2 via Contrastive Activation Addition | s2cited:2612.23653 | metadata |  |
| 422 | 2312.07104 | 2023-12 | SGLang: Efficient Execution of Structured Language Model Programs | s2cited:2612.28739 | metadata |  |
| 423 | 2312.07636 | 2023-12 | Go beyond End-to-End Training: Boosting Greedy Local Learning with Context Supply | fresh6 | metadata |  |
| 424 | 2312.12728 | 2023-12 | Lookahead: An Inference Acceleration Framework for Large Language Model with Lossless Generation Accuracy | s2cited:2612.11533 | metadata |  |
| 425 | 2312.14557 | 2023-12 | Aurora:Activating Chinese chat capability for Mixtral-8x7B sparse Mixture-of-Experts through Instruction-Tunin | moe | metadata |  |
| 426 | 2312.16903 | 2023-12 | Spike No More: Stabilizing the Pre-training of Large Language Models | s2cited:2612.13575 | metadata |  |
| 427 | 2312.17238 | 2023-12 | Fast Inference of Mixture-of-Experts Language Models with Offloading | s2cited:2612.20456 | metadata |  |
| 428 | 2312.17484 | 2023-12 | Truth Forest: Toward Multi-Scale Truthfulness in Large Language Models through Intervention without Tuning | s2cited:2612.23653 | metadata |  |
| 429 | 2401.00396 | 2023-12 | RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models | s2cited:2612.23653 | metadata |  |
| 430 | 2401.01325 | 2024-01 | LLM Maybe LongLM: Self-Extend LLM Context Window Without Tuning | s2cited:2612.18111 | metadata |  |
| 431 | 2401.04088 | 2024-01 | Mixtral of Experts | moe | metadata |  |
| 432 | 2401.05566 | 2024-01 | Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training | s2cited:2612.04520 | metadata |  |
| 433 | 2401.06066 | 2024-01 | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models | cited:2608.06398 | metadata |  |
| 434 | 2401.06706 | 2024-01 | Multi-Candidate Speculative Decoding | fresh6 | metadata |  |
| 435 | 2401.09220 | 2024-01 | UniVIE: A Unified Label Space Approach to Visual Information Extraction from Form-like Documents | fresh6 | metadata |  |
| 436 | 2401.09670 | 2024-01 | DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving | s2cited:2612.15197 | metadata |  |
| 437 | 2401.10774 | 2024-01 | Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads | s2cited:2612.11533 | metadata |  |
| 438 | 2401.12973 | 2024-01 | In-Context Language Learning: Architectures and Algorithms | fresh6 | metadata |  |
| 439 | 2401.13660 | 2024-01 | MambaByte: Token-free Selective State Space Model | cited:2608.06398 | metadata |  |
| 440 | 2401.15024 | 2024-01 | SliceGPT: Compress Large Language Models by Deleting Rows and Columns | s2cited:2612.04520 | metadata |  |
| 441 | 2401.17377 | 2024-01 | Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens | fresh6 | metadata |  |
| 442 | 2401.18079 | 2024-01 | KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization | s2cited:2612.22714 | metadata |  |
| 443 | 2402.01032 | 2024-02 | Repeat After Me: Transformers are Better than State Space Models at Copying | s2cited:2612.06276 | metadata |  |
| 444 | 2402.01825 | 2024-02 | Fractal Patterns May Illuminate the Success of Next-Token Prediction | fresh6 | metadata |  |
| 445 | 2402.02057 | 2024-02 | Break the Sequential Dependency of LLM Inference Using Lookahead Decoding | fresh6 | metadata |  |
| 446 | 2402.02750 | 2024-02 | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | s2cited:2612.22714 | metadata |  |
| 447 | 2402.03170 | 2024-02 | Is Mamba Capable of In-Context Learning? | s2cited:2611.32063 | metadata |  |
| 448 | 2402.03216 | 2024-02 | M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge  | s2cited:2611.38368 | metadata |  |
| 449 | 2402.03300 | 2024-02 | DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | s2cited:2611.03998 | metadata |  |
| 450 | 2402.04248 | 2024-02 | Can Mamba Learn How to Learn? A Comparative Study on In-Context Learning Tasks | s2cited:2611.32063 | metadata |  |
| 451 | 2402.04347 | 2024-02 | The Hedgehog & the Porcupine: Expressive Linear Attentions with Softmax Mimicry | s2cited:2612.06276 | metadata |  |
| 452 | 2402.04617 | 2024-02 | InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory | s2cited:2612.01823 | metadata |  |
| 453 | 2402.04624 | 2024-02 | MEMORYLLM: Towards Self-Updatable Large Language Models | s2cited:2612.24932 | metadata |  |
| 454 | 2402.07033 | 2024-02 | Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models | s2cited:2612.20456 | metadata |  |
| 455 | 2402.07871 | 2024-02 | Scaling Laws for Fine-Grained Mixture of Experts | s2cited:2612.13575 | metadata |  |
| 456 | 2402.09025 | 2024-02 | SLEB: Streamlining LLMs through Redundancy Verification and Elimination of Transformer Blocks | s2cited:2612.20448 | metadata |  |
| 457 | 2402.09221 | 2024-02 | Spectral Filters, Dark Signals, and Attention Sinks | s2cited:2612.04520 | metadata |  |
| 458 | 2402.11131 | 2024-02 | Speculative Streaming: Fast LLM Inference without Auxiliary Models | fresh6 | metadata |  |
| 459 | 2402.12374 | 2024-02 | Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding | fresh6 | metadata |  |
| 460 | 2402.13485 | 2024-02 | ProPD: Dynamic Token Tree Pruning and Generation for LLM Parallel Decoding | fresh6 | metadata |  |
| 461 | 2402.13718 | 2024-02 | $\infty$Bench: Extending Long Context Evaluation Beyond 100K Tokens | s2cited:2612.22714 | metadata |  |
| 462 | 2402.13753 | 2024-02 | LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens | s2cited:2612.18111 | metadata |  |
| 463 | 2402.14160 | 2024-02 | Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement | fresh6 | metadata |  |
| 464 | 2402.14290 | 2024-02 | CEV-LM: Controlled Edit Vector Language Model for Shaping Natural Language Generations | fresh6 | metadata |  |
| 465 | 2402.14843 | 2024-02 | Text Diffusion with Reinforced Conditioning | fresh6 | metadata |  |
| 466 | 2402.14874 | 2024-02 | Distillation Contrastive Decoding: Improving LLMs Reasoning with Contrastive Decoding and Distillation | fresh6 | metadata |  |
| 467 | 2402.14905 | 2024-02 | MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases | s2cited:2610.12495 | metadata |  |
| 468 | 2402.17177 | 2024-02 | Sora: A Review on Background, Technology, Limitations, and Opportunities of Large Vision Models | s2cited:2612.01823 | metadata |  |
| 469 | 2402.17318 | 2024-02 | Scaling Supervised Local Learning with Augmented Auxiliary Networks | fresh6 | metadata |  |
| 470 | 2402.17463 | 2024-02 | Training-Free Long-Context Scaling of Large Language Models | s2cited:2612.18111 | metadata |  |
| 471 | 2402.17753 | 2024-02 | Evaluating Very Long-Term Conversational Memory of LLM Agents | s2cited:2612.24932 | metadata |  |
| 472 | 2402.17762 | 2024-02 | Massive Activations in Large Language Models | s2cited:2611.20403 | metadata |  |
| 473 | 2402.17811 | 2024-02 | TruthX: Alleviating Hallucinations by Editing Large Language Models in Truthful Space | s2cited:2612.23653 | metadata |  |
| 474 | 2402.18668 | 2024-02 | Simple linear attention language models balance the recall-throughput tradeoff | s2cited:2612.06276 | metadata |  |
| 475 | 2402.19097 | 2024-02 | TEncDM: Understanding the Properties of the Diffusion Model in the Space of Language Model Encodings | fresh6 | metadata |  |
| 476 | 2402.19427 | 2024-02 | Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models | s2cited:2612.18111 | metadata |  |
| 477 | 2403.06988 | 2024-02 | Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation | fresh6 | metadata |  |
| 478 | 2403.00745 | 2024-03 | AtP*: An efficient and scalable method for localizing LLM behaviour to components | s2cited:2612.28608 | metadata |  |
| 479 | 2403.01590 | 2024-03 | The Hidden Attention of Mamba Models | s2cited:2612.28608 | metadata |  |
| 480 | 2403.01851 | 2024-03 | Rethinking LLM Language Adaptation: A Case Study on Chinese Mixtral | moe | metadata |  |
| 481 | 2403.02310 | 2024-03 | Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve | s2cited:2612.15197 | metadata |  |
| 482 | 2403.03853 | 2024-03 | ShortGPT: Layers in Large Language Models are More Redundant Than You Expect | s2cited:2612.20448 | metadata |  |
| 483 | 2403.07378 | 2024-03 | SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression | s2cited:2612.04520 | metadata |  |
| 484 | 2403.07449 | 2024-03 | Single-Switch Transformer-less Power Supply for Low Temperature Plasma Jet -- 3.3 kV SiC MOSFET opportunities | moe | metadata |  |
| 485 | 2403.07974 | 2024-03 | LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code | s2cited:2612.22714 | metadata |  |
| 486 | 2403.09919 | 2024-03 | Recurrent Drafter for Fast Speculative Decoding in Large Language Models | fresh6 | metadata |  |
| 487 | 2403.17240 | 2024-03 | The Role of $n$-gram Smoothing in the Age of Neural Networks | fresh6 | metadata |  |
| 488 | 2403.17887 | 2024-03 | The Unreasonable Ineffectiveness of the Deeper Layers | s2cited:2612.20448 | metadata |  |
| 489 | 2403.18327 | 2024-03 | $\forall$uto$\exists$val: Autonomous Assessment of LLMs in Formal Synthesis and Interpretation Tasks | fresh6 | metadata |  |
| 490 | 2403.19708 | 2024-03 | Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention | s2cited:2612.15197 | metadata |  |
| 491 | 2403.19887 | 2024-03 | Jamba: A Hybrid Transformer-Mamba Language Model | s2cited:2612.06276 | metadata |  |
| 492 | 2404.00242 | 2024-03 | DeFT: Decoding with Flash Tree-attention for Efficient Tree-structured LLM Inference | fresh6 | metadata |  |
| 493 | 2404.00269 | 2024-03 | IPoD: Implicit Field Learning with Point Diffusion for Generalizable 3D Object Reconstruction from Single RGB- | fresh6 | metadata |  |
| 494 | 2404.02258 | 2024-04 | Mixture-of-Depths: Dynamically allocating compute in transformer-based language models | s2cited:2612.06276 | metadata |  |
| 495 | 2404.04629 | 2024-04 | DifFUSER: Diffusion Model for Robust Multi-Sensor Fusion in 3D Object Detection and BEV Segmentation | fresh6 | metadata |  |
| 496 | 2404.06395 | 2024-04 | MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies | s2cited:2612.13575 | metadata |  |
| 497 | 2404.06654 | 2024-04 | RULER: What's the Real Context Size of Your Long-Context Language Models? | s2cited:2612.06276 | metadata |  |
| 498 | 2404.07839 | 2024-04 | RecurrentGemma: Moving Past Transformers for Efficient Open Language Models | s2cited:2612.18111 | metadata |  |
| 499 | 2404.07904 | 2024-04 | HGRN2: Gated Linear RNNs with State Expansion | s2cited:2612.28608 | metadata |  |
| 500 | 2404.08698 | 2024-04 | Lossless Acceleration of Large Language Model via Adaptive N-gram Parallel Decoding | fresh6 | metadata |  |
| 501 | 2404.08819 | 2024-04 | The Illusion of State in State-Space Models | s2cited:2611.32063 | metadata |  |
| 502 | 2404.09221 | 2024-04 | Exploring and Improving Drafts in Blockwise Parallel Decoding | fresh6 | metadata |  |
| 503 | 2404.10763 | 2024-04 | LaDiC: Are Diffusion Models Really Inferior to Autoregressive Counterparts for Image-to-Text Generation? | fresh6 | metadata |  |
| 504 | 2404.12022 | 2024-04 | Parallel Decoding via Hidden Transfer for Lossless Large Language Model Acceleration | fresh6 | metadata |  |
| 505 | 2404.12224 | 2024-04 | Length Generalization of Causal Transformers without Position Encoding | s2cited:2612.18111 | metadata |  |
| 506 | 2404.14408 | 2024-04 | SpaceByte: Towards Deleting Tokenization from Large Language Modeling | cited:2608.06398 | metadata |  |
| 507 | 2404.14469 | 2024-04 | SnapKV: LLM Knows What You are Looking for Before Generation | s2cited:2612.28608 | metadata |  |
| 508 | 2404.16710 | 2024-04 | LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding | s2cited:2612.11533 | metadata |  |
| 509 | 2404.18185 | 2024-04 | Ranked List Truncation for Large Language Model-based Re-Ranking | s2cited:2611.38368 | metadata |  |
| 510 | 2404.19124 | 2024-04 | Accelerating Production LLMs with Combined Token/Embedding Speculators | fresh6 | metadata |  |
| 511 | 2404.19317 | 2024-04 | Revisiting N-Gram Models: Their Impact in Modern Neural Networks for Handwritten Text Recognition | fresh6 | metadata |  |
| 512 | 2404.19737 | 2024-04 | Better & Faster Large Language Models via Multi-token Prediction | s2cited:2612.11533 | metadata |  |
| 513 | 2405.03917 | 2024-05 | KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization | s2cited:2612.22714 | metadata |  |
| 514 | 2405.04434 | 2024-05 | DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model | s2cited:2612.06276 | metadata |  |
| 515 | 2405.04437 | 2024-05 | vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention | s2cited:2612.15197 | metadata |  |
| 516 | 2405.05254 | 2024-05 | You Only Cache Once: Decoder-Decoder Architectures for Language Models | s2cited:2612.06276 | metadata |  |
| 517 | 2405.08944 | 2024-05 | Challenges in Deploying Long-Context Transformers: A Theoretical Peak Performance Analysis | s2cited:2612.01823 | metadata |  |
| 518 | 2405.14256 | 2024-05 | ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification | s2cited:2612.28739 | metadata |  |
| 519 | 2405.14355 | 2024-05 | Retrieval-Augmented Mining of Temporal Logic Specifications from Data | fresh6 | metadata |  |
| 520 | 2405.15682 | 2024-05 | The Road Less Scheduled | s2cited:2611.32063 | metadata |  |
| 521 | 2405.16504 | 2024-05 | Explaining Modern Gated-Linear RNNs via a Unified Implicit Attention Formulation | s2cited:2612.28608 | metadata |  |
| 522 | 2405.16712 | 2024-05 | Zamba: A Compact 7B SSM Hybrid Model | s2cited:2612.06276 | metadata |  |
| 523 | 2405.17820 | 2024-05 | Don't Miss the Forest for the Trees: Attentional Vision Calibration for Large Vision Language Models | fresh6 | metadata |  |
| 524 | 2405.18400 | 2024-05 | Superposed Decoding: Multiple Generations from a Single Autoregressive Inference Pass | fresh6 | metadata |  |
| 525 | 2405.21047 | 2024-05 | Grammar-Aligned Decoding | fresh6 | metadata |  |
| 526 | 2405.21060 | 2024-05 | Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality | s2cited:2612.13575 | metadata |  |
| 527 | 2407.00023 | 2024-05 | Preble: Efficient Distributed Prompt Scheduling for LLM Serving | s2cited:2612.15197 | metadata |  |
| 528 | 2406.00839 | 2024-06 | FOCUS: Forging Originality through Contrastive Use in Self-Plagiarism for Language Models | fresh6 | metadata |  |
| 529 | 2406.01574 | 2024-06 | MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark | s2cited:2612.13575 | metadata |  |
| 530 | 2406.02332 | 2024-06 | Extended Mind Transformers | s2cited:2612.24932 | metadata |  |
| 531 | 2406.03184 | 2024-06 | Ouroboros3D: Image-to-3D Generation via 3D-aware Recursive Diffusion | fresh6 | metadata |  |
| 532 | 2406.03243 | 2024-06 | Llumnix: Dynamic Scheduling for Large Language Model Serving | s2cited:2612.15197 | metadata |  |
| 533 | 2406.05222 | 2024-06 | Towards Interpretable Deep Local Learning with Successive Gradient Reconciliation | fresh6 | metadata |  |
| 534 | 2406.06484 | 2024-06 | Parallelizing Linear Transformers with the Delta Rule over Sequence Length | s2cited:2612.24932 | metadata |  |
| 535 | 2406.07522 | 2024-06 | Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling | s2cited:2612.06276 | metadata |  |
| 536 | 2406.07524 | 2024-06 | Simple and Effective Masked Diffusion Language Models | fresh6 | metadata |  |
| 537 | 2406.07887 | 2024-06 | An Empirical Study of Mamba-based Language Models | s2cited:2612.25687 | metadata |  |
| 538 | 2406.08446 | 2024-06 | OLMES: A Standard for Language Model Evaluations | s2cited:2612.27951 | metadata |  |
| 539 | 2406.10149 | 2024-06 | BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack | s2cited:2612.06276 | metadata |  |
| 540 | 2406.10774 | 2024-06 | Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference | s2cited:2612.01823 | metadata |  |
| 541 | 2406.14528 | 2024-06 | DeciMamba: Exploring the Length Extrapolation Potential of Mamba | s2cited:2612.18111 | metadata |  |
| 542 | 2406.16508 | 2024-06 | Large Vocabulary Size Improves Large Language Models | s2cited:2612.13575 | metadata |  |
| 543 | 2406.16633 | 2024-06 | MLAAN: Scaling Supervised Local Learning with Multilaminar Leap Augmented Auxiliary Network | fresh6 | metadata |  |
| 544 | 2406.17276 | 2024-06 | OPT-Tree: Speculative Decoding with Adaptive Draft Tree Structure | fresh6 | metadata |  |
| 545 | 2406.17530 | 2024-06 | Point Tree Transformer for Point Cloud Registration | fresh6 | metadata |  |
| 546 | 2406.17557 | 2024-06 | The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale | s2cited:2608.06398 | metadata |  |
| 547 | 2406.19707 | 2024-06 | InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management | s2cited:2612.15197 | metadata |  |
| 548 | 2407.12034 | 2024-06 | Understanding Transformers via N-gram Statistics | s2cited:2612.13575 | metadata |  |
| 549 | 2407.02490 | 2024-07 | MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention | s2cited:2612.01823 | metadata |  |
| 550 | 2407.03203 | 2024-07 | TheoremLlama: Transforming General-Purpose LLMs into Lean4 Experts | fresh6 | metadata |  |
| 551 | 2407.04153 | 2024-07 | Mixture of A Million Experts | s2cited:2612.13575 | metadata |  |
| 552 | 2407.04620 | 2024-07 | Learning to (Learn at Test Time): RNNs with Expressive Hidden States | s2cited:2612.24932 | metadata |  |
| 553 | 2407.05193 | 2024-07 | CBM: Curriculum by Masking | fresh6 | metadata |  |
| 554 | 2407.05483 | 2024-07 | Just read twice: closing the recall gap for recurrent language models | s2cited:2612.28739 | metadata |  |
| 555 | 2407.07606 | 2024-07 | The Computational Learning of Construction Grammars: State of the Art and Prospective Roadmap | fresh6 | metadata |  |
| 556 | 2407.08608 | 2024-07 | FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision | s2cited:2612.01823 | metadata |  |
| 557 | 2407.09298 | 2024-07 | Transformer Layers as Painters | s2cited:2612.20448 | metadata |  |
| 558 | 2407.10671 | 2024-07 | Qwen2 Technical Report | s2cited:2610.12495 | metadata |  |
| 559 | 2407.10795 | 2024-07 | Multilingual Contrastive Decoding via Language-Agnostic Layers Skipping | fresh6 | metadata |  |
| 560 | 2407.11550 | 2024-07 | Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference | s2cited:2612.06276 | metadata |  |
| 561 | 2407.13623 | 2024-07 | Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies | s2cited:2612.13575 | metadata |  |
| 562 | 2407.14622 | 2024-07 | BOND: Aligning LLMs with Best-of-N Distillation | fresh6 | metadata |  |
| 563 | 2407.14985 | 2024-07 | Generalization v.s. Memorization: Tracing Language Models' Capabilities Back to Pretraining Data | fresh6 | metadata |  |
| 564 | 2407.15018 | 2024-07 | Answer, Assemble, Ace: Understanding How LMs Answer Multiple Choice Questions | s2cited:2612.27951 | metadata |  |
| 565 | 2407.16182 | 2024-07 | No Re-Train, More Gain: Upgrading Backbones with Diffusion model for Pixel-Wise and Weakly-Supervised Few-Shot | fresh6 | metadata |  |
| 566 | 2407.16286 | 2024-07 | A deeper look at depth pruning of LLMs | s2cited:2612.27951 | metadata |  |
| 567 | 2407.18921 | 2024-07 | Mobile Edge Intelligence for Large Language Models: A Contemporary Survey | s2cited:2612.20456 | metadata |  |
| 568 | 2407.21046 | 2024-07 | Promises and Pitfalls of Generative Masked Language Modeling: Theoretical Framework and Practical Guidelines | fresh6 | metadata |  |
| 569 | 2407.21118 | 2024-07 | Palu: Compressing KV-Cache with Low-Rank Projection | s2cited:2612.28739 | metadata |  |
| 570 | 2407.21783 | 2024-07 | The Llama 3 Herd of Models | cited:2608.06398 | metadata |  |
| 571 | 2408.00118 | 2024-07 | Gemma 2: Improving Open Language Models at a Practical Size | s2cited:2612.23653 | metadata |  |
| 572 | 2408.04093 | 2024-08 | Tree Attention: Topology-aware Decoding for Long-Context Attention on GPU clusters | fresh6 | metadata |  |
| 573 | 2408.04678 | 2024-08 | CREST: Effectively Compacting a Datastore For Retrieval-Based Speculative Decoding | fresh6 | metadata |  |
| 574 | 2408.05646 | 2024-08 | Eigen Attention: Attention in Low-Rank Space for KV Cache Compression | s2cited:2612.28739 | metadata |  |
| 575 | 2408.08696 | 2024-08 | Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling | fresh6 | metadata |  |
| 576 | 2408.08769 | 2024-08 | Lower Layers Matter: Alleviating Hallucination via Multi-Layer Fusion Contrastive Decoding with Truthfulness R | fresh6 | metadata |  |
| 577 | 2408.10189 | 2024-08 | Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models | s2cited:2612.06276 | metadata |  |
| 578 | 2408.10284 | 2024-08 | AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference | s2cited:2612.20456 | metadata |  |
| 579 | 2408.11815 | 2024-08 | Great Memory, Shallow Reasoning: Limits of $k$NN-LMs | s2cited:2612.24932 | metadata |  |
| 580 | 2408.15237 | 2024-08 | The Mamba in the Llama: Distilling and Accelerating Hybrid Models | s2cited:2612.18111 | metadata |  |
| 581 | 2409.02060 | 2024-09 | OLMoE: Open Mixture-of-Experts Language Models | s2cited:2608.06398 | metadata |  |
| 582 | 2409.04431 | 2024-09 | Theory, Analysis, and Best Practices for Sigmoid Self-Attention | s2cited:2611.20403 | metadata |  |
| 583 | 2409.10644 | 2024-09 | Improving Multi-candidate Speculative Decoding | fresh6 | metadata |  |
| 584 | 2409.14107 | 2024-09 | Routing in Sparsely-gated Language Models responds to Context | moe | metadata |  |
| 585 | 2410.01820 | 2024-09 | PixelBytes: Catching Unified Representation for Multimodal Generation | s2cited:2610.12495 | metadata |  |
| 586 | 2410.03727 | 2024-09 | FaithEval: Can Your Language Model Stay Faithful to Context, Even If "The Moon is Made of Marshmallows" | s2cited:2612.23653 | metadata |  |
| 587 | 2410.01131 | 2024-10 | nGPT: Normalized Transformer with Representation Learning on the Hypersphere | s2cited:2611.03998 | metadata |  |
| 588 | 2410.02343 | 2024-10 | Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models | s2cited:2612.27951 | metadata |  |
| 589 | 2410.02597 | 2024-10 | HAINAN: Fast and Accurate Transducer for Hybrid-Autoregressive ASR | fresh6 | metadata |  |
| 590 | 2410.02694 | 2024-10 | HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly | s2cited:2612.18111 | metadata |  |
| 591 | 2410.02707 | 2024-10 | LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations | s2cited:2612.23653 | metadata |  |
| 592 | 2410.03111 | 2024-10 | LoRC: Low-Rank Compression for LLMs KV Cache with a Progressive Compression Strategy | s2cited:2612.28739 | metadata |  |
| 593 | 2410.03608 | 2024-10 | TICKing All the Boxes: Generated Checklists Improve LLM Evaluation and Generation | fresh6 | metadata |  |
| 594 | 2410.06270 | 2024-10 | Mixture Compressor for Mixture-of-Experts LLMs Gains More | s2cited:2612.20456 | metadata |  |
| 595 | 2410.06916 | 2024-10 | SWIFT: On-the-Fly Self-Speculative Decoding for LLM Inference Acceleration | s2cited:2612.11533 | metadata |  |
| 596 | 2410.07145 | 2024-10 | Stuffed Mamba: Oversized States Lead to the Inability to Forget | s2cited:2612.18111 | metadata |  |
| 597 | 2410.10781 | 2024-10 | When Attention Sink Emerges in Language Models: An Empirical View | s2cited:2611.20403 | metadata |  |
| 598 | 2410.10819 | 2024-10 | DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads | s2cited:2612.06276 | metadata |  |
| 599 | 2410.11744 | 2024-10 | DySpec: Faster Speculative Decoding with Dynamic Token Tree Structure | fresh6 | metadata |  |
| 600 | 2410.14731 | 2024-10 | MatryoshkaKV: Adaptive KV Compression via Trainable Orthogonal Projection | s2cited:2612.28739 | metadata |  |
| 601 | 2410.15999 | 2024-10 | Steering Knowledge Selection Behaviours in LLMs via SAE-Based Representation Engineering | s2cited:2612.23653 | metadata |  |
| 602 | 2410.16119 | 2024-10 | SeaDAG: Semi-autoregressive Diffusion for Conditional Directed Acyclic Graph Generation | fresh6 | metadata |  |
| 603 | 2410.18077 | 2024-10 | ALTA: Compiler-Based Analysis of Transformers | s2cited:2612.04520 | metadata |  |
| 604 | 2410.19133 | 2024-10 | Hybrid Preferences: Learning to Route Instances for Human vs. AI Feedback | fresh6 | metadata |  |
| 605 | 2410.20727 | 2024-10 | Faster WIND: Accelerating Iterative Best-of-$N$ Distillation for LLM Alignment | fresh6 | metadata |  |
| 606 | 2410.20771 | 2024-10 | MrT5: Dynamic Token Merging for Efficient Byte-level Language Models | fresh6 | metadata |  |
| 607 | 2410.21465 | 2024-10 | ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference | s2cited:2612.15197 | metadata |  |
| 608 | 2411.01264 | 2024-11 | An Innovative CGL-MHA Model for Sarcasm Sentiment Recognition Using the MindSpore Framework | fresh6 | metadata |  |
| 609 | 2411.01610 | 2024-11 | Explaining and Improving Contrastive Decoding by Extrapolating the Probabilities of a Huge and Hypothetical LM | fresh6 | metadata |  |
| 610 | 2411.03533 | 2024-11 | Shared Memory-Aware Latency-Sensitive Message Aggregation for Fine-Grained Communication | fresh6 | metadata |  |
| 611 | 2411.03786 | 2024-11 | The N-Grammys: Accelerating Autoregressive Inference with Learning-Free Batched Speculation | fresh6 | metadata |  |
| 612 | 2411.04649 | 2024-11 | DISCO: DISCovering Overfittings as Causal Rules for Text Classification Models | fresh6 | metadata |  |
| 613 | 2411.05679 | 2024-11 | Tell What You Hear From What You See -- Video to Audio Generation Through Text | fresh6 | metadata |  |
| 614 | 2411.05894 | 2024-11 | SSSD: Simply-Scalable Speculative Decoding | fresh6 | metadata |  |
| 615 | 2411.07191 | 2024-11 | The Super Weight in Large Language Models | s2cited:2611.20403 | metadata |  |
| 616 | 2411.10666 | 2024-11 | SAM Decoding: Speculative Decoding via Suffix Automaton | fresh6 | metadata |  |
| 617 | 2411.12364 | 2024-11 | Ultra-Sparse Memory Network | s2cited:2612.13575 | metadata |  |
| 618 | 2411.12537 | 2024-11 | Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues | s2cited:2611.32063 | metadata |  |
| 619 | 2411.15242 | 2024-11 | The Zamba2 Suite: Technical Report | s2cited:2612.18111 | metadata |  |
| 620 | 2411.15558 | 2024-11 | Reassessing Layer Pruning in LLMs: New Insights and Methods | s2cited:2612.27951 | metadata |  |
| 621 | 2412.03603 | 2024-12 | HunyuanVideo: A Systematic Framework For Large Video Generative Models | s2cited:2612.01823 | metadata |  |
| 622 | 2412.06163 | 2024-12 | ASGDiffusion: Parallel High-Resolution Generation with Asynchronous Structure Guidance | fresh6 | metadata |  |
| 623 | 2412.06464 | 2024-12 | Gated Delta Networks: Improving Mamba2 with Delta Rule | s2cited:2612.24932 | metadata |  |
| 624 | 2412.07097 | 2024-12 | On Evaluating the Durability of Safeguards for Open-Weight LLMs | s2cited:2612.04520 | metadata |  |
| 625 | 2412.09764 | 2024-12 | Memory Layers at Scale | s2cited:2612.13575 | metadata |  |
| 626 | 2412.09871 | 2024-12 | Byte Latent Transformer: Patches Scale Better Than Tokens | cited:2608.06398 | metadata |  |
| 627 | 2412.10418 | 2024-12 | Constrained Decoding with Speculative Lookaheads | fresh6 | metadata |  |
| 628 | 2412.11439 | 2024-12 | Sampling Out-of-Distribution Chemical Spaces via Bayesian Flow | fresh6 | metadata |  |
| 629 | 2412.12639 | 2024-12 | Falcon: Faster and Parallel Inference of Large Language Models through Enhanced Semi-Autoregressive Drafting a | fresh6 | metadata |  |
| 630 | 2412.15115 | 2024-12 | Qwen2.5 Technical Report | cited:2608.06398 | metadata |  |
| 631 | 2412.15285 | 2024-12 | Maximize Your Data's Potential: Enhancing LLM Accuracy with Two-Phase Pretraining | s2cited:2611.03998 | metadata |  |
| 632 | 2412.19437 | 2024-12 | DeepSeek-V3 Technical Report | cited:2608.06398 | metadata |  |
| 633 | 2501.00656 | 2024-12 | 2 OLMo 2 Furious | cited:2608.06398 | metadata |  |
| 634 | 2501.00663 | 2024-12 | Titans: Learning to Memorize at Test Time | s2cited:2612.24932 | metadata |  |
| 635 | 2501.01005 | 2025-01 | FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving | s2cited:2612.15197 | metadata |  |
| 636 | 2501.03826 | 2025-01 | Investigating the Impact of Data Selection Strategies on Language Model Performance | fresh6 | metadata |  |
| 637 | 2501.10868 | 2025-01 | JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models | fresh6 | metadata |  |
| 638 | 2501.12370 | 2025-01 | Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for Mixture-of-Experts Language Models | s2cited:2612.13575 | metadata |  |
| 639 | 2501.12948 | 2025-01 | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | s2cited:2612.22714 | metadata |  |
| 640 | 2501.16975 | 2025-01 | Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling | s2cited:2612.13575 | metadata |  |
| 641 | 2501.18795 | 2025-01 | Rope to Nope and Back Again: A New Hybrid Attention Strategy | s2cited:2612.18111 | metadata |  |
| 642 | 2501.19399 | 2025-01 | Scalable-Softmax Is Superior for Attention | s2cited:2612.18111 | metadata |  |
| 643 | 2502.01090 | 2025-02 | Classic4Children: Adapting Chinese Literary Classics for Children with Large Language Model | fresh6 | metadata |  |
| 644 | 2502.01637 | 2025-02 | Scaling Embedding Layers in Language Models | s2cited:2612.13575 | metadata |  |
| 645 | 2502.02040 | 2025-02 | M2R2: Mixture of Multi-Rate Residuals for Efficient Transformer Inference | fresh6 | metadata |  |
| 646 | 2502.02737 | 2025-02 | SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model | s2cited:2610.12495 | metadata |  |
| 647 | 2502.04420 | 2025-02 | KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless  | s2cited:2612.22714 | metadata |  |
| 648 | 2502.05111 | 2025-02 | Flexible and Efficient Grammar-Constrained Decoding | fresh6 | metadata |  |
| 649 | 2502.05171 | 2025-02 | Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach | s2cited:2612.11533 | metadata |  |
| 650 | 2502.05172 | 2025-02 | Joint MoE Scaling Laws: Mixture of Experts Can Be Memory Efficient | s2cited:2610.12495 | metadata |  |
| 651 | 2502.05947 | 2025-02 | Acceleration Multiple Heads Decoding for LLM via Dynamic Tree Attention | fresh6 | metadata |  |
| 652 | 2502.06282 | 2025-02 | Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE | fresh6 | metadata |  |
| 653 | 2502.06781 | 2025-02 | Exploring the Limit of Outcome Reward for Learning Mathematical Reasoning | fresh6 | metadata |  |
| 654 | 2502.07737 | 2025-02 | Next Block Prediction: Video Generation via Semi-Autoregressive Modeling | fresh6 | metadata |  |
| 655 | 2502.09218 | 2025-02 | Data2Concept2Text: An Explainable Multilingual Framework for Data Analysis Narration | fresh6 | metadata |  |
| 656 | 2502.09992 | 2025-02 | Large Language Diffusion Models | s2cited:2610.12495 | metadata |  |
| 657 | 2502.10044 | 2025-02 | Unsupervised Entity Alignment Based on Personalized Discriminative Rooted Tree | fresh6 | metadata |  |
| 658 | 2502.10178 | 2025-02 | From Markov to Laplace: How Mamba In-Context Learns Markov Chains | s2cited:2611.32063 | metadata |  |
| 659 | 2502.10297 | 2025-02 | DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products | s2cited:2612.28739 | metadata |  |
| 660 | 2502.11089 | 2025-02 | Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention | s2cited:2612.15197 | metadata |  |
| 661 | 2502.13189 | 2025-02 | MoBA: Mixture of Block Attention for Long-Context LLMs | s2cited:2612.06276 | metadata |  |
| 662 | 2502.13652 | 2025-02 | C2T: A Classifier-Based Tree Construction Method in Speculative Decoding | fresh6 | metadata |  |
| 663 | 2502.13685 | 2025-02 | MoM: Linear Sequence Modeling with Mixture-of-Memories | s2cited:2611.32063 | metadata |  |
| 664 | 2502.14458 | 2025-02 | Llamba: Scaling Distilled Recurrent Models for Efficient Language Processing | s2cited:2612.06276 | metadata |  |
| 665 | 2502.16602 | 2025-02 | VidLBEval: Benchmarking and Mitigating Language Bias in Video-Involved LVLMs | fresh6 | metadata |  |
| 666 | 2502.16982 | 2025-02 | Muon is Scalable for LLM Training | s2cited:2612.13575 | metadata |  |
| 667 | 2502.17416 | 2025-02 | Reasoning with Latent Thoughts: On the Power of Looped Transformers | s2cited:2611.03998 | metadata |  |
| 668 | 2502.17421 | 2025-02 | LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification | fresh6 | metadata |  |
| 669 | 2502.19732 | 2025-02 | Speculative Decoding and Beyond: An In-Depth Survey of Techniques | fresh6 | metadata |  |
| 670 | 2502.19765 | 2025-02 | EdiText: Controllable Coarse-to-Fine Text Editing with Diffusion Language Models | fresh6 | metadata |  |
| 671 | 2502.20339 | 2025-02 | Thinking Slow, Fast: Scaling Inference Compute with Distilled Reasoners | s2cited:2612.06276 | metadata |  |
| 672 | 2502.20766 | 2025-02 | FlexPrefill: A Context-Aware Sparse Attention Mechanism for Efficient Long-Sequence Inference | s2cited:2612.01823 | metadata |  |
| 673 | 2503.00031 | 2025-02 | Efficient Test-Time Scaling via Self-Calibration | fresh6 | metadata |  |
| 674 | 2503.01840 | 2025-03 | EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test | s2cited:2612.11533 | metadata |  |
| 675 | 2503.02130 | 2025-03 | Forgetting Transformer: Softmax Attention with a Forget Gate | s2cited:2612.06276 | metadata |  |
| 676 | 2503.03893 | 2025-03 | Parser Knows Best: Testing DBMS with Coverage-Guided Grammar-Rule Traversal | fresh6 | metadata |  |
| 677 | 2503.06763 | 2025-03 | A parallel parser for regular expressions | fresh6 | metadata |  |
| 678 | 2503.10622 | 2025-03 | Transformers without Normalization | s2cited:2611.20403 | metadata |  |
| 679 | 2503.11132 | 2025-03 | X-EcoMLA: Upcycling Pre-Trained Attention into MLA for Efficient and Extreme KV Compression | s2cited:2612.18111 | metadata |  |
| 680 | 2503.13423 | 2025-03 | SuperBPE: Space Travel for Language Models | s2cited:2612.13575 | metadata |  |
| 681 | 2503.14456 | 2025-03 | RWKV-7 "Goose" with Expressive Dynamic State Evolution | s2cited:2612.25687 | metadata |  |
| 682 | 2503.15299 | 2025-03 | Inside-Out: Hidden Factual Knowledge in LLMs | s2cited:2612.23653 | metadata |  |
| 683 | 2503.15798 | 2025-03 | Mixture of Lookup Experts | s2cited:2612.13575 | metadata |  |
| 684 | 2503.16428 | 2025-03 | XAttention: Block Sparse Attention with Antidiagonal Scoring | s2cited:2612.01823 | metadata |  |
| 685 | 2503.18773 | 2025-03 | BitDecoding: Unlocking Tensor Cores for Long-Context LLMs with Low-Bit KV Cache | s2cited:2612.22714 | metadata |  |
| 686 | 2503.19786 | 2025-03 | Gemma 3 Technical Report | cited:2608.06398 | metadata |  |
| 687 | 2503.24191 | 2025-03 | When Grammar Guides the Attack: Uncovering Control-Plane Vulnerabilities in LLMs with Structured Output | fresh6 | metadata |  |
| 688 | 2504.07116 | 2025-03 | CLEAR: Contrasting Textual Feedback with Experts and Amateurs for Reasoning | fresh6 | metadata |  |
| 689 | 2504.03624 | 2025-04 | Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models | s2cited:2612.06276 | metadata |  |
| 690 | 2504.04104 | 2025-04 | SpecPipe: Accelerating Pipeline Parallelism-based LLM Inference with Speculative Decoding | fresh6 | metadata |  |
| 691 | 2504.04308 | 2025-04 | Gating is Weighting: Understanding Gated Linear Attention through In-context Learning | s2cited:2611.32063 | metadata |  |
| 692 | 2504.05741 | 2025-04 | DDT: Decoupled Diffusion Transformer | fresh6 | metadata |  |
| 693 | 2504.08388 | 2025-04 | MineWorld: a Real-Time and Open-Source Interactive World Model on Minecraft | fresh6 | metadata |  |
| 694 | 2504.09858 | 2025-04 | Reasoning Models Can Be Effective Without Thinking | fresh6 | metadata |  |
| 695 | 2504.10352 | 2025-04 | Pseudo-Autoregressive Neural Codec Language Models for Efficient Zero-Shot Text-to-Speech Synthesis | fresh6 | metadata |  |
| 696 | 2504.10449 | 2025-04 | M1: Towards Scalable Test-Time Compute with Mamba Reasoning Models | s2cited:2612.18111 | metadata |  |
| 697 | 2504.13173 | 2025-04 | It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimiza | s2cited:2611.32063 | metadata |  |
| 698 | 2504.15616 | 2025-04 | SocialMOIF: Multi-Order Intention Fusion for Pedestrian Trajectory Prediction | fresh6 | metadata |  |
| 699 | 2504.16053 | 2025-04 | LongMamba: Enhancing Mamba's Long Context Capabilities via Training-Free Receptive Field Enlargement | s2cited:2612.18111 | metadata |  |
| 700 | 2504.16118 | 2025-04 | Towards Explainable and Lightweight AI for Real-Time Cyber Threat Hunting in Edge Networks | fresh6 | metadata |  |
| 701 | 2504.18574 | 2025-04 | Understanding the Skill Gap in Recurrent Language Models: The Role of the Gather-and-Aggregate Mechanism | s2cited:2612.06276 | metadata |  |
| 702 | 2504.19874 | 2025-04 | TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate | s2cited:2612.22714 | metadata |  |
| 703 | 2504.20966 | 2025-04 | Softpick: No Attention Sink, No Massive Activations with Rectified Softmax | s2cited:2611.20403 | metadata |  |
| 704 | 2505.01572 | 2025-05 | PipeSpec: Breaking Stage Dependencies in Hierarchical LLM Decoding | fresh6 | metadata |  |
| 705 | 2505.05732 | 2025-05 | Automated Learning of Semantic Embedding Representations for Diffusion Models | fresh6 | metadata |  |
| 706 | 2505.05799 | 2025-05 | MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design | s2cited:2612.20456 | metadata |  |
| 707 | 2505.05950 | 2025-05 | FloE: On-the-Fly MoE Inference on Memory-constrained GPU | s2cited:2612.20456 | metadata |  |
| 708 | 2505.06708 | 2025-05 | Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free | s2cited:2611.20403 | metadata |  |
| 709 | 2505.07680 | 2025-05 | SpecRouter: Adaptive Routing for Multi-Level Speculative Decoding in Large Language Models | fresh6 | metadata |  |
| 710 | 2505.08516 | 2025-05 | Learning Advanced Self-Attention for Linear Transformers in the Singular Value Domain | s2cited:2611.20403 | metadata |  |
| 711 | 2505.09388 | 2025-05 | Qwen3 Technical Report | cited:2608.06398 | metadata |  |
| 712 | 2505.10719 | 2025-05 | Tracr-Injection: Distilling Algorithms into Pre-trained Language Models | s2cited:2612.04520 | metadata |  |
| 713 | 2505.12242 | 2025-05 | ZenFlow: Enabling Stall-Free Offloading for LLM Training | fresh6 | metadata |  |
| 714 | 2505.12398 | 2025-05 | Traversal Verification for Speculative Tree Decoding | fresh6 | metadata |  |
| 715 | 2505.12432 | 2025-05 | Observe-R1: Unlocking Reasoning Abilities of MLLMs with Dynamic Progressive Reinforcement Learning | fresh6 | metadata |  |
| 716 | 2505.12728 | 2025-05 | SpecFLASH: A Latent-Guided Semi-autoregressive Speculative Decoding Framework for Efficient Multimodal Generat | fresh6 | metadata |  |
| 717 | 2505.14455 | 2025-05 | CtrlDiff: Boosting Large Diffusion Language Models with Dynamic Block Prediction and Controllable Generation | fresh6 | metadata |  |
| 718 | 2505.14969 | 2025-05 | STree: Speculative Tree Decoding for Hybrid State-Space Models | fresh6 | metadata |  |
| 719 | 2505.15152 | 2025-05 | Sculpting Features from Noise: Reward-Guided Hierarchical Diffusion for Task-Optimal Feature Transformation | fresh6 | metadata |  |
| 720 | 2505.16520 | 2025-05 | Are the Hidden States Hiding Something? Testing the Limits of Factuality-Encoding Capabilities in LLMs | s2cited:2612.23653 | metadata |  |
| 721 | 2505.16932 | 2025-05 | The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm | s2cited:2612.13575 | metadata |  |
| 722 | 2505.17272 | 2025-05 | Zebra-Llama: Towards Extremely Efficient Hybrid Models | s2cited:2612.18111 | metadata |  |
| 723 | 2505.17656 | 2025-05 | Too Consistent to Detect: A Study of Self-Consistent Errors in LLMs | s2cited:2612.23653 | metadata |  |
| 724 | 2505.20225 | 2025-05 | FLAME-MoE: A Transparent End-to-End Research Platform for Mixture-of-Experts Language Models | cited:2608.06398 | metadata |  |
| 725 | 2505.20776 | 2025-05 | SpecExtend: A Drop-in Enhancement for Speculative Decoding of Long Sequences | fresh6 | metadata |  |
| 726 | 2505.23735 | 2025-05 | ATLAS: Learning to Optimally Memorize the Context at Test Time | s2cited:2611.32063 | metadata |  |
| 727 | 2505.23942 | 2025-05 | SG-Blend: Learning an Interpolation Between Improved Swish and GELU for Robust Neural Representations | fresh6 | metadata |  |
| 728 | 2505.24584 | 2025-05 | AutoChemSchematic AI: Agentic Physics-Aware Automation for Chemical Manufacturing Scale-Up | fresh6 | metadata |  |
| 729 | 2505.24820 | 2025-05 | Masked Self-distilled Transducer-based Keyword Spotting with Semi-autoregressive Decoding | fresh6 | metadata |  |
| 730 | 2506.01979 | 2025-05 | SpecBranch: Speculative Decoding via Hybrid Drafting and Rollback-Aware Branch Parallelism | fresh6 | metadata |  |
| 731 | 2506.01151 | 2025-06 | Earley-Driven Dynamic Pruning for Efficient Structured Decoding | fresh6 | metadata |  |
| 732 | 2506.01172 | 2025-06 | The Inverse Scaling Effect of Pre-Trained Language Model Surprisal Is Not Due to Data Leakage | fresh6 | metadata |  |
| 733 | 2506.01273 | 2025-06 | RAISE: Reasoning Agent for Interactive SQL Exploration | fresh6 | metadata |  |
| 734 | 2506.01833 | 2025-06 | SPACE: Your Genomic Profile Predictor is a Powerful DNA Foundation Model | s2cited:2612.08990 | metadata |  |
| 735 | 2506.02391 | 2025-06 | Consultant Decoding: Yet Another Synergistic Mechanism | fresh6 | metadata |  |
| 736 | 2506.04708 | 2025-06 | Accelerated Test-Time Scaling with Model-Free Speculative Sampling | fresh6 | metadata |  |
| 737 | 2506.04753 | 2025-06 | Physics Informed Capsule Enhanced Variational AutoEncoder for Underwater Image Enhancement | fresh6 | metadata |  |
| 738 | 2506.04811 | 2025-06 | Design of intelligent proofreading system for English translation based on CNN and BERT | fresh6 | metadata |  |
| 739 | 2506.04839 | 2025-06 | Iterative Neural Rollback Chase-Pyndiah Decoding | fresh6 | metadata |  |
| 740 | 2506.05209 | 2025-06 | The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text | s2cited:2612.24932 | metadata |  |
| 741 | 2506.07982 | 2025-06 | $τ^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment | s2cited:2611.03998 | metadata |  |
| 742 | 2506.08980 | 2025-06 | AdaDec: A Uncertainty-Guided Lookahead Decoding Framework for LLM-Based Code Generation | fresh6 | metadata |  |
| 743 | 2506.10848 | 2025-06 | Accelerating Diffusion Large Language Models with SlowFast Sampling: The Three Golden Principles | fresh6 | metadata |  |
| 744 | 2506.12229 | 2025-06 | Infini-gram mini: Exact n-gram Search at the Internet Scale with FM-Index | fresh6 | metadata |  |
| 745 | 2506.13329 | 2025-06 | EAQuant: Enhancing Post-Training Quantization for MoE Models via Expert-Aware Optimization | s2cited:2612.20456 | metadata |  |
| 746 | 2506.16224 | 2025-06 | Malware Classification Leveraging NLP & Machine Learning for Enhanced Accuracy | fresh6 | metadata |  |
| 747 | 2506.17671 | 2025-06 | TPTT: Transforming Pretrained Transformers into Titans | s2cited:2610.12495 | metadata |  |
| 748 | 2506.18777 | 2025-06 | Programming by Backprop: An Instruction is Worth 100 Examples When Finetuning LLMs | fresh6 | metadata |  |
| 749 | 2506.18879 | 2025-06 | CommVQ: Commutative Vector Quantization for KV Cache Compression | s2cited:2612.22714 | metadata |  |
| 750 | 2506.18896 | 2025-06 | ReasonFlux-PRM: Trajectory-Aware PRMs for Long Chain-of-Thought Reasoning in LLMs | fresh6 | metadata |  |
| 751 | 2507.21086 | 2025-06 | Multi-Amateur Contrastive Decoding for Text Generation | fresh6 | metadata |  |
| 752 | 2507.02659 | 2025-07 | OmniDraft: A Cross-vocabulary, Online Adaptive Drafter for On-device Speculative Decoding | fresh6 | metadata |  |
| 753 | 2507.02782 | 2025-07 | Understanding and Improving Length Generalization in Recurrent Models | s2cited:2612.28739 | metadata |  |
| 754 | 2507.02833 | 2025-07 | Generalizing Verifiable Instruction Following | s2cited:2611.03998 | metadata |  |
| 755 | 2507.03278 | 2025-07 | Securing Transformer-based AI Execution via Unified TEEs and Crypto-protected Accelerators | s2cited:2612.20456 | metadata |  |
| 756 | 2507.06261 | 2025-07 | Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Age | s2cited:2612.20456 | metadata |  |
| 757 | 2507.06457 | 2025-07 | A Systematic Analysis of Hybrid Linear Attention | s2cited:2612.28608 | metadata |  |
| 758 | 2507.07996 | 2025-07 | Skip a Layer or Loop it? Test-Time Depth Adaptation of Pretrained LLMs | s2cited:2612.20448 | metadata |  |
| 759 | 2507.09846 | 2025-07 | Through the River: Understanding the Benefit of Schedule-Free Methods for Language Model Training | s2cited:2611.32063 | metadata |  |
| 760 | 2507.10524 | 2025-07 | Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation | s2cited:2612.20448 | metadata |  |
| 761 | 2507.12197 | 2025-07 | Quantize More, Lose Less: Autoregressive Generation from Residually Quantized Speech Representations | fresh6 | metadata |  |
| 762 | 2507.13032 | 2025-07 | Resurrect Mask AutoRegressive Modeling for Efficient and Scalable Image Generation | fresh6 | metadata |  |
| 763 | 2507.17307 | 2025-07 | R-Stitch: Dynamic Trajectory Stitching for Efficient Reasoning | fresh6 | metadata |  |
| 764 | 2507.18043 | 2025-07 | GrAInS: Gradient-based Attribution for Inference-Time Steering of LLMs and VLMs | s2cited:2612.23653 | metadata |  |
| 765 | 2507.18181 | 2025-07 | SpecASR: Accelerating LLM-based Automatic Speech Recognition via Speculative Decoding | fresh6 | metadata |  |
| 766 | 2507.18578 | 2025-07 | Wide-In, Narrow-Out: Revokable Decoding for Efficient and Effective DLLMs | fresh6 | metadata |  |
| 767 | 2507.20534 | 2025-07 | Kimi K2: Open Agentic Intelligence | s2cited:2612.18111 | metadata |  |
| 768 | 2507.21438 | 2025-07 | Evo-DKD: Dual-Knowledge Decoding for Autonomous Ontology Evolution in Large Language Models | fresh6 | metadata |  |
| 769 | 2507.21522 | 2025-07 | Model-free Speculative Decoding for Transformer-based ASR with Token Map Drafting | fresh6 | metadata |  |
| 770 | 2507.23221 | 2025-07 | A Single Direction of Truth: An Observer Model's Linear Residual Probe Exposes and Steers Contextual Hallucina | s2cited:2612.23653 | metadata |  |
| 771 | 2508.01625 | 2025-08 | EAC-MoE: Expert-Selection Aware Compressor for Mixture-of-Experts Large Language Models | s2cited:2612.20456 | metadata |  |
| 772 | 2508.02063 | 2025-08 | TRACEALIGN -- Tracing the Drift: Attributing Alignment Failures to Training-Time Belief Sources in LLMs | fresh6 | metadata |  |
| 773 | 2508.02645 | 2025-08 | Evaluating Variance in Visual Question Answering Benchmarks | fresh6 | metadata |  |
| 774 | 2508.03000 | 2025-08 | SustainableQA: A Comprehensive Question Answering Dataset for Corporate Sustainability and EU Taxonomy Reporti | fresh6 | metadata |  |
| 775 | 2508.06103 | 2025-08 | Few-Shot Prompting for Extractive Quranic QA with Instruction-Tuned LLMs | fresh6 | metadata |  |
| 776 | 2508.08192 | 2025-08 | Efficient Speculative Decoding for Llama at Scale: Challenges and Solutions | fresh6 | metadata |  |
| 777 | 2508.09539 | 2025-08 | TFRank: Think-Free Reasoning Enables Practical Pointwise LLM Ranking | fresh6 | metadata |  |
| 778 | 2508.09868 | 2025-08 | Analysis of Domain Shift across ASR Architectures via TTS-Enabled Separation of Target Domain and Acoustic Con | fresh6 | metadata |  |
| 779 | 2508.12629 | 2025-08 | FlowMol3: Flow Matching for 3D De Novo Small-Molecule Generation | fresh6 | metadata |  |
| 780 | 2508.13191 | 2025-08 | NucEL: Single-Nucleotide ELECTRA-Style Genomic Pre-training for Efficient and Interpretable Representations | s2cited:2612.08990 | metadata |  |
| 781 | 2508.15371 | 2025-08 | Confidence-Modulated Speculative Decoding for Large Language Models | fresh6 | metadata |  |
| 782 | 2508.15881 | 2025-08 | TPLA: Tensor Parallel Latent Attention for Efficient Disaggregated Prefill and Decode Inference | fresh6 | metadata |  |
| 783 | 2508.15884 | 2025-08 | Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search | s2cited:2612.18111 | metadata |  |
| 784 | 2508.18572 | 2025-08 | Strata: Hierarchical Context Caching for Long Context Language Model Serving | s2cited:2612.15197 | metadata |  |
| 785 | 2508.18756 | 2025-08 | UltraMemV2: Memory Networks Scaling to 120B Parameters with Superior Long-Context Learning | s2cited:2612.13575 | metadata |  |
| 786 | 2508.19529 | 2025-08 | Blockwise SFT for Diffusion Language Models: Reconciling Bidirectional Attention and Autoregressive Decoding | fresh6 | metadata |  |
| 787 | 2508.19982 | 2025-08 | Diffusion Language Models Know the Answer Before Decoding | fresh6 | metadata |  |
| 788 | 2508.20072 | 2025-08 | Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies | fresh6 | metadata |  |
| 789 | 2508.20559 | 2025-08 | Leveraging Generative Models for Real-Time Query-Driven Text Summarization in Large-Scale Web Search | fresh6 | metadata |  |
| 790 | 2509.00404 | 2025-08 | Metis: Training LLMs with FP4 Quantization | fresh6 | metadata |  |
| 791 | 2509.00552 | 2025-08 | Shower formation in the presence of a string-inspired foam in space-time | fresh6 | metadata |  |
| 792 | 2509.00925 | 2025-08 | DTRNet: Dynamic Token Routing Network to Reduce Quadratic Costs in Transformers | s2cited:2612.06276 | metadata |  |
| 793 | 2509.04474 | 2025-08 | Scaling Up, Speeding Up: A Benchmark of Speculative Decoding for Efficient LLM Test-Time Scaling | fresh6 | metadata |  |
| 794 | 2509.02512 | 2025-09 | MoPEQ: Mixture of Mixed Precision Quantized Experts | s2cited:2612.20456 | metadata |  |
| 795 | 2509.03879 | 2025-09 | ShieldMMU: Detecting and Defending against Controlled-Channel Attacks in Shielding Memory System | s2cited:2612.20456 | metadata |  |
| 796 | 2509.06326 | 2025-09 | AttestLLM: Efficient Attestation Framework for Billion-scale On-device LLMs | s2cited:2612.20456 | metadata |  |
| 797 | 2509.06982 | 2025-09 | CARE: Decoding Time Safety Alignment via Rollback and Introspection Intervention | fresh6 | metadata |  |
| 798 | 2509.08182 | 2025-09 | XML Prompting as Grammar-Constrained Interaction: Fixed-Point Semantics, Convergence Guarantees, and Human-AI  | fresh6 | metadata |  |
| 799 | 2509.08381 | 2025-09 | Low-Resource Fine-Tuning for Multi-Task Structured Information Extraction with a Billion-Parameter Instruction | fresh6 | metadata |  |
| 800 | 2509.08826 | 2025-09 | RewardDance: Reward Scaling in Visual Generation | fresh6 | metadata |  |
| 801 | 2509.09711 | 2025-09 | PsychiatryBench: A Multi-Task Benchmark for LLMs in Psychiatry | fresh6 | metadata |  |
| 802 | 2509.10625 | 2025-09 | No Answer Needed: Predicting LLM Answer Accuracy from Question-Only Linear Probes | s2cited:2612.23653 | metadata |  |
| 803 | 2509.11183 | 2025-09 | WeaveMuse: An Open Agentic System for Multimodal Music Understanding and Generation | fresh6 | metadata |  |
| 804 | 2509.13172 | 2025-09 | WHU-STree: A Multi-modal Benchmark Dataset for Street Tree Inventory | fresh6 | metadata |  |
| 805 | 2509.14093 | 2025-09 | SEER: Self-Enhancing Chain-of-Thought Compression for Reasoning Models | fresh6 | metadata |  |
| 806 | 2509.14739 | 2025-09 | FMGS-Avatar: Mesh-Guided 2D Gaussian Splatting with Foundation Model Priors for 3D Monocular Avatar Reconstruc | fresh6 | metadata |  |
| 807 | 2509.14749 | 2025-09 | Evaluating Large Language Models for Cross-Lingual Retrieval | fresh6 | metadata |  |
| 808 | 2509.15110 | 2025-09 | TDRM: Smooth Reward Models with Temporal Difference for LLM RL and Inference | fresh6 | metadata |  |
| 809 | 2509.15182 | 2025-09 | Conditional Prior-based Non-stationary Channel Estimation Using Accelerated Diffusion Models | fresh6 | metadata |  |
| 810 | 2509.15188 | 2025-09 | Fast and Fluent Diffusion Language Models via Convolutional Decoding and Rejective Fine-tuning | fresh6 | metadata |  |
| 811 | 2509.16598 | 2025-09 | PruneCD: Contrasting Pruned Self Model to Improve Decoding Factuality | fresh6 | metadata |  |
| 812 | 2509.16722 | 2025-09 | A Multi-Level Benchmark for Causal Language Understanding in Social Media Discourse | fresh6 | metadata |  |
| 813 | 2509.16952 | 2025-09 | AirQA: A Comprehensive QA Dataset for AI Research with Instance-Level Evaluation | fresh6 | metadata |  |
| 814 | 2509.20354 | 2025-09 | EmbeddingGemma: Powerful and Lightweight Text Representations | cited:2612.17062 | metadata |  |
| 815 | 2509.21623 | 2025-09 | OjaKV: Context-Aware Online Low-Rank KV Cache Compression | s2cited:2612.28739 | metadata |  |
| 816 | 2509.21982 | 2025-09 | RISK: A Framework for GUI Agents in E-commerce Risk Management | fresh6 | metadata |  |
| 817 | 2509.23314 | 2025-09 | Two-Scale Latent Dynamics for Recurrent-Depth Transformers | s2cited:2612.11533 | metadata |  |
| 818 | 2509.23619 | 2025-09 | Reasoning Scaffolding: Distilling the Flow of Thought from LLMs | fresh6 | metadata |  |
| 819 | 2509.23779 | 2025-09 | Trained Mamba Emulates Online Gradient Descent in In-Context Linear Regression | s2cited:2611.32063 | metadata |  |
| 820 | 2509.23782 | 2025-09 | Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions | s2cited:2612.27951 | metadata |  |
| 821 | 2509.24007 | 2025-09 | Sequential Diffusion Language Models | fresh6 | metadata |  |
| 822 | 2509.24678 | 2025-09 | Reference-Free Rating of LLM Responses via Latent Information | fresh6 | metadata |  |
| 823 | 2509.25085 | 2025-09 | jina-reranker-v3: Last but Not Late Interaction for Listwise Document Reranking | fresh6 | metadata |  |
| 824 | 2509.25149 | 2025-09 | Pretraining Large Language Models with NVFP4 | s2cited:2611.03998 | metadata |  |
| 825 | 2509.25243 | 2025-09 | Reinforcement Learning-Guided Chain-of-Draft for Token-Efficient Code Generation | fresh6 | metadata |  |
| 826 | 2509.26432 | 2025-09 | AdaBlock-dLLM: Semantic-Aware Diffusion LLM Inference via Adaptive Block Size | fresh6 | metadata |  |
| 827 | 2510.00028 | 2025-09 | Rethinking RoPE Scaling in Quantized LLM: Theory, Outlier, and Channel-Band Analysis with Weight Rescaling | fresh6 | metadata |  |
| 828 | 2510.00175 | 2025-09 | Icy or rocky? Convective or stable? New interior models of Uranus and Neptune | fresh6 | metadata |  |
| 829 | 2510.01239 | 2025-09 | CIFLEX: Contextual Instruction Flow for Sub-task Execution in Multi-Turn Interactions with a Single On-Device  | fresh6 | metadata |  |
| 830 | 2510.02350 | 2025-09 | LLMSQL: Upgrading WikiSQL for the LLM Era of Text-to-SQL | fresh6 | metadata |  |
| 831 | 2510.00399 | 2025-10 | How Can Mamba Learn In Context with Outliers and Generalize Provably? | s2cited:2611.32063 | metadata |  |
| 832 | 2510.00779 | 2025-10 | Kinetic closure of turbulence | fresh6 | metadata |  |
| 833 | 2510.00887 | 2025-10 | On Listwise Reranking for Corpus Feedback | fresh6 | metadata |  |
| 834 | 2510.01502 | 2025-10 | Behavioral Geometric Supervision Aligns Video Foundation Models with Human Social Perception | fresh6 | metadata |  |
| 835 | 2510.02091 | 2025-10 | Demystifying the Roles of LLM Layers in Retrieval, Knowledge, and Reasoning | s2cited:2612.27951 | metadata |  |
| 836 | 2510.02826 | 2025-10 | Multi-scale Autoregressive Models are Laplacian, Discrete, and Latent Diffusion Models in Disguise | fresh6 | metadata |  |
| 837 | 2510.03847 | 2025-10 | Small Language Models for Agentic Systems: A Survey of Architectures, Capabilities, and Deployment Trade offs | fresh6 | metadata |  |
| 838 | 2510.04374 | 2025-10 | GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks | s2cited:2611.03998 | metadata |  |
| 839 | 2510.04800 | 2025-10 | Hybrid Architectures for Language Models: Systematic Analysis and Design Insights | s2cited:2612.18111 | metadata |  |
| 840 | 2510.05040 | 2025-10 | Test-Time Scaling in Diffusion LLMs via Hidden Semi-Autoregressive Experts | fresh6 | metadata |  |
| 841 | 2510.05090 | 2025-10 | Finish First, Perfect Later: Test-Time Token-Level Cross-Validation for Diffusion Large Language Models | fresh6 | metadata |  |
| 842 | 2510.06477 | 2025-10 | Attention Sinks and Compression Valleys in LLMs are Two Sides of the Same Coin | s2cited:2611.20403 | metadata |  |
| 843 | 2510.07081 | 2025-10 | Accelerating Diffusion LLM Inference via Local Determinism Propagation | fresh6 | metadata |  |
| 844 | 2510.07962 | 2025-10 | LightReasoner: Can Small Language Models Teach Large Language Models Reasoning? | fresh6 | metadata |  |
| 845 | 2510.08623 | 2025-10 | PARSE: LLM Driven Schema Optimization for Reliable Entity Extraction | fresh6 | metadata |  |
| 846 | 2510.08985 | 2025-10 | Rethinking Reasoning in Document Ranking: Why Chain-of-Thought Falls Short | fresh6 | metadata |  |
| 847 | 2510.09017 | 2025-10 | Value-State Gated Attention for Mitigating Extreme-Token Phenomena in Transformers | s2cited:2611.20403 | metadata |  |
| 848 | 2510.09544 | 2025-10 | Beyond Surface Reasoning: Unveiling the True Long Chain-of-Thought Capacity of Diffusion Large Language Models | fresh6 | metadata |  |
| 849 | 2510.09665 | 2025-10 | LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference | s2cited:2612.15197 | metadata |  |
| 850 | 2510.11052 | 2025-10 | Latent Refinement Decoding: Enhancing Diffusion-Based Language Models by Refining Belief States | fresh6 | metadata |  |
| 851 | 2510.11693 | 2025-10 | Scaling Language-Centric Omnimodal Representation Learning | fresh6 | metadata |  |
| 852 | 2510.12026 | 2025-10 | Mamba Can Learn Low-Dimensional Targets In-Context via Test-Time Feature Learning | s2cited:2611.32063 | metadata |  |
| 853 | 2510.12773 | 2025-10 | Dr.LLM: Dynamic Layer Routing in LLMs | s2cited:2612.20448 | metadata |  |
| 854 | 2510.13462 | 2025-10 | Who Speaks for the Trigger? Dynamic Expert Routing in Backdoored Mixture-of-Experts Transformers | s2cited:2612.04520 | metadata |  |
| 855 | 2510.13731 | 2025-10 | Speculating a Tactile Grammar: Toward Task-Aligned Chart Design for Non-Visual Perception | fresh6 | metadata |  |
| 856 | 2510.14304 | 2025-10 | Watermarking for Factuality: Guiding Vision-Language Models Toward Truth via Tri-layer Contrastive Decoding | fresh6 | metadata |  |
| 857 | 2510.14453 | 2025-10 | Natural Language Tools: A Natural Language Approach to Tool Calling In Large Language Agents | fresh6 | metadata |  |
| 858 | 2510.15031 | 2025-10 | Atomic Quantum Sensors for High-Frequency Gravitational Wave Searches | fresh6 | metadata |  |
| 859 | 2510.15103 | 2025-10 | Continual Learning via Sparse Memory Finetuning | s2cited:2612.24932 | metadata |  |
| 860 | 2510.15560 | 2025-10 | JudgeSQL: Reasoning over SQL Candidates with Weighted Consensus Tournament | fresh6 | metadata |  |
| 861 | 2510.16573 | 2025-10 | AI-Generated Text Detection in Low-Resource Languages: A Case Study on Urdu | fresh6 | metadata |  |
| 862 | 2510.19178 | 2025-10 | Imbalanced Gradients in RL Post-Training of Multi-Task LLMs | fresh6 | metadata |  |
| 863 | 2510.19304 | 2025-10 | Loopholing Discrete Diffusion: Deterministic Bypass of the Sampling Wall | fresh6 | metadata |  |
| 864 | 2510.19871 | 2025-10 | From Denoising to Refining: A Corrective Framework for Vision-Language Diffusion Model | fresh6 | metadata |  |
| 865 | 2510.21264 | 2025-10 | Topology Sculptor, Shape Refiner: Discrete Diffusion Model for High-Fidelity 3D Meshes Generation | fresh6 | metadata |  |
| 866 | 2510.21693 | 2025-10 | Mechanistic Interpretability for Neural TSP Solvers | fresh6 | metadata |  |
| 867 | 2510.22018 | 2025-10 | Unravelling the oxygen influence in cubic bixbyite In$_2$O$_3$ on Raman active phonon modes by isotope studies | fresh6 | metadata |  |
| 868 | 2510.22733 | 2025-10 | E2Rank: Unifying Text Embedding and Listwise Reranking for Effective and Efficient Search | fresh6 | metadata |  |
| 869 | 2510.22950 | 2025-10 | DiffRhythm 2: Efficient and High Fidelity Song Generation via Block Flow Matching | fresh6 | metadata |  |
| 870 | 2510.24963 | 2025-10 | Language Model Behavioral Phases are Consistent Across Architecture, Training Data, and Scale | fresh6 | metadata |  |
| 871 | 2510.25741 | 2025-10 | Scaling Latent Reasoning via Looped Language Models | s2cited:2612.11533 | metadata |  |
| 872 | 2510.25753 | 2025-10 | How Data Mixing Shapes In-Context Learning: Asymptotic Equivalence for Transformers with MLPs | mech | metadata |  |
| 873 | 2510.26692 | 2025-10 | Kimi Linear: An Expressive, Efficient Attention Architecture | s2cited:2612.24932 | metadata |  |
| 874 | 2510.27688 | 2025-10 | Continuous Autoregressive Language Models | cited:2612.17062 | metadata |  |
| 875 | 2511.00699 | 2025-11 | Inference-Time Chain-of-Thought Pruning with Latent Informativeness Signals | fresh6 | metadata |  |
| 876 | 2511.01033 | 2025-11 | On the Emergence of Induction Heads for In-Context Learning | mech | metadata |  |
| 877 | 2511.02687 | 2025-11 | The Collaboration Gap: Exploration and Benchmarking of Open-World Agentic Cooperation | fresh6 | metadata |  |
| 878 | 2511.03094 | 2025-11 | ALAS: Transactional and Dynamic Multi-Agent LLM Planning | fresh6 | metadata |  |
| 879 | 2511.06376 | 2025-11 | Vocabulary In-Context Learning in Transformers: Benefits of Positional Encoding | mech | metadata |  |
| 880 | 2511.07384 | 2025-11 | Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence | s2cited:2612.20448 | metadata |  |
| 881 | 2511.08315 | 2025-11 | BDD2Seq: Enabling Scalable Reversible-Circuit Synthesis via Graph-to-Sequence Learning | fresh6 | metadata |  |
| 882 | 2511.08577 | 2025-11 | Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning | s2cited:2612.11533 | metadata |  |
| 883 | 2511.09492 | 2025-11 | Enhancing Password Security Through a High-Accuracy Scoring Framework Using Random Forests | fresh6 | metadata |  |
| 884 | 2511.11758 | 2025-11 | Protein Structure Tokenization via Geometric Byte Pair Encoding | byte | metadata |  |
| 885 | 2511.13013 | 2025-11 | You Only Look Omni Gradient Backpropagation for Moving Infrared Small Target Detection | fresh6 | metadata |  |
| 886 | 2511.13029 | 2025-11 | AA-Omniscience: Evaluating Cross-Domain Knowledge Reliability in Large Language Models | s2cited:2611.03998 | metadata |  |
| 887 | 2511.13717 | 2025-11 | TZ-LLM: Protecting On-Device Large Language Models with Arm TrustZone | s2cited:2612.20456 | metadata |  |
| 888 | 2511.13867 | 2025-11 | Linguistic Predictability and Search Complexity: How Linguistic Redundancy Constraints the Landscape of Classi | fresh6 | metadata |  |
| 889 | 2511.14868 | 2025-11 | Hierarchical Token Prepending: Enhancing Information Flow in Decoder-based LLM Embeddings | fresh6 | metadata |  |
| 890 | 2511.16150 | 2025-11 | Reasoning Guided Embeddings: Leveraging MLLM Reasoning for Improved Multimodal Retrieval | fresh6 | metadata |  |
| 891 | 2511.16370 | 2025-11 | An observationally based wind model contemporaneous with the radio detections in $τ$ Boötis | fresh6 | metadata |  |
| 892 | 2511.16893 | 2025-11 | Predicting the Emergence of Induction Heads in Language Model Pretraining | mech | metadata |  |
| 893 | 2511.17435 | 2025-11 | Multi-Agent Pointer Transformer: Seq-to-Seq Reinforcement Learning for Multi-Vehicle Dynamic Pickup-Delivery P | fresh6 | metadata |  |
| 894 | 2511.17946 | 2025-11 | Measuring the Impact of Lexical Training Data Coverage on Hallucination Detection in Large Language Models | fresh6 | metadata |  |
| 895 | 2511.18643 | 2025-11 | Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost | s2cited:2612.22714 | metadata |  |
| 896 | 2511.18801 | 2025-11 | PartDiffuser: Part-wise 3D Mesh Generation via Discrete Diffusion | fresh6 | metadata |  |
| 897 | 2511.19004 | 2025-11 | A Self-Conditioned Representation Guided Diffusion Model for Realistic Text-to-LiDAR Scene Generation | fresh6 | metadata |  |
| 898 | 2511.19269 | 2025-11 | CDLM: Consistency Diffusion Language Models For Faster Sampling | fresh6 | metadata |  |
| 899 | 2511.19635 | 2025-11 | Agint: Agentic Graph Compilation for Software Engineering Agents | fresh6 | metadata |  |
| 900 | 2511.20714 | 2025-11 | Inferix: A Block-Diffusion based Next-Generation Inference Engine for World Simulation | fresh6 | metadata |  |
| 901 | 2511.20944 | 2025-11 | Semantic Superiority vs. Forensic Efficiency: A Comparative Analysis of Deep Learning and Psycholinguistics fo | fresh6 | metadata |  |
| 902 | 2511.21699 | 2025-11 | Cacheback: Speculative Decoding With Nothing But Cache | fresh6 | metadata |  |
| 903 | 2511.21703 | 2025-11 | Evaluating Embedding Generalization: How LLMs, LoRA, and SLERP Shape Representational Geometry | fresh6 | metadata |  |
| 904 | 2511.22367 | 2025-11 | SuRe: Surprise-Driven Prioritised Replay for Continual LLM Learning | fresh6 | metadata |  |
| 905 | 2511.23335 | 2025-11 | Towards Improving Interpretability of Language Model Generation through a Structured Knowledge Discovery Appro | fresh6 | metadata |  |
| 906 | 2512.00611 | 2025-11 | Prism: A Minimal Compositional Metalanguage for Specifying Agent Behavior | fresh6 | metadata |  |
| 907 | 2512.00719 | 2025-11 | SIMPLE: Disaggregating Sampling from GPU Inference into a Decision Plane for Faster Distributed LLM Serving | fresh6 | metadata |  |
| 908 | 2512.00831 | 2025-11 | ReJump: A Tree-Jump Representation for Analyzing and Improving LLM Reasoning | fresh6 | metadata |  |
| 909 | 2512.03087 | 2025-11 | When Harmful Content Gets Camouflaged: Unveiling Perception Failure of LVLMs with CamHarmTI | fresh6 | metadata |  |
| 910 | 2512.03462 | 2025-11 | A Hybrid Deep Learning and Anomaly Detection Framework for Real-Time Malicious URL Classification | fresh6 | metadata |  |
| 911 | 2602.00003 | 2025-11 | Orchestrating Heterogeneous Experts: A Scalable MoE Framework with Anisotropy-Preserving Fusion | fresh6 | metadata |  |
| 912 | 2512.01922 | 2025-12 | Med-VCD: Mitigating Hallucination for Medical Large Vision Language Models through Visual Contrastive Decoding | fresh6 | metadata |  |
| 913 | 2512.01973 | 2025-12 | Bounded treewidth, multiple context-free grammars, and downward closures | fresh6 | metadata |  |
| 914 | 2512.02556 | 2025-12 | DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models | s2cited:2612.06276 | metadata |  |
| 915 | 2512.02716 | 2025-12 | Menta: A Small Language Model for On-Device Mental Health Prediction | fresh6 | metadata |  |
| 916 | 2512.04629 | 2025-12 | BioMedGPT-Mol: Multi-task Learning for Molecular Understanding and Generation | fresh6 | metadata |  |
| 917 | 2512.06112 | 2025-12 | WAM-Flow: Parallel Coarse-to-Fine Motion Planning via Discrete Flow Matching for Autonomous Driving | fresh6 | metadata |  |
| 918 | 2512.06982 | 2025-12 | LLM-Driven Composite Neural Architecture Search for Multi-Source RL State Encoding | fresh6 | metadata |  |
| 919 | 2512.09106 | 2025-12 | Learning Unmasking Policies for Diffusion Language Models | fresh6 | metadata |  |
| 920 | 2512.11229 | 2025-12 | REST: Diffusion-based Real-time End-to-end Streaming Talking Head Generation via ID-Context Caching and Asynch | fresh6 | metadata |  |
| 921 | 2512.12167 | 2025-12 | Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings | s2cited:2612.18111 | metadata |  |
| 922 | 2512.12168 | 2025-12 | Diffusion Language Model Inference with Monte Carlo Tree Search | fresh6 | metadata |  |
| 923 | 2512.15560 | 2025-12 | GRAN-TED: Generating Robust, Aligned, and Nuanced Text Embedding for Diffusion Models | fresh6 | metadata |  |
| 924 | 2512.15596 | 2025-12 | Corrective Diffusion Language Models | fresh6 | metadata |  |
| 925 | 2512.15660 | 2025-12 | The longest known tails of ram-pressure-stripped star-forming galaxies are caused by an intracluster medium sh | fresh6 | metadata |  |
| 926 | 2512.15773 | 2025-12 | TS-DP: Reinforcement Speculative Decoding For Temporal Adaptive Diffusion Policy Acceleration | fresh6 | metadata |  |
| 927 | 2512.16273 | 2025-12 | Fast Collaborative Inference via Distributed Speculative Decoding | fresh6 | metadata |  |
| 928 | 2512.17262 | 2025-12 | SHARP-QoS: Sparsely-gated Hierarchical Adaptive Routing for Joint Prediction of QoS | moe | metadata |  |
| 929 | 2512.18475 | 2025-12 | Research on a hybrid LSTM-CNN-Attention model for text-based web content classification | fresh6 | metadata |  |
| 930 | 2512.18634 | 2025-12 | From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers | mech | metadata |  |
| 931 | 2512.19206 | 2025-12 | MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning | s2cited:2612.22714 | metadata |  |
| 932 | 2512.20028 | 2025-12 | DecoKAN: Interpretable Decomposition for Forecasting Cryptocurrency Market Dynamics | fresh6 | metadata |  |
| 933 | 2512.20569 | 2025-12 | Distilling to Hybrid Attention Models via KL-Guided Layer Selection | s2cited:2612.18111 | metadata |  |
| 934 | 2512.20662 | 2025-12 | Quantifying Laziness, Decoding Suboptimality, and Context Degradation in Large Language Models | fresh6 | metadata |  |
| 935 | 2512.20856 | 2025-12 | NVIDIA Nemotron 3: Efficient and Open Intelligence | s2cited:2612.06276 | metadata |  |
| 936 | 2512.20926 | 2025-12 | Uncovering Hierarchical Structure in LLM Embeddings Using Geometric and Topological Measures | fresh6 | metadata |  |
| 937 | 2512.22630 | 2025-12 | On the Role of Discreteness in Diffusion LLMs | fresh6 | metadata |  |
| 938 | 2512.23310 | 2025-12 | Splitwise: Collaborative Edge-Cloud Inference for LLMs via Lyapunov-Assisted DRL | fresh6 | metadata |  |
| 939 | 2512.24192 | 2025-12 | SeedProteo: Accurate De Novo All-Atom Design of Protein Binders | fresh6 | metadata |  |
| 940 | 2512.24880 | 2025-12 | mHC: Manifold-Constrained Hyper-Connections | s2cited:2612.13575 | metadata |  |
| 941 | 2601.00092 | 2025-12 | Spatial4D-Bench: A Versatile 4D Spatial Intelligence Benchmark | fresh6 | metadata |  |
| 942 | 2601.03267 | 2025-12 | OpenAI GPT-5 System Card | s2cited:2612.01823 | metadata |  |
| 943 | 2601.06047 | 2025-12 | "They parted illusions -- they parted disclaim marinade": Misalignment as structural fidelity in LLMs | fresh6 | metadata |  |
| 944 | 2601.09719 | 2025-12 | Bounded Hyperbolic Tangent: A Stable and Efficient Alternative to Pre-Layer Normalization in Large Language Mo | s2cited:2611.20403 | metadata |  |
| 945 | 2601.11580 | 2025-12 | Speculative Decoding: Performance or Illusion? | fresh6 | metadata |  |
| 946 | 2602.23372 | 2025-12 | Democratizing GraphRAG: Linear, CPU-Only Graph Retrieval for Multi-Hop QA | byte | metadata |  |
| 947 | 2601.00671 | 2026-01 | Fast-weight Product Key Memory | s2cited:2612.24932 | metadata |  |
| 948 | 2601.00919 | 2026-01 | Attention Needs to Focus: A Unified Perspective on Attention Allocation | s2cited:2611.20403 | metadata |  |
| 949 | 2601.01132 | 2026-01 | Generating Diverse TSP Tours via a Combination of Graph Pointer Network and Dispersion | fresh6 | metadata |  |
| 950 | 2601.03232 | 2026-01 | Multi-RADS Synthetic Radiology Report Dataset and Head-to-Head Benchmarking of 41 Open-Weight and Proprietary  | fresh6 | metadata |  |
| 951 | 2601.03385 | 2026-01 | SIGMA: Scalable Spectral Insights for LLM Model Collapse | fresh6 | metadata |  |
| 952 | 2601.03798 | 2026-01 | Where meaning lives: Layer-wise accessibility of psycholinguistic features in encoder and decoder language mod | fresh6 | metadata |  |
| 953 | 2601.04705 | 2026-01 | A zone-based training approach for last-mile routing using Graph Neural Networks and Pointer Networks | fresh6 | metadata |  |
| 954 | 2601.05524 | 2026-01 | Double: Breaking the Acceleration Limit via Double Retrieval Speculative Parallelism | fresh6 | metadata |  |
| 955 | 2601.05531 | 2026-01 | DNATokenizer: A GPU-First Byte-to-Identifier Tokenizer for High-Throughput DNA Language Models | byte | metadata |  |
| 956 | 2601.05847 | 2026-01 | Schema-Grounded LLM Extraction for FHIR Patient Digital Twins | fresh6 | metadata |  |
| 957 | 2601.06460 | 2026-01 | Tone Matters: The Impact of Linguistic Tone on Hallucination in VLMs | fresh6 | metadata |  |
| 958 | 2601.06467 | 2026-01 | Neuro-Wideband WiFi Sensing via Self-Conditioned CSI Extrapolation | fresh6 | metadata |  |
| 959 | 2601.07351 | 2026-01 | Beyond Hard Masks: Progressive Token Evolution for Diffusion Language Models | fresh6 | metadata |  |
| 960 | 2601.07353 | 2026-01 | TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees | fresh6 | metadata |  |
| 961 | 2601.07372 | 2026-01 | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models | s2cited:2612.13575 | metadata |  |
| 962 | 2601.10058 | 2026-01 | Unlabeled Data Can Provably Enhance In-Context Learning of Transformers | mech | metadata |  |
| 963 | 2601.10639 | 2026-01 | STEM: Scaling Transformers with Embedding Modules | s2cited:2612.13575 | metadata |  |
| 964 | 2601.11293 | 2026-01 | One LLM to Train Them All: Multi-Task Learning Framework for Fact-Checking | fresh6 | metadata |  |
| 965 | 2601.11868 | 2026-01 | Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces | s2cited:2611.03998 | metadata |  |
| 966 | 2601.12145 | 2026-01 | Threshold Differential Attention for Sink-Free, Ultra-Sparse, and Non-Dispersive Language Modeling | s2cited:2611.20403 | metadata |  |
| 967 | 2601.13599 | 2026-01 | Diffusion In Diffusion: Reclaiming Global Coherence in Semi-Autoregressive Diffusion | fresh6 | metadata |  |
| 968 | 2601.14224 | 2026-01 | Rerank Before You Reason: Analyzing Reranking Tradeoffs through Effective Token Cost in Deep Search Agents | fresh6 | metadata |  |
| 969 | 2601.15498 | 2026-01 | MARS: Unleashing the Power of Speculative Decoding via Margin-Aware Verification | fresh6 | metadata |  |
| 970 | 2601.16484 | 2026-01 | Integrated Photonic Quantum Computing: From Silicon to Lithium Niobate | fresh6 | metadata |  |
| 971 | 2601.16531 | 2026-01 | A Collision-Free Hot-Tier Extension for Engram-Style Conditional Memory: A Controlled Study of Training Dynami | s2cited:2612.13575 | metadata |  |
| 972 | 2601.17399 | 2026-01 | ReLE: A Scalable System and Structured Benchmark for Diagnosing Capability Anisotropy in Chinese LLMs | fresh6 | metadata |  |
| 973 | 2601.17768 | 2026-01 | LLM-42: Enabling Determinism in LLM Inference with Verified Speculation | fresh6 | metadata |  |
| 974 | 2601.19278 | 2026-01 | DART: Diffusion-Inspired Speculative Decoding for Fast LLM Inference | fresh6 | metadata |  |
| 975 | 2601.20088 | 2026-01 | Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | s2cited:2611.03998 | metadata |  |
| 976 | 2601.20623 | 2026-01 | When Vision Meets Texts in Listwise Reranking | fresh6 | metadata |  |
| 977 | 2601.20796 | 2026-01 | Dissecting Multimodal In-Context Learning: Modality Asymmetries and Circuit Dynamics in modern Transformers | mech | metadata |  |
| 978 | 2601.21204 | 2026-01 | Scaling Embeddings Outperforms Scaling Experts in Language Models | s2cited:2612.13575,fresh6 | metadata |  |
| 979 | 2601.21360 | 2026-01 | The Compliance Paradox: Semantic-Instruction Decoupling in Automated Academic Code Evaluation | fresh6 | metadata |  |
| 980 | 2601.21461 | 2026-01 | L$^3$: Large Lookup Layers | s2cited:2612.13575 | metadata |  |
| 981 | 2601.21744 | 2026-01 | Temporal Guidance for Large Language Models | fresh6 | metadata |  |
| 982 | 2601.22156 | 2026-01 | Hybrid Linear Attention Done Right: Efficient Distillation and Effective Architectures for Extremely Long Cont | s2cited:2612.18111 | metadata |  |
| 983 | 2601.22203 | 2026-01 | Beyond Conditional Computation: Retrieval-Augmented Genomic Foundation Models with Gengram | s2cited:2612.08990 | metadata |  |
| 984 | 2601.22629 | 2026-01 | Denoising Time Matters:Diverse Generation in Diffusion Language Models | fresh6 | metadata |  |
| 985 | 2601.22654 | 2026-01 | Parameter conditioned interpretable U-Net surrogate model for data-driven predictions of convection-diffusion- | fresh6 | metadata |  |
| 986 | 2601.22887 | 2026-01 | MoVE: Mixture of Value Embeddings -- A New Axis for Scaling Parametric Memory in Autoregressive Models | s2cited:2612.13575 | metadata |  |
| 987 | 2602.00217 | 2026-01 | Dispersion Loss Counteracts Embedding Condensation and Improves Generalization in Small Language Models | fresh6 | metadata |  |
| 988 | 2602.00482 | 2026-01 | AREAL-DTA: Dynamic Tree Attention for Efficient Reinforcement Learning of Large Language Models | fresh6 | metadata |  |
| 989 | 2602.00770 | 2026-01 | Reasoning as State Transition: A Representational Analysis of Reasoning Evolution in Large Language Models | fresh6 | metadata |  |
| 990 | 2602.00800 | 2026-01 | JTok: On Token Embedding as another Axis of Scaling Law via Joint Token Self-modulation | s2cited:2612.13575 | metadata |  |
| 991 | 2602.01090 | 2026-02 | Hard Constraints Meet Soft Generation: Guaranteed Feasibility for LLM-based Combinatorial Optimization | fresh6 | metadata |  |
| 992 | 2602.02195 | 2026-02 | State Rank Dynamics in Linear Attention LLMs | s2cited:2612.28739 | metadata |  |
| 993 | 2602.03160 | 2026-02 | VALUEFLOW: Toward Pluralistic and Steerable Value-based Alignment in Large Language Models | fresh6 | metadata |  |
| 994 | 2602.03297 | 2026-02 | Lipschitz Multiscale Deep Equilibrium Models: A Theoretically Guaranteed and Accelerated Approach | arch | metadata |  |
| 995 | 2602.03359 | 2026-02 | MeKi: Memory-based Expert Knowledge Injection for Efficient LLM Scaling | s2cited:2612.13575 | metadata |  |
| 996 | 2602.04089 | 2026-02 | Scaling In-Context Online Learning Capability of LLMs via Cross-Episode Meta-RL | fresh6 | metadata |  |
| 997 | 2602.06036 | 2026-02 | DFlash: Block Diffusion for Flash Speculative Decoding | s2cited:2612.11533 | metadata |  |
| 998 | 2602.06384 | 2026-02 | FMBench: Adaptive Large Language Model Output Formatting | fresh6 | metadata |  |
| 999 | 2602.07265 | 2026-02 | XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference | fresh6 | metadata |  |
| 1000 | 2602.07627 | 2026-02 | Series-Parallel-Loop Decompositions of Control-flow Graphs | fresh6 | metadata |  |
| 1001 | 2602.08948 | 2026-02 | CoRefine: Confidence-Guided Self-Refinement for Adaptive Test-Time Compute | fresh6 | metadata |  |
| 1002 | 2602.09131 | 2026-02 | PICASSO: Scaling CHERI Use-After-Free Protection to Millions of Allocations using Colored Capabilities | fresh6 | metadata |  |
| 1003 | 2602.09992 | 2026-02 | A Unified Assessment of the Poverty of the Stimulus Argument for Neural Language Models | fresh6 | metadata |  |
| 1004 | 2602.10603 | 2026-02 | dnaHNet: A Scalable and Hierarchical Foundation Model for Genomic Sequence Learning | byte | metadata |  |
| 1005 | 2602.10639 | 2026-02 | VideoSTF: Stress-Testing Output Repetition in Video Large Language Models | fresh6 | metadata |  |
| 1006 | 2602.11040 | 2026-02 | Learning Page Order in Shuffled WOO Releases | fresh6 | metadata |  |
| 1007 | 2602.11219 | 2026-02 | Structurally Separated Uncertainty in Supervised Latent Variable Models | fresh6 | metadata |  |
| 1008 | 2602.11374 | 2026-02 | Retrieval-Aware Distillation for Transformer-SSM Hybrids | s2cited:2612.06276 | metadata |  |
| 1009 | 2602.12192 | 2026-02 | Query-focused and Memory-aware Reranker for Long Context Processing | fresh6 | metadata |  |
| 1010 | 2602.12405 | 2026-02 | Self-Refining Vision Language Model for Robotic Failure Detection and Reasoning | fresh6 | metadata |  |
| 1011 | 2602.12429 | 2026-02 | Stabilizing Native Low-Rank LLM Pretraining | fresh6 | metadata |  |
| 1012 | 2602.12566 | 2026-02 | To Mix or To Merge: Toward Multi-Domain Reinforcement Learning for Large Language Models | fresh6 | metadata |  |
| 1013 | 2602.12957 | 2026-02 | HSD: Training-Free Acceleration for Document Parsing Vision-Language Models with Hierarchical Speculative Deco | fresh6 | metadata |  |
| 1014 | 2602.13091 | 2026-02 | BAAF: Universal Transformation of One-Class Classifiers for Unsupervised Image Anomaly Detection | arch | metadata |  |
| 1015 | 2602.13248 | 2026-02 | X-Blocks: Linguistic Building Blocks of Natural Language Explanations for Automated Vehicles | fresh6 | metadata |  |
| 1016 | 2602.13551 | 2026-02 | Small Reward Models via Backward Inference | fresh6 | metadata |  |
| 1017 | 2602.13773 | 2026-02 | On Representation Redundancy in Large-Scale Instruction Tuning Data Selection | fresh6 | metadata |  |
| 1018 | 2602.14209 | 2026-02 | MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM | fresh6 | metadata |  |
| 1019 | 2602.15139 | 2026-02 | CGRA-DeBERTa Concept Guided Residual Augmentation Transformer for Theologically Islamic Understanding | fresh6 | metadata |  |
| 1020 | 2602.15318 | 2026-02 | Sparrow: Text-Anchored Window Attention with Visual-Semantic Glimpsing for Speculative Decoding in Video LLMs | fresh6 | metadata |  |
| 1021 | 2602.15350 | 2026-02 | Fine-Tuning LLMs to Generate Economical and Reliable Actions for the Power Grid | fresh6 | metadata |  |
| 1022 | 2602.15763 | 2026-02 | GLM-5: from Vibe Coding to Agentic Engineering | s2cited:2612.15197 | metadata |  |
| 1023 | 2602.15781 | 2026-02 | Neural Scaling Laws for Boosted Jet Tagging | fresh6 | metadata |  |
| 1024 | 2602.16052 | 2026-02 | MoE-Spec: Expert Budgeting for Efficient Speculative Decoding | fresh6 | metadata |  |
| 1025 | 2602.16169 | 2026-02 | Unlocking Continuous Diffusion Language Models via Discrete Stochastic Localization | fresh6 | metadata |  |
| 1026 | 2602.16760 | 2026-02 | Privacy-Aware Split Inference with Speculative Decoding for Large Language Models over Wide-Area Networks | fresh6 | metadata |  |
| 1027 | 2602.17027 | 2026-02 | Transforming Behavioral Neuroscience Discovery with In-Context Learning and AI-Enhanced Tensor Methods | mech | metadata |  |
| 1028 | 2602.19091 | 2026-02 | CREM: Compression-Driven Representation Enhancement for Multimodal Retrieval and Comprehension | fresh6 | metadata |  |
| 1029 | 2602.19580 | 2026-02 | Leap+Verify: Regime-Adaptive Speculative Weight Prediction for Accelerating Neural Network Training | fresh6 | metadata |  |
| 1030 | 2602.19626 | 2026-02 | Nacrith: Neural Lossless Compression via Ensemble Context Modeling and High-Precision CDF Coding | fresh6 | metadata |  |
| 1031 | 2602.20570 | 2026-02 | Sterile Neutrino as an Asymmetric Dark Matter | fresh6 | metadata |  |
| 1032 | 2602.21224 | 2026-02 | Make Every Draft Count: Hidden State based Speculative Decoding | fresh6 | metadata |  |
| 1033 | 2602.21545 | 2026-02 | MUON+: Towards More Effective Muon via One Additional Normalization Step for LLM Pre-training | fresh6 | metadata |  |
| 1034 | 2602.21548 | 2026-02 | DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference | s2cited:2612.15197 | metadata |  |
| 1035 | 2602.22125 | 2026-02 | IndicIFEval: A Benchmark for Verifiable Instruction-Following Evaluation in 14 Indic Languages | fresh6 | metadata |  |
| 1036 | 2602.22538 | 2026-02 | RAIN-Merging: A Gradient-Free Method to Enhance Instruction Following in Large Reasoning Models with Preserved | fresh6 | metadata |  |
| 1037 | 2602.22706 | 2026-02 | LLM-driven discovery for carbon allotropes with bond-network entropy | fresh6 | metadata |  |
| 1038 | 2602.22868 | 2026-02 | Rejection Mixing: Fast Semantic Propagation of Mask Tokens for Efficient DLLM Inference | fresh6 | metadata |  |
| 1039 | 2602.22962 | 2026-02 | Scaling Laws of Global Weather Models | fresh6 | metadata |  |
| 1040 | 2602.23312 | 2026-02 | Evaluating Zero-Shot and One-Shot Adaptation of Small Language Models in Leader-Follower Interaction | fresh6 | metadata |  |
| 1041 | 2602.23845 | 2026-02 | CLFEC: A New Task for Unified Linguistic and Factual Error Correction in paragraph-level Chinese Professional  | fresh6 | metadata |  |
| 1042 | 2602.23869 | 2026-02 | Open-Vocabulary Semantic Segmentation in Remote Sensing via Hierarchical Attention Masking and Model Compositi | fresh6 | metadata |  |
| 1043 | 2602.24174 | 2026-02 | Task-Centric Acceleration of Small-Language Models | fresh6 | metadata |  |
| 1044 | 2602.24281 | 2026-02 | Memory Caching: RNNs with Growing Memory | s2cited:2612.06276 | metadata |  |
| 1045 | 2603.00029 | 2026-02 | Embracing Anisotropy: Turning Massive Activations into Interpretable Control Knobs for Large Language Models | fresh6 | metadata |  |
| 1046 | 2603.00311 | 2026-02 | Towards the Systematic Testing of Regular Expression Engines | fresh6 | metadata |  |
| 1047 | 2603.06635 | 2026-02 | Graph Property Inference in Small Language Models: Effects of Representation and Reasoning Strategy | fresh6 | metadata |  |
| 1048 | 2603.09978 | 2026-02 | One Model, Many Skills: Parameter-Efficient Fine-Tuning for Multitask Code Analysis | fresh6 | metadata |  |
| 1049 | 2603.09983 | 2026-02 | MoE-SpAc: Efficient MoE Inference Based on Speculative Activation Utility in Heterogeneous Edge Scenarios | fresh6 | metadata |  |
| 1050 | 2603.13255 | 2026-02 | The Ghost in the Grammar: Methodological Anthropomorphism in AI Safety Evaluations | fresh6 | metadata |  |
| 1051 | 2603.01399 | 2026-03 | Quasar: Quantized Self-Speculative Acceleration for Rapid Inference via Memory-Efficient Verification | fresh6 | metadata |  |
| 1052 | 2603.02531 | 2026-03 | Guidance Ends When Reading Ends: Retrieval-Gated Attention Guidance for Diffusion Models through a Hopfield Le | arch | metadata |  |
| 1053 | 2603.02597 | 2026-03 | GPUTOK: GPU Accelerated Byte Level BPE Tokenization | byte | metadata |  |
| 1054 | 2603.02874 | 2026-03 | Retrievit: In-context Retrieval Capabilities of Transformers, State Space Models, and Hybrid Architectures | fresh6 | metadata |  |
| 1055 | 2603.02885 | 2026-03 | MuxTune: Efficient Multi-Task LLM Fine-Tuning in Multi-Tenant Datacenters via Spatial-Temporal Backbone Multip | fresh6 | metadata |  |
| 1056 | 2603.03278 | 2026-03 | Tether: Autonomous Functional Play with Correspondence-Driven Trajectory Warping | fresh6 | metadata |  |
| 1057 | 2603.03957 | 2026-03 | ArthroCut: Autonomous Policy Learning for Robotic Bone Resection in Knee Arthroplasty | fresh6 | metadata |  |
| 1058 | 2603.04348 | 2026-03 | RANGER: Sparsely-Gated Mixture-of-Experts with Adaptive Retrieval Re-ranking for Pathology Report Generation | moe | metadata |  |
| 1059 | 2603.04945 | 2026-03 | Federated Heterogeneous Language Model Optimization for Hybrid Automatic Speech Recognition | fresh6 | metadata |  |
| 1060 | 2603.05451 | 2026-03 | FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling | s2cited:2612.06276 | metadata |  |
| 1061 | 2603.05498 | 2026-03 | The Spike, the Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks | s2cited:2611.20403 | metadata |  |
| 1062 | 2603.05540 | 2026-03 | Attention Meets Reachability: Structural Equivalence and Efficiency in Grammar-Constrained LLM Decoding | fresh6 | metadata |  |
| 1063 | 2603.05776 | 2026-03 | PVminerLLM: Structured Extraction of Patient Voice from Patient-Generated Text using Large Language Models | fresh6 | metadata |  |
| 1064 | 2603.06003 | 2026-03 | EvoESAP: Non-Uniform Expert Pruning for Sparse MoE | fresh6 | metadata |  |
| 1065 | 2603.07107 | 2026-03 | Efficient Personalized Reranking with Semi-Autoregressive Generation and Online Knowledge Distillation | fresh6 | metadata |  |
| 1066 | 2603.08088 | 2026-03 | EAGLE-Pangu: Accelerator-Safe Tree Speculative Decoding on Ascend NPUs | fresh6 | metadata |  |
| 1067 | 2603.09232 | 2026-03 | How Contrastive Decoding Enhances Large Audio Language Models | fresh6 | metadata |  |
| 1068 | 2603.09313 | 2026-03 | Curveball Steering: The Right Direction To Steer Isn't Always Linear | fresh6 | metadata |  |
| 1069 | 2603.09872 | 2026-03 | N-gram-like Language Models Predict Naturalistic Reading Time Best | fresh6 | metadata |  |
| 1070 | 2603.10087 | 2026-03 | Pooling Engram Conditional Memory in Large Language Models using CXL | s2cited:2612.13575 | metadata |  |
| 1071 | 2603.10091 | 2026-03 | Multi-Stream Perturbation Attack: Breaking Safety Alignment of Thinking LLMs Through Concurrent Task Interfere | fresh6 | metadata |  |
| 1072 | 2603.10524 | 2026-03 | AILS-NTUA at SemEval-2026 Task 8: Evaluating Multi-Turn RAG Conversations | fresh6 | metadata |  |
| 1073 | 2603.10963 | 2026-03 | Pointy - A Lightweight Transformer for Point Cloud Foundation Models | byte | metadata |  |
| 1074 | 2603.11650 | 2026-03 | QChunker: Learning Question-Aware Text Chunking for Domain RAG via Multi-Agent Debate | fresh6 | metadata |  |
| 1075 | 2603.12151 | 2026-03 | IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL | fresh6 | metadata |  |
| 1076 | 2603.12166 | 2026-03 | LatentGeo: Learnable Auxiliary Constructions in Latent Space for Multimodal Geometric Reasoning | fresh6 | metadata |  |
| 1077 | 2603.12625 | 2026-03 | VLM4Rec: Multimodal Semantic Representation for Recommendation with Large Vision-Language Models | fresh6 | metadata |  |
| 1078 | 2603.13169 | 2026-03 | Circuit Optimization for Universality Transformation | arch | metadata |  |
| 1079 | 2603.13359 | 2026-03 | From Refusal Tokens to Refusal Control: Discovering and Steering Category-Specific Refusal Directions | fresh6 | metadata |  |
| 1080 | 2603.13830 | 2026-03 | Early Rug Pull Warning for BSC Meme Tokens via Multi-Granularity Wash-Trading Pattern Profiling | fresh6 | metadata |  |
| 1081 | 2603.14005 | 2026-03 | Towards Generalizable Deepfake Detection via Real Distribution Bias Correction | fresh6 | metadata |  |
| 1082 | 2603.14938 | 2026-03 | FAR-Drive: Frame-AutoRegressive Video Generation for Autonomous Driving | fresh6 | metadata |  |
| 1083 | 2603.15031 | 2026-03 | Attention Residuals | s2cited:2610.12495 | metadata |  |
| 1084 | 2603.15034 | 2026-03 | Interpretable Predictability-Based AI Text Detection: A Replication Study | fresh6 | metadata |  |
| 1085 | 2603.15040 | 2026-03 | The ALMA-QUARKS Survey: Evidence of an Explosive Molecular Outflow in IRAS 15520--5234 | fresh6 | metadata |  |
| 1086 | 2603.15569 | 2026-03 | Mamba-3: Improved Sequence Modeling using State Space Principles | s2cited:2612.06276 | metadata |  |
| 1087 | 2603.15723 | 2026-03 | Context-Length Robustness in Question Answering Models: A Comparative Empirical Study | fresh6 | metadata |  |
| 1088 | 2603.15953 | 2026-03 | A Family of LLMs Liberated from Static Vocabularies | byte | metadata |  |
| 1089 | 2603.16219 | 2026-03 | SpecSteer: Synergizing Local Context and Global Reasoning for Efficient Personalized Generation | fresh6 | metadata |  |
| 1090 | 2603.16917 | 2026-03 | HoloByte: Continuous Hyperspherical Distillation for Tokenizer-Free Modeling | byte | metadata |  |
| 1091 | 2603.17771 | 2026-03 | Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers | s2cited:2611.20403 | metadata |  |
| 1092 | 2603.17942 | 2026-03 | Efficient Training-Free Multi-Token Prediction via Embedding-Space Probing | fresh6 | metadata |  |
| 1093 | 2603.19086 | 2026-03 | In the Margins: An Empirical Study of Ethereum Inscriptions | fresh6 | metadata |  |
| 1094 | 2603.19172 | 2026-03 | DyMoE: Dynamic Expert Orchestration with Mixed-Precision Quantization for Efficient MoE Inference on Edge | s2cited:2612.20456 | metadata |  |
| 1095 | 2603.19418 | 2026-03 | Speculative Policy Orchestration: A Latency-Resilient Framework for Cloud-Robotic Manipulation | fresh6 | metadata |  |
| 1096 | 2603.19714 | 2026-03 | LoopRPT: Reinforcement Pre-Training for Looped Language Models | fresh6 | metadata |  |
| 1097 | 2603.20187 | 2026-03 | NOUS: Video-Driven 3D Human Reaction Generation via Observation-Reaction Mutual Steering | fresh6 | metadata |  |
| 1098 | 2603.20225 | 2026-03 | The Arrival of AGI? When Expert Personas Exceed Expert Benchmarks | fresh6 | metadata |  |
| 1099 | 2603.20586 | 2026-03 | MKA: Memory-Keyed Attention for Efficient Long-Context Reasoning | fresh6 | metadata |  |
| 1100 | 2603.20732 | 2026-03 | MzansiText and MzansiLM: An Open Corpus and Decoder-Only Language Model for South African Languages | fresh6 | metadata |  |
| 1101 | 2603.20854 | 2026-03 | SozKZ: Training Efficient Small Language Models for Kazakh from Scratch | fresh6 | metadata |  |
| 1102 | 2603.21056 | 2026-03 | Semi-Supervised Learning with Balanced Deep Representation Distributions | fresh6 | metadata |  |
| 1103 | 2603.21086 | 2026-03 | DGRNet: Disagreement-Guided Refinement for Uncertainty-Aware Brain Tumor Segmentation | fresh6 | metadata |  |
| 1104 | 2603.21103 | 2026-03 | On the origin of the strong internal magnetic fields of central compact objects | fresh6 | metadata |  |
| 1105 | 2603.21317 | 2026-03 | Stream separation improves Bregman conditioning in transformers | fresh6 | metadata |  |
| 1106 | 2603.22075 | 2026-03 | Autoregressive vs. Masked Diffusion Language Models: A Controlled Comparison | fresh6 | metadata |  |
| 1107 | 2603.22276 | 2026-03 | Scaling DoRA: High-Rank Adaptation via Factored Norms and Fused Kernels | fresh6 | metadata |  |
| 1108 | 2603.22333 | 2026-03 | Graph Signal Processing Meets Mamba2: Adaptive Filter Bank via Delta Modulation | s2cited:2611.20403 | metadata |  |
| 1109 | 2603.22629 | 2026-03 | LGSE: Lexically Grounded Subword Embedding Initialization for Low-Resource Language Adaptation | fresh6 | metadata |  |
| 1110 | 2603.22911 | 2026-03 | ForestPrune: High-ratio Visual Token Compression for Video Multimodal Large Language Models via Spatial-Tempor | fresh6 | metadata |  |
| 1111 | 2603.23530 | 2026-03 | Did You Forget What I Asked? Prospective Memory Failures in Large Language Models | fresh6 | metadata |  |
| 1112 | 2603.23618 | 2026-03 | Set Transformer-Based Beamforming Design for Cell-Free Integrated Sensing and Communication | fresh6 | metadata |  |
| 1113 | 2603.23749 | 2026-03 | Efficient Benchmarking of AI Agents | fresh6 | metadata |  |
| 1114 | 2603.24204 | 2026-03 | SumRank: Aligning Summarization Models for Long-Document Listwise Reranking | fresh6 | metadata |  |
| 1115 | 2603.24432 | 2026-03 | What and When to Learn: CURriculum Ranking Loss for Large-Scale Speaker Verification | fresh6 | metadata |  |
| 1116 | 2603.25091 | 2026-03 | Pixelis: Reasoning in Pixels, from Seeing to Acting | fresh6 | metadata |  |
| 1117 | 2603.25241 | 2026-03 | Offline Decision Transformers for Neural Combinatorial Optimization: Surpassing Heuristics on the Traveling Sa | fresh6 | metadata |  |
| 1118 | 2603.26323 | 2026-03 | From Human Cognition to Neural Activations: Probing the Computational Primitives of Spatial Reasoning in LLMs | fresh6 | metadata |  |
| 1119 | 2603.27281 | 2026-03 | HiFlow: Tokenization-Free Scale-Wise Autoregressive Policy Learning via Flow Matching | byte | metadata |  |
| 1120 | 2603.27371 | 2026-03 | HMPDM: A Diffusion Model for Driving Video Prediction with Historical Motion Priors | fresh6 | metadata |  |
| 1121 | 2603.27905 | 2026-03 | ATLAS-RTC: Closing the Loop on LLM Agent Output with Token-Level Runtime Control | fresh6 | metadata |  |
| 1122 | 2603.28028 | 2026-03 | Efficient Domain Adaptation for Text Line Recognition via Decoupled Language Models | byte | metadata |  |
| 1123 | 2603.28426 | 2026-03 | Structural-Ambiguity-Aware Translation from Natural Language to Signal Temporal Logic | fresh6 | metadata |  |
| 1124 | 2603.28859 | 2026-03 | Neutrinos as Dark Matter | fresh6 | metadata |  |
| 1125 | 2603.29068 | 2026-03 | ARCS: Autoregressive Circuit Synthesis with Topology-Aware Graph Attention and Spec Conditioning | fresh6 | metadata |  |
| 1126 | 2604.00013 | 2026-03 | C2F-Thinker: Coarse-to-Fine Reasoning with Hint-Guided Reinforcement Learning for Multimodal Sentiment Analysi | fresh6 | metadata |  |
| 1127 | 2604.02367 | 2026-03 | Evaluating Small Language Models for Front-Door Routing: A Harmonized Benchmark and Synthetic-Traffic Experime | fresh6 | metadata |  |
| 1128 | 2604.09603 | 2026-03 | ECHO: Elastic Speculative Decoding with Sparse Gating for High-Concurrency Scenarios | moe | metadata |  |
| 1129 | 2605.12510 | 2026-03 | WhatsApp Vaccine Discourse (WhaVax): An Expert-Annotated Dataset and Benchmark for Health Misinformation Detec | fresh6 | metadata |  |
| 1130 | 2605.28822 | 2026-03 | Lightweight Multimodal LLM-Enabled Cost-Effective Defect Grading of Power Transmission Equipment | fresh6 | metadata |  |
| 1131 | 2604.00586 | 2026-04 | More Human, More Efficient: Aligning Annotations with Quantized SLMs | fresh6 | metadata |  |
| 1132 | 2604.00767 | 2026-04 | ActivityNarrated: An Open-Ended Narrative Paradigm for Wearable Human Activity Understanding | fresh6 | metadata |  |
| 1133 | 2604.01094 | 2026-04 | Temporal Dependencies in In-Context Learning: The Role of Induction Heads | mech | metadata |  |
| 1134 | 2604.01965 | 2026-04 | Do We Need Bigger Models for Science? Task-Aware Retrieval with Small Language Models | fresh6 | metadata |  |
| 1135 | 2604.01987 | 2026-04 | Curia-2: Scaling Self-Supervised Learning for Radiology Foundation Models | fresh6 | metadata |  |
| 1136 | 2604.02028 | 2026-04 | Why Gaussian Diffusion Models Fail on Discrete Data and How to Prevent It? | fresh6 | metadata |  |
| 1137 | 2604.02047 | 2026-04 | Goose: Anisotropic Speculation Trees for Training-Free Speculative Decoding | fresh6 | metadata |  |
| 1138 | 2604.02149 | 2026-04 | AEGIS: Adversarial Entropy-Guided Immune System -- Thermodynamic State Space Models for Zero-Day Network Evasi | byte | metadata |  |
| 1139 | 2604.02327 | 2026-04 | Steerable Visual Representations | fresh6 | metadata |  |
| 1140 | 2604.02605 | 2026-04 | Do Audio-Visual Large Language Models Really See and Hear? | fresh6 | metadata |  |
| 1141 | 2604.02608 | 2026-04 | Steerable but Not Decodable: Function Vectors Operate Beyond the Logit Lens | fresh6 | metadata |  |
| 1142 | 2604.02965 | 2026-04 | Open-Loop Planning, Closed-Loop Verification: Speculative Verification for VLA | fresh6 | metadata |  |
| 1143 | 2604.03614 | 2026-04 | One-Shot Localisation of the Global Minimum of a Noisy One-Dimensional Function: A Controlled Comparison of an | fresh6 | metadata |  |
| 1144 | 2604.03642 | 2026-04 | LLM-based Listwise Reranking under the Effect of Positional Bias | fresh6 | metadata |  |
| 1145 | 2604.03673 | 2026-04 | 'Layer su Layer': Identifying and Disambiguating the Italian NPN Construction in BERT's family | fresh6 | metadata |  |
| 1146 | 2604.04064 | 2026-04 | Extracting and Steering Emotion Representations in Small Language Models: A Methodological Comparison | fresh6 | metadata |  |
| 1147 | 2604.04230 | 2026-04 | Congestion or Temperature? Expert Routing as a Mean-Field Game, Tested Across Mixture-of-Experts Training | cited:2608.06398 | metadata |  |
| 1148 | 2604.04411 | 2026-04 | Responses Fall Short of Understanding: Revealing the Gap between Internal Representations and Responses in Vis | fresh6 | metadata |  |
| 1149 | 2604.04458 | 2026-04 | Nonparametric Identification and Estimation of Production Functions Invariant to Productivity Dynamics | fresh6 | metadata |  |
| 1150 | 2604.05535 | 2026-04 | SignalClaw: LLM-Guided Evolutionary Synthesis of Interpretable Traffic Signal Control Skills | fresh6 | metadata |  |
| 1151 | 2604.05551 | 2026-04 | FastDiSS: Few-step Match Many-step Diffusion Language Model on Sequence-to-Sequence Generation--Full Version | fresh6 | metadata |  |
| 1152 | 2604.05983 | 2026-04 | Arch: An AI-Native Hardware Description Language for Register-Transfer Clocked Hardware Design | fresh6 | metadata |  |
| 1153 | 2604.06356 | 2026-04 | In-Context Learning in Speech Language Models: Analyzing the Role of Acoustic Features, Linguistic Structure,  | mech | metadata |  |
| 1154 | 2604.06421 | 2026-04 | State-of-the-Art Arabic Language Modeling with Sparse MoE Fine-Tuning and Chain-of-Thought Distillation | fresh6 | metadata |  |
| 1155 | 2604.06725 | 2026-04 | Enhancing MLLM Spatial Understanding via Active 3D Scene Exploration for Multi-Perspective Reasoning | fresh6 | metadata |  |
| 1156 | 2604.07382 | 2026-04 | Latent Structure of Affective Representations in Large Language Models | fresh6 | metadata |  |
| 1157 | 2604.07814 | 2026-04 | AgriChain Visually Grounded Expert Verified Reasoning for Interpretable Agricultural Vision Language Models | fresh6 | metadata |  |
| 1158 | 2604.07886 | 2026-04 | Linear Representations of Hierarchical Concepts in Language Models | fresh6 | metadata |  |
| 1159 | 2604.07969 | 2026-04 | Kathleen: Oscillator-Based Byte-Level Text Classification Without Tokenization or Attention | byte | metadata |  |
| 1160 | 2604.08181 | 2026-04 | Long-Term Embeddings for Balanced Personalization | fresh6 | metadata |  |
| 1161 | 2604.08302 | 2026-04 | DMax: Aggressive Parallel Decoding for dLLMs | fresh6 | metadata |  |
| 1162 | 2604.08445 | 2026-04 | PG-MDP: Profile-Guided Memory Dependence Prediction for Area-Constrained Cores | fresh6 | metadata |  |
| 1163 | 2604.08764 | 2026-04 | Revisiting Anisotropy in Language Transformers: The Geometry of Learning Dynamics | fresh6 | metadata |  |
| 1164 | 2604.08964 | 2026-04 | Breaking Block Boundaries: Anchor-based History-stable Decoding for Diffusion Large Language Models | fresh6 | metadata |  |
| 1165 | 2604.09492 | 2026-04 | Generate to Accelerate: Improved Reranking via LLM-Generated Pivot Documents | fresh6 | metadata |  |
| 1166 | 2604.09737 | 2026-04 | STaR-DRO: Stateful Tsallis Reweighting for Group-Robust Structured Prediction | fresh6 | metadata |  |
| 1167 | 2604.09791 | 2026-04 | Pioneer Agent: Continual Improvement of Small Language Models in Production | fresh6 | metadata |  |
| 1168 | 2604.10150 | 2026-04 | Learning from Emptiness: De-biasing Listwise Rerankers with Content-Agnostic Probability Calibration | fresh6 | metadata |  |
| 1169 | 2604.10152 | 2026-04 | SpecMoE: A Fast and Efficient Mixture-of-Experts Inference via Self-Assisted Speculative Decoding | fresh6 | metadata |  |
| 1170 | 2604.10212 | 2026-04 | Relational Probing: LM-to-Graph Adaptation for Financial Prediction | fresh6 | metadata |  |
| 1171 | 2604.10436 | 2026-04 | SignReasoner: Compositional Reasoning for Complex Traffic Sign Understanding via Functional Structure Units | fresh6 | metadata |  |
| 1172 | 2604.10643 | 2026-04 | LogitDynamics: Reliable ViT Error Detection from Layerwise Logit Trajectories | fresh6 | metadata |  |
| 1173 | 2604.10786 | 2026-04 | Do BERT Embeddings Encode Narrative Dimensions? A Token-Level Probing Analysis of Time, Space, Causality, and  | fresh6 | metadata |  |
| 1174 | 2604.11010 | 2026-04 | Byte-level generative predictions for forensics multimedia carving | byte | metadata |  |
| 1175 | 2604.11050 | 2026-04 | Shared Emotion Geometry Across Small Language Models: A Cross-Architecture Study of Representation, Behavior,  | fresh6 | metadata |  |
| 1176 | 2604.11279 | 2026-04 | A Deep Equilibrium Network for Hyperspectral Unmixing | arch | metadata |  |
| 1177 | 2604.11748 | 2026-04 | LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling | fresh6 | metadata |  |
| 1178 | 2604.11962 | 2026-04 | The Linear Centroids Hypothesis: Features as Directions Learned by Local Experts | fresh6 | metadata |  |
| 1179 | 2604.12115 | 2026-04 | HTDC: Hesitation-Triggered Differential Calibration for Mitigating Hallucination in Large Vision-Language Mode | fresh6 | metadata |  |
| 1180 | 2604.12151 | 2026-04 | Distinct mechanisms underlying in-context learning in transformers | mech | metadata |  |
| 1181 | 2604.12321 | 2026-04 | ToxiTrace: Gradient-Aligned Training for Explainable Chinese Toxicity Detection | fresh6 | metadata |  |
| 1182 | 2604.12359 | 2026-04 | Compiling Activation Steering into Weights via Null-Space Constraints for Stealthy Backdoors | s2cited:2612.04520 | metadata |  |
| 1183 | 2604.12374 | 2026-04 | Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning | fresh6 | metadata |  |
| 1184 | 2604.12946 | 2026-04 | Parcae: Scaling Laws For Stable Looped Language Models | s2cited:2612.20448 | metadata |  |
| 1185 | 2604.13103 | 2026-04 | Fairness in Multi-Agent Systems for Software Engineering: An SDLC-Oriented Rapid Review | fresh6 | metadata |  |
| 1186 | 2604.13634 | 2026-04 | Calibrated Speculative Decoding: Frequency-Guided Candidate Selection for Efficient Inference | fresh6 | metadata |  |
| 1187 | 2604.13970 | 2026-04 | MApLe: Multi-instance Alignment of Diagnostic Reports and Large Medical Images | fresh6 | metadata |  |
| 1188 | 2604.14442 | 2026-04 | Hierarchical vs. Flat Iteration in Shared-Weight Transformers | fresh6 | metadata |  |
| 1189 | 2604.14463 | 2026-04 | Psychological Steering of Large Language Models | fresh6 | metadata |  |
| 1190 | 2604.14626 | 2026-04 | ELMoE-3D: Leveraging Intrinsic Elasticity of MoE for Hybrid-Bonding-Enabled Self-Speculative Decoding in On-Pr | fresh6 | metadata |  |
| 1191 | 2604.14682 | 2026-04 | Acceptance Dynamics Across Cognitive Domains in Speculative Decoding | fresh6 | metadata |  |
| 1192 | 2604.14828 | 2026-04 | Pangu-ACE: Adaptive Cascaded Experts for Educational Response Generation on EduBench | fresh6 | metadata |  |
| 1193 | 2604.15009 | 2026-04 | Towards Faster Language Model Inference Using Mixture-of-Experts Flow Matching | fresh6 | metadata |  |
| 1194 | 2604.15294 | 2026-04 | How Do LLMs and VLMs Understand Viewpoint Rotation Without Vision? An Interpretability Study | fresh6 | metadata |  |
| 1195 | 2604.15621 | 2026-04 | Rethinking the Necessity of Adaptive Retrieval-Augmented Generation through the Lens of Adaptive Listwise Rank | fresh6 | metadata |  |
| 1196 | 2604.15672 | 2026-04 | Faster LLM Inference via Sequential Monte Carlo | fresh6 | metadata |  |
| 1197 | 2604.15750 | 2026-04 | DepCap: Adaptive Block-Wise Parallel Decoding for Efficient Diffusion LM Inference | fresh6 | metadata |  |
| 1198 | 2604.15804 | 2026-04 | Qwen3.5-Omni Technical Report | s2cited:2612.25687 | metadata |  |
| 1199 | 2604.16067 | 2026-04 | AEGIS: Anchor-Enforced Gradient Isolation for Knowledge-Preserving Vision-Language-Action Fine-Tuning | fresh6 | metadata |  |
| 1200 | 2604.16441 | 2026-04 | iPhoneme: Brain-to-Text Communication for ALS Using ConformerXL Decoding | fresh6 | metadata |  |
| 1201 | 2604.16902 | 2026-04 | Beyond Text-Dominance: Understanding Modality Preference of Omni-modal Large Language Models | fresh6 | metadata |  |
| 1202 | 2604.17237 | 2026-04 | HeadRank: Decoding-Free Passage Reranking via Preference-Aligned Attention Heads | fresh6 | metadata |  |
| 1203 | 2604.17397 | 2026-04 | Speculative Decoding for Autoregressive Video Generation | fresh6 | metadata |  |
| 1204 | 2604.17794 | 2026-04 | Bridging the Reasoning Gap in Vietnamese with Small Language Models via Test-Time Scaling | fresh6 | metadata |  |
| 1205 | 2604.17827 | 2026-04 | Local-First Intelligence via Proactive SLM Collaborating with Feedback-Providing LLM | fresh6 | metadata |  |
| 1206 | 2604.17998 | 2026-04 | Causally-Constrained Probabilistic Forecasting for Time-Series Anomaly Detection | fresh6 | metadata |  |
| 1207 | 2604.18170 | 2026-04 | Copy-as-Decode: Grammar-Constrained Parallel Prefill for LLM Editing | fresh6 | metadata |  |
| 1208 | 2604.19157 | 2026-04 | SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving | s2cited:2612.22714 | metadata |  |
| 1209 | 2604.19344 | 2026-04 | Quadruped Agile Locomotion: Sparsely Gated Mixture of Experts with Visual Input | moe | metadata |  |
| 1210 | 2604.19520 | 2026-04 | SimDiff: Depth Pruning via Similarity and Difference | s2cited:2612.27951 | metadata |  |
| 1211 | 2604.19793 | 2026-04 | SkillGraph: Graph Foundation Priors for LLM Agent Tool Sequence Recommendation | fresh6 | metadata |  |
| 1212 | 2604.19899 | 2026-04 | A Reproducibility Study of Metacognitive Retrieval-Augmented Generation | fresh6 | metadata |  |
| 1213 | 2604.20273 | 2026-04 | ActuBench: A Multi-Agent LLM Pipeline for Generation and Evaluation of Actuarial Reasoning Tasks | fresh6 | metadata |  |
| 1214 | 2604.20429 | 2026-04 | Fast-then-Fine: A Two-Stage Framework with Multi-Granular Representation for Cross-Modal Retrieval in Remote S | fresh6 | metadata |  |
| 1215 | 2604.20675 | 2026-04 | Improving clinical interpretability of linear neuroimaging models through feature whitening | fresh6 | metadata |  |
| 1216 | 2604.20813 | 2026-04 | Adapting TrOCR for Printed Tigrinya Text Recognition: Word-Aware Loss Weighting for Cross-Script Transfer Lear | byte | metadata |  |
| 1217 | 2604.21100 | 2026-04 | Preconditioned DeltaNet: Curvature-aware Sequence Modeling for Linear Recurrences | s2cited:2611.32063 | metadata |  |
| 1218 | 2604.21265 | 2026-04 | Listen and Chant Before You Read: The Ladder of Beauty in LM Pre-Training | fresh6 | metadata |  |
| 1219 | 2604.21724 | 2026-04 | Beyond N-gram: Data-Aware X-GRAM Extraction for Efficient Embedding Parameter Scaling | fresh6 | metadata |  |
| 1220 | 2604.21896 | 2026-04 | Nemobot Games: Crafting Strategic AI Gaming Agents for Interactive Learning with Large Language Models | fresh6 | metadata |  |
| 1221 | 2604.22180 | 2026-04 | ResRank: Unifying Retrieval and Listwise Reranking via End-to-End Joint Training with Residual Passage Compres | fresh6 | metadata |  |
| 1222 | 2604.22292 | 2026-04 | ReLeVAnT: Relevance Lexical Vectors for Accurate Legal Text Classification | fresh6 | metadata |  |
| 1223 | 2604.23523 | 2026-04 | Grammar-Constrained Refinement of Safety Operational Rules Using Language in the Loop: What Could Go Wrong | fresh6 | metadata |  |
| 1224 | 2604.23809 | 2026-04 | LegalDrill: Diagnosis-Driven Synthesis for Legal Reasoning in Small Language Models | fresh6 | metadata |  |
| 1225 | 2604.23877 | 2026-04 | Knowledge Vector of Logical Reasoning in Large Language Models | fresh6 | metadata |  |
| 1226 | 2604.23994 | 2026-04 | When to Commit? Towards Variable-Size Self-Contained Blocks for Discrete Diffusion Language Models | fresh6 | metadata |  |
| 1227 | 2604.24693 | 2026-04 | Contextual Linear Activation Steering of Language Models | fresh6 | metadata |  |
| 1228 | 2604.24715 | 2026-04 | Long-Context Aware Upcycling: A New Frontier for Hybrid LLM Scaling | s2cited:2612.18111 | metadata |  |
| 1229 | 2604.25158 | 2026-04 | Elite-Driven Support Vector Machines for Classification | fresh6 | metadata |  |
| 1230 | 2604.25693 | 2026-04 | RADD: Retrieval-Anchored Discrete Diffusion for Multi-Modal Knowledge Graph Completion | fresh6 | metadata |  |
| 1231 | 2604.25858 | 2026-04 | Investigation into In-Context Learning Capabilities of Transformers | mech | metadata |  |
| 1232 | 2604.26353 | 2026-04 | GateMOT: Q-Gated Attention for Dense Multi-Object Tracking | arch | metadata |  |
| 1233 | 2604.26412 | 2026-04 | When Hidden States Drift: Can KV Caches Rescue Long-Range Speculative Decoding? | fresh6 | metadata |  |
| 1234 | 2604.26483 | 2026-04 | Efficient Listwise Reranking with Compressed Document Representations | fresh6 | metadata |  |
| 1235 | 2604.26598 | 2026-04 | FunFace: Feature Utility and Norm Estimation for Face Recognition | fresh6 | metadata |  |
| 1236 | 2604.26779 | 2026-04 | Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding | fresh6 | metadata |  |
| 1237 | 2604.26940 | 2026-04 | Select to Think: Unlocking SLM Potential with Local Sufficiency | fresh6 | metadata |  |
| 1238 | 2604.26985 | 2026-04 | Simple Self-Conditioning Adaptation for Masked Diffusion Models | fresh6 | metadata |  |
| 1239 | 2604.27401 | 2026-04 | Perturbation Probing: A Two-Pass-per-Prompt Diagnostic for FFN Behavioral Circuits in Aligned LLMs | fresh6 | metadata |  |
| 1240 | 2604.27599 | 2026-04 | One Pass, Any Order: Position-Invariant Listwise Reranking for LLM-Based Recommendation | fresh6 | metadata |  |
| 1241 | 2604.27607 | 2026-04 | JaiTTS: A Thai Voice Cloning Model | byte | metadata |  |
| 1242 | 2604.28028 | 2026-04 | Reliable Answers for Recurring Questions: Boosting Text-to-SQL Accuracy with Template Constrained Decoding | fresh6 | metadata |  |
| 1243 | 2605.00161 | 2026-04 | Consistent Diffusion Language Models | fresh6 | metadata |  |
| 1244 | 2605.02919 | 2026-04 | Heterogeneous Graph Importance Scoring and Clustering with Automated LLM-based Interpretation | fresh6 | metadata |  |
| 1245 | 2605.06675 | 2026-04 | RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory | s2cited:2612.22714 | metadata |  |
| 1246 | 2606.05175 | 2026-04 | Generic Triple-Latent Compression with Gated Associative Retrieval | byte | metadata |  |
| 1247 | 2606.19354 | 2026-04 | Granularity-Regulated Adaptive Computational Efficiency for Optimal Verification in Test-Time Scaling | fresh6 | metadata |  |
| 1248 | 2606.23695 | 2026-04 | Quantifying Prior Dominance in RAG Systems | fresh6 | metadata |  |
| 1249 | 2605.00342 | 2026-05 | Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding | fresh6 | metadata |  |
| 1250 | 2605.00421 | 2026-05 | RadLite: Multi-Task LoRA Fine-Tuning of Small Language Models for CPU-Deployable Radiology AI | fresh6 | metadata |  |
| 1251 | 2605.00674 | 2026-05 | Beyond Benchmarks: MathArena as an Evaluation Platform for Mathematics with LLMs | s2cited:2612.22714 | metadata |  |
| 1252 | 2605.01188 | 2026-05 | Compute Optimal Tokenization | fresh6 | metadata |  |
| 1253 | 2605.01566 | 2026-05 | Multi-Agent Reasoning Improves Compute Efficiency: Pareto-Optimal Test-Time Scaling | fresh6 | metadata |  |
| 1254 | 2605.01844 | 2026-05 | The Cylindrical Representation Hypothesis for Language Model Steering | fresh6 | metadata |  |
| 1255 | 2605.01905 | 2026-05 | Spoken Language Identification with Pre-trained Models and Margin Loss | fresh6 | metadata |  |
| 1256 | 2605.02163 | 2026-05 | DocSync: Agentic Documentation Maintenance via Critic-Guided Reflexion | fresh6 | metadata |  |
| 1257 | 2605.02218 | 2026-05 | CoVSpec: Efficient Device-Edge Co-Inference for Vision-Language Models via Speculative Decoding | fresh6 | metadata |  |
| 1258 | 2605.02263 | 2026-05 | Break the Block: Dynamic-size Reasoning Blocks for Diffusion Large Language Models via Monotonic Entropy Desce | fresh6 | metadata |  |
| 1259 | 2605.02270 | 2026-05 | A Systematic Benchmark of Machine Transliteration Models for the Tajik-Farsi Language Pair: A Comparative Stud | byte | metadata |  |
| 1260 | 2605.02296 | 2026-05 | Semantic Ordered Statistics Decoding | byte | metadata |  |
| 1261 | 2605.02608 | 2026-05 | Dependency Parsing Across the Resource Spectrum: Evaluating Architectures on High and Low-Resource Languages | fresh6 | metadata |  |
| 1262 | 2605.03229 | 2026-05 | Sparse Memory Finetuning as a Low-Forgetting Alternative to LoRA and Full Finetuning | s2cited:2612.24932 | metadata |  |
| 1263 | 2605.03258 | 2026-05 | The Right Answer, the Wrong Direction: Why Transformers Fail at Counting and How to Fix It | fresh6 | metadata |  |
| 1264 | 2605.03312 | 2026-05 | MemFlow: Intent-Driven Memory Orchestration for Small Language Model Agents | fresh6 | metadata |  |
| 1265 | 2605.03619 | 2026-05 | The Infinite Mutation Engine? Measuring Polymorphism in LLM-Generated Offensive Code | fresh6 | metadata |  |
| 1266 | 2605.04559 | 2026-05 | Beyond Static Best-of-N: Bayesian List-wise Alignment for LLM-based Recommendation | fresh6 | metadata |  |
| 1267 | 2605.04875 | 2026-05 | Anticipating Innovation Using Large Language Models | fresh6 | metadata |  |
| 1268 | 2605.05176 | 2026-05 | Understanding In-Context Learning for Nonlinear Regression with Transformers: Attention as Featurizer | mech | metadata |  |
| 1269 | 2605.05532 | 2026-05 | A Few Good Clauses: Comparing LLMs vs Domain-Trained Small Language Models on Structured Contract Extraction | fresh6 | metadata |  |
| 1270 | 2605.05838 | 2026-05 | MDN: Parallelizing Stepwise Momentum for Delta Linear Attention | s2cited:2611.32063 | metadata |  |
| 1271 | 2605.06216 | 2026-05 | TIDE: Every Layer Knows the Token Beneath the Context | s2cited:2612.13575 | metadata |  |
| 1272 | 2605.06803 | 2026-05 | Bounding Fixed Points of Non-Monotone Processes: Theory to Practice | fresh6 | metadata |  |
| 1273 | 2605.07230 | 2026-05 | CASCADE: Context-Aware Relaxation for Speculative Image Decoding | fresh6 | metadata |  |
| 1274 | 2605.07271 | 2026-05 | Understanding Performance Collapse in Layer-Pruned Large Language Models via Decision Representation Transitio | s2cited:2612.27951 | metadata |  |
| 1275 | 2605.07698 | 2026-05 | Future Validity is the Missing Statistic: From Impossibility to $Φ$-Estimation for Grammar-Faithful Speculativ | fresh6 | metadata |  |
| 1276 | 2605.07725 | 2026-05 | SOD: Step-wise On-policy Distillation for Small Language Model Agents | fresh6 | metadata |  |
| 1277 | 2605.07783 | 2026-05 | Chain-based Distillation for Effective Initialization of Variable-Sized Small Language Models | fresh6 | metadata |  |
| 1278 | 2605.08044 | 2026-05 | Fast Byte Latent Transformer | byte | metadata |  |
| 1279 | 2605.08288 | 2026-05 | UMEDA: Unified Multi-modal Efficient Data Fusion for Privacy-Preserving Graph Federated Learning via Spectral- | arch | metadata |  |
| 1280 | 2605.08541 | 2026-05 | Tokens-per-Parameter Coverage Is Critical for Robust LLM Scaling Law Extrapolation | fresh6 | metadata |  |
| 1281 | 2605.08891 | 2026-05 | Bilinear autoencoders find interpretable manifolds | fresh6 | metadata |  |
| 1282 | 2605.09603 | 2026-05 | Edit-Based Refinement for Parallel Masked Diffusion Language Models | fresh6 | metadata |  |
| 1283 | 2605.09725 | 2026-05 | On-Policy Distillation with Best-of-N Teacher Rollout Selection | fresh6 | metadata |  |
| 1284 | 2605.09802 | 2026-05 | CrossVL: Complexity-Aware Feature Routing and Paired Curriculum for Cross-View Vision-Language Detection | fresh6 | metadata |  |
| 1285 | 2605.09967 | 2026-05 | Tensor Product Representation Probes Reveal Shared Structure Across Linear Directions | fresh6 | metadata |  |
| 1286 | 2605.10235 | 2026-05 | Route Before Retrieve: Activating Latent Routing Abilities of LLMs for RAG vs. Long-Context Selection | fresh6 | metadata |  |
| 1287 | 2605.10410 | 2026-05 | Equilibrium Residuals Expose Three Regimes of Matrix-Game Strategic Reasoning in Language Models | fresh6 | metadata |  |
| 1288 | 2605.10453 | 2026-05 | SlimSpec: Low-Rank Draft LM-Head for Accelerated Speculative Decoding | fresh6 | metadata |  |
| 1289 | 2605.11034 | 2026-05 | MambaNetBurst: Direct Byte-level Network Traffic Classification without Tokenization or Pretraining | byte | metadata |  |
| 1290 | 2605.11202 | 2026-05 | Continuous Discovery of Vulnerabilities in LLM Serving Systems with Fuzzing | fresh6 | metadata |  |
| 1291 | 2605.11218 | 2026-05 | Don't Look at the Numbers: Visual Anchoring Bias and Layer-wise Representation in VLMs | fresh6 | metadata |  |
| 1292 | 2605.11260 | 2026-05 | Curriculum Learning-Guided Progressive Distillation in Large Language Models | fresh6 | metadata |  |
| 1293 | 2605.11577 | 2026-05 | BitLM: Unlocking Multi-Token Language Generation with Bitwise Continuous Diffusion | fresh6 | metadata |  |
| 1294 | 2605.11726 | 2026-05 | Block-R1: Rethinking the Role of Block Size in Multi-domain Reinforcement Learning for Diffusion Large Languag | fresh6 | metadata |  |
| 1295 | 2605.11753 | 2026-05 | Towards Visually Grounded Multimodal Summarization via Cross-Modal Transformer and Gated Attention | arch | metadata |  |
| 1296 | 2605.11764 | 2026-05 | Decomposing the Generalization Gap in PROTAC Activity Prediction: Variance Attribution and the Inter-Laborator | fresh6 | metadata |  |
| 1297 | 2605.11864 | 2026-05 | Very Efficient Listwise Multimodal Reranking for Long Documents | fresh6 | metadata |  |
| 1298 | 2605.12012 | 2026-05 | LegalCheck: Retrieval- and Context-Augmented Generation for Drafting Municipal Legal Advice Letters | fresh6 | metadata |  |
| 1299 | 2605.12278 | 2026-05 | Hypernetworks for Dynamic Feature Selection | fresh6 | metadata |  |
| 1300 | 2605.12671 | 2026-05 | All Circuits Lead to Rome: Rethinking Functional Anisotropy in Circuit and Sheaf Discovery for LLMs | fresh6 | metadata |  |
| 1301 | 2605.12724 | 2026-05 | Inline Critic Steers Image Editing | fresh6 | metadata |  |
| 1302 | 2605.12770 | 2026-05 | WriteSAE: Sparse Autoencoders for Recurrent State | s2cited:2612.28608 | metadata |  |
| 1303 | 2605.13046 | 2026-05 | An Agentic LLM-Based Framework for Population-Scale Mental Health Screening | fresh6 | metadata |  |
| 1304 | 2605.13319 | 2026-05 | PipeSD: An Efficient Cloud-Edge Collaborative Pipeline Inference Framework with Speculative Decoding | fresh6 | metadata |  |
| 1305 | 2605.13382 | 2026-05 | BlockVLA: Accelerating Autoregressive VLA via Block Diffusion Finetuning | fresh6 | metadata |  |
| 1306 | 2605.13384 | 2026-05 | Teaching and Learning under Deductive Errors | fresh6 | metadata |  |
| 1307 | 2605.13517 | 2026-05 | ArcVQ-VAE: A Spherical Vector Quantization Framework with ArcCosine Additive Margin | fresh6 | metadata |  |
| 1308 | 2605.13538 | 2026-05 | Locale-Conditioned Few-Shot Prompting Mitigates Demonstration Regurgitation in On-Device PII Substitution with | fresh6 | metadata |  |
| 1309 | 2605.13778 | 2026-05 | Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs | fresh6 | metadata |  |
| 1310 | 2605.13930 | 2026-05 | Mechanistic Interpretability of EEG Foundation Models via Sparse Autoencoders | fresh6 | metadata |  |
| 1311 | 2605.14125 | 2026-05 | Polar probe linearly decodes semantic structures from LLMs | fresh6 | metadata |  |
| 1312 | 2605.14347 | 2026-05 | Exemplar Partitioning for Mechanistic Interpretability | fresh6 | metadata |  |
| 1313 | 2605.14365 | 2026-05 | LoMETab: Beyond Rank-1 Ensembles for Tabular Deep Learning | fresh6 | metadata |  |
| 1314 | 2605.14450 | 2026-05 | Stop Overthinking: Unlocking Efficient Listwise Reranking with Minimal Reasoning | fresh6 | metadata |  |
| 1315 | 2605.14567 | 2026-05 | Scaling Laws from Sequential Feature Recovery: A Solvable Hierarchical Model | small | metadata |  |
| 1316 | 2605.14749 | 2026-05 | Non-linear Interventions on Large Language Models | fresh6 | metadata |  |
| 1317 | 2605.15051 | 2026-05 | An Interpretable Latency Model for Speculative Decoding in LLM Serving | fresh6 | metadata |  |
| 1318 | 2605.15394 | 2026-05 | Representation Without Reward: A JEPA Audit for LLM Fine-Tuning | fresh6 | metadata |  |
| 1319 | 2605.15403 | 2026-05 | $φ$-Balancing for Mixture-of-Experts Training | cited:2608.06398 | metadata |  |
| 1320 | 2605.15523 | 2026-05 | Self-Prompting Diffusion Transformer for Open-Vocabulary Scene Text Editing via In-Context Learning | mech | metadata |  |
| 1321 | 2605.15557 | 2026-05 | When Latent Geometry Is Not Enough: Draft-Conditioned Latent Refinement for Non-Autoregressive Text Generation | fresh6 | metadata |  |
| 1322 | 2605.15871 | 2026-05 | Agentic Discovery of Neural Architectures: AIRA-Compose and AIRA-Design | fresh6 | metadata |  |
| 1323 | 2605.16336 | 2026-05 | On Seeding Watermarks to Detect Verbatim LLM Copy-Paste Responses | fresh6 | metadata |  |
| 1324 | 2605.16756 | 2026-05 | Higgs Physics with the XFEL Compton $\boldsymbol{γγ}$ Collider Concept at $\boldsymbol{\sqrt{s}=125}$ GeV | fresh6 | metadata |  |
| 1325 | 2605.16786 | 2026-05 | Lever: Speculative LLM Inference on Smartphones | fresh6 | metadata |  |
| 1326 | 2605.16941 | 2026-05 | Roll Out and Roll Back: Diffusion LLMs are Their Own Efficiency Teachers | fresh6 | metadata |  |
| 1327 | 2605.17320 | 2026-05 | TClone: Low-Latency Forking of Live GUI Environments for Computer-Use Agents | fresh6 | metadata |  |
| 1328 | 2605.17613 | 2026-05 | VeriCache: Turning Lossy KV Cache into Lossless LLM Inference | fresh6 | metadata |  |
| 1329 | 2605.17626 | 2026-05 | Verifiers in the Loop: Decoding Time Verification for Code Translation | fresh6 | metadata |  |
| 1330 | 2605.17909 | 2026-05 | Ethical Hyper-Velocity (EHV): A Hardware-Rooted Zero-Trust Runtime Enforcement Architecture for Agentic AI Sys | fresh6 | metadata |  |
| 1331 | 2605.18071 | 2026-05 | KVDrive: A Holistic Multi-Tier KV Cache Management System for Long-Context LLM Inference | s2cited:2612.15197 | metadata |  |
| 1332 | 2605.18661 | 2026-05 | AI for Auto-Research: Roadmap & User Guide | fresh6 | metadata |  |
| 1333 | 2605.19049 | 2026-05 | KVBuffer: IO-aware Serving for Linear Attention | s2cited:2612.28739 | metadata |  |
| 1334 | 2605.19095 | 2026-05 | ScheduleFree+: Scaling Learning-Rate-Free & Schedule-Free Learning to Large Language Models | s2cited:2611.32063 | metadata |  |
| 1335 | 2605.19146 | 2026-05 | Designing On-Chain Options: Amortizing Perpetual Options | fresh6 | metadata |  |
| 1336 | 2605.19705 | 2026-05 | i-DEQ: A stable inertial deep equilibrium model for image restoration | arch | metadata |  |
| 1337 | 2605.20441 | 2026-05 | Weight Decay Regimes in Grokking Transformers: Cheap Online Diagnostics | fresh6 | metadata |  |
| 1338 | 2605.20670 | 2026-05 | LT2: Linear-Time Looped Transformers | s2cited:2612.11533 | metadata |  |
| 1339 | 2605.20683 | 2026-05 | Layer-wise Token Compression for Efficient Document Reranking | fresh6 | metadata |  |
| 1340 | 2605.20713 | 2026-05 | SAVER: Selective As-Needed Vision Evidence for Multimodal Information Extraction | fresh6 | metadata |  |
| 1341 | 2605.20948 | 2026-05 | Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory | s2cited:2612.13575 | metadata |  |
| 1342 | 2605.21100 | 2026-05 | NanoCP: Taming Load Imbalance in Data-Expert Parallel Decoding under Variable-Length Workloads | fresh6 | metadata |  |
| 1343 | 2605.21653 | 2026-05 | Amplifying, Not Learning: The Price of Out-of-Distribution Generalization in AI-Text Detection | fresh6 | metadata |  |
| 1344 | 2605.21842 | 2026-05 | Energy-Gated Attention: Spectral Salience as an Inductive Bias for Transformer Attention | arch | metadata |  |
| 1345 | 2605.21854 | 2026-05 | CrossVLA: Cross-Paradigm Post-Training and Inference Optimization for Vision-Language-Action Models | fresh6 | metadata |  |
| 1346 | 2605.21932 | 2026-05 | Auction-Consensus Algorithm with Learned Bidding Scheme for Multi-Robot Systems | fresh6 | metadata |  |
| 1347 | 2605.21974 | 2026-05 | Format-Constraint Coupling in Knowledge Graph Construction from Statistical Tables | fresh6 | metadata |  |
| 1348 | 2605.22238 | 2026-05 | Evaluating Large Language Models as Live Strategic Agents: Provider Performance, Hybrid Decomposition, and Ope | fresh6 | metadata |  |
| 1349 | 2605.22432 | 2026-05 | AMUSE: Anytime Muon with Stable Gradient Evaluation | s2cited:2611.32063 | metadata |  |
| 1350 | 2605.22501 | 2026-05 | BeLink: Biomedical Entity Linking Meets Generative Re-Ranking | fresh6 | metadata |  |
| 1351 | 2605.22705 | 2026-05 | Tokenization with Split Trees | fresh6 | metadata |  |
| 1352 | 2605.22791 | 2026-05 | Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention | s2cited:2612.18111 | metadata |  |
| 1353 | 2605.22821 | 2026-05 | Tokenisation via Convex Relaxations | fresh6 | metadata |  |
| 1354 | 2605.22961 | 2026-05 | Octree-Context Gaussian Splatting with Multi-Order Propagation for Channel Knowledge Maps | fresh6 | metadata |  |
| 1355 | 2605.23061 | 2026-05 | Anytime Training with Schedule-Free Spectral Optimization | s2cited:2611.32063 | metadata |  |
| 1356 | 2605.23872 | 2026-05 | Training-Free Looped Transformers | s2cited:2612.20448 | metadata |  |
| 1357 | 2605.24236 | 2026-05 | MeVer at CheckThat! 2026: Cluster-Aware Hard-Negative Mining for Multilingual Scientific Source Retrieval | fresh6 | metadata |  |
| 1358 | 2605.24270 | 2026-05 | Safety-Oriented Routing Analysis of Mixtral MoE Under Benign and Harmful Prompts | moe | metadata |  |
| 1359 | 2605.25554 | 2026-05 | PHGNet: Prototype-Guided Hypergraph Construction for Heterogeneous Spatiotemporal Forecasting | fresh6 | metadata |  |
| 1360 | 2605.25663 | 2026-05 | Opportunistic Target Selection: Early Directional Commitment for Query-Efficient Black-Box Adversarial Attacks | fresh6 | metadata |  |
| 1361 | 2605.26040 | 2026-05 | L2IR: Revealing Latent Intent in Graph Fraud Detection | fresh6 | metadata |  |
| 1362 | 2605.26128 | 2026-05 | The Constraint Tax: Measuring Validity-Correctness Tradeoffs in Structured Outputs for Small Language Models | fresh6 | metadata |  |
| 1363 | 2605.26132 | 2026-05 | Self-Verified Distillation: Your Language Model Is Secretly Its Own Synthetic Data Pipeline | fresh6 | metadata |  |
| 1364 | 2605.26182 | 2026-05 | BrickAnything: Geometry-Conditioned Buildable Brick Generation with Structure-Aware Tokenization | fresh6 | metadata |  |
| 1365 | 2605.26289 | 2026-05 | Stateful Inference for Low-Latency Multi-Agent Tool Calling | fresh6 | metadata |  |
| 1366 | 2605.26355 | 2026-05 | Energy-Gated Attention and Wavelet Positional Encoding: Complementary Inductive Biases for Transformer Attenti | arch | metadata |  |
| 1367 | 2605.26362 | 2026-05 | Why LLMs Hallucinate on Structured Knowledge: A Mechanistic Analysis of Reasoning over Linearized Representati | fresh6 | metadata |  |
| 1368 | 2605.26986 | 2026-05 | The Fault in Our Drafts: Vulnerabilities in RPKI Specification and Software | fresh6 | metadata |  |
| 1369 | 2605.26999 | 2026-05 | Prompt Injection Detection is Regime-Dependent: A Deployment-Aware Evaluation with Interpretable Structural Si | fresh6 | metadata |  |
| 1370 | 2605.27259 | 2026-05 | Kan Extension Transformers: A Categorical Unification of Attention, Diffusion, and Predict-Detach Self-Conditi | fresh6 | metadata |  |
| 1371 | 2605.27343 | 2026-05 | Towards Controllable Image Generation through Representation-Conditioned Diffusion Models | fresh6 | metadata |  |
| 1372 | 2605.27358 | 2026-05 | MobileMoE: Scaling On-Device Mixture of Experts | fresh6 | metadata |  |
| 1373 | 2605.27772 | 2026-05 | Do Audio LLMs Listen or Read? Analyzing and Mitigating Paralinguistic Failures with VoxParadox | fresh6 | metadata |  |
| 1374 | 2605.28023 | 2026-05 | VCap: Hypergeometric Rewards for Weak-to-Strong Visual Captioning | fresh6 | metadata |  |
| 1375 | 2605.28181 | 2026-05 | When Confidence Misleads: Suffix Anchoring and Anchor-Proximity Confidence Modulation for Diffusion Language M | fresh6 | metadata |  |
| 1376 | 2605.28218 | 2026-05 | IFMTBench: A Comprehensive Benchmark for Multilingual Translation Instruction Following | fresh6 | metadata |  |
| 1377 | 2605.28495 | 2026-05 | Janus-LoRA: A Balanced Low-Rank Adaptation for Continual Learning | fresh6 | metadata |  |
| 1378 | 2605.28769 | 2026-05 | Multi-Mixer Models: Flexible Sequence Modeling with Shared Representations | s2cited:2612.06276 | metadata |  |
| 1379 | 2605.28897 | 2026-05 | Review Arcade: On the Human Alignment and Gameability of LLM Reviews | fresh6 | metadata |  |
| 1380 | 2605.29126 | 2026-05 | When and How Long? The Readout-Mediator Angle in Temporal Reasoning | fresh6 | metadata |  |
| 1381 | 2605.29209 | 2026-05 | The WER Trap: Shattering the Illusion of Unified Tokens in Speech Language Models | fresh6 | metadata |  |
| 1382 | 2605.29249 | 2026-05 | Prediction-Powered Inference Across Many Tasks for AI Evaluation & Social Science Research | fresh6 | metadata |  |
| 1383 | 2605.29322 | 2026-05 | ACE: Anisotropy-Controllable Embedding for LLM-enhanced Sequential Recommendation | fresh6 | metadata |  |
| 1384 | 2605.29459 | 2026-05 | Kronecker Embeddings: Byte-Level Structured Token Representations for Parameter-Efficient Language Models | byte | metadata |  |
| 1385 | 2605.29539 | 2026-05 | GiPL: Generative augmented iterative Pseudo-Labeling for Cross-Domain Few-Shot Object Detection | fresh6 | metadata |  |
| 1386 | 2605.29707 | 2026-05 | Domino: Decoupling Causal Modeling from Autoregressive Drafting in Speculative Decoding | s2cited:2612.11533 | metadata |  |
| 1387 | 2605.29716 | 2026-05 | NaRA: Noise-Aware LoRA for Parameter-Efficient Fine-Tuning of Diffusion LLMs | fresh6 | metadata |  |
| 1388 | 2605.29960 | 2026-05 | MemPoison: Bypassing Selective Memory Mechanisms to Plant Backdoors in LLM Agents | fresh6 | metadata |  |
| 1389 | 2605.30080 | 2026-05 | Adaptive Targeted Dynamic Chunking for Tokenization-Free Hierarchical Model | byte,fresh6 | metadata |  |
| 1390 | 2605.30429 | 2026-05 | Attention-based optimizer for symmetry finding | fresh6 | metadata |  |
| 1391 | 2605.30484 | 2026-05 | ELAN4D: Embodiment-Centric 4D Supervision for Vision-Language-Action Models via Plug-and-Play Adaptation | fresh6 | metadata |  |
| 1392 | 2605.30580 | 2026-05 | Speculative Decoding and the Curse of Multilinguality | fresh6 | metadata |  |
| 1393 | 2605.30753 | 2026-05 | Efficient Diffusion LLMs via Temporal-Spatial Parallel Decoding and Confidence Extrapolation | fresh6 | metadata |  |
| 1394 | 2605.30833 | 2026-05 | Your Teacher Can't Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation | fresh6 | metadata |  |
| 1395 | 2605.30876 | 2026-05 | dMoE: dLLMs with Learnable Block Experts | fresh6 | metadata |  |
| 1396 | 2605.31126 | 2026-05 | Not All Synthetic Data Is Yours to Learn From | fresh6 | metadata |  |
| 1397 | 2605.31192 | 2026-05 | Specialist-Generalist Fusion with Outcome-Supervised Rationales for Deepfake Detection | fresh6 | metadata |  |
| 1398 | 2605.31215 | 2026-05 | Fixed-Point Masked Generative Modeling | fresh6 | metadata |  |
| 1399 | 2605.31268 | 2026-05 | Mellum2 Technical Report | fresh6 | metadata |  |
| 1400 | 2605.31423 | 2026-05 | Fixed Universal Transformers | arch | metadata |  |
| 1401 | 2605.31597 | 2026-05 | SOCO: Benchmarking Semantic Object Correspondence in Vision Foundation Models | fresh6 | metadata |  |
| 1402 | 2606.00091 | 2026-05 | DLLM-JEPA: Joint Embedding Predictive Architectures for Masked Diffusion Language Models | fresh6 | metadata |  |
| 1403 | 2606.00204 | 2026-05 | APE: Agentic Prompt Enhancer for Image Generation and Editing | fresh6 | metadata |  |
| 1404 | 2606.00562 | 2026-05 | DeepLatent: Think with Images via Parallel Latent Visual Reasoning | fresh6 | metadata |  |
| 1405 | 2606.00775 | 2026-05 | GIRL-DETR: Gradient-Isolated Reinforcement Learning for Video Moment Retrieval | fresh6 | metadata |  |
| 1406 | 2606.00909 | 2026-05 | MLLM-Microscope: Unlocking Hidden Structure Within Multimodal Large Language Models | fresh6 | metadata |  |
| 1407 | 2606.01013 | 2026-05 | Can AI Review Improve Paper Drafting? An Empirical Study on 20 Computer Architecture Submissions | fresh6 | metadata |  |
| 1408 | 2606.01026 | 2026-05 | Revise, Don't Freeze: Sampler-Matched Training for Self-Correcting Masked Diffusion Language Models | fresh6 | metadata |  |
| 1409 | 2606.01070 | 2026-05 | Test-Time Training for Zero-Resource Dense Retrieval Reranking | fresh6 | metadata |  |
| 1410 | 2606.01155 | 2026-05 | When Data Is Scarce: Scaling Sparse Language Models with Repeated Training | fresh6 | metadata |  |
| 1411 | 2607.14111 | 2026-05 | Introspection Fine-Tuning (IFT): Training Small LLMs to Introspect | fresh6 | metadata |  |
| 1412 | 2607.20430 | 2026-05 | LLM-INSTRUCT at UZH Shared Task 2026: Constraint-Aware Retrieval and Selective Debate for Paragraph-Level Argu | fresh6 | metadata |  |
| 1413 | 2607.20475 | 2026-05 | SonicSampler: Unified Tile-Aware Kernels for LLM Sampling and Speculative Verification | fresh6 | metadata |  |
| 1414 | 2607.20477 | 2026-05 | Semi-Supervised Text-Attributed Graph Distillation | fresh6 | metadata |  |
| 1415 | 2608.00003 | 2026-05 | AutoFOAM: The Self-Refining Autonomous OpenFOAM Agent | fresh6 | metadata |  |
| 1416 | 2606.01806 | 2026-06 | ProbeScale: Probing Analysis to Optimize Neural Scaling Laws for Efficient Small Language Model Inference | small,fresh6 | metadata |  |
| 1417 | 2606.01926 | 2026-06 | Mitigating Bias in Locally Constrained Decoding via Tractable Proposals | fresh6 | metadata |  |
| 1418 | 2606.01948 | 2026-06 | Rank-Constrained Deep Matrix Completion for Group Recommendation | fresh6 | metadata |  |
| 1419 | 2606.02100 | 2026-06 | PortBERT: Navigating the Depths of Portuguese Language Models | byte | metadata |  |
| 1420 | 2606.02204 | 2026-06 | Cross-Environment Neural Reranking for Sample-Efficient Action Selection in Text-Based Agents | fresh6 | metadata |  |
| 1421 | 2606.02289 | 2026-06 | DECK: A Consistency x Confidence Taxonomy of LLM Hallucinations | fresh6 | metadata |  |
| 1422 | 2606.02739 | 2026-06 | EntangleCodec: A Unified Discrete Audio Tokenizer via Semantic-Acoustic Entanglement | fresh6 | metadata |  |
| 1423 | 2606.02765 | 2026-06 | Representational Capacity: Geometric Limits on Feature Representation in Transformer Language Models | fresh6 | metadata |  |
| 1424 | 2606.02967 | 2026-06 | Glass Box at Orbit: A Constitutional AI Verification Framework for Trustworthy Autonomous CubeSat Intelligence | fresh6 | metadata |  |
| 1425 | 2606.02971 | 2026-06 | EURO-5K: When Does Domain Pretraining Matter? Benchmarking Transformers for EU Reporting Obligation Extraction | fresh6 | metadata |  |
| 1426 | 2606.03022 | 2026-06 | Hallucinations as Orthogonal Noise: Inference-Time Manifold Alignment via Dynamic Contextual Orthogonalization | fresh6 | metadata |  |
| 1427 | 2606.03180 | 2026-06 | GLINT: Sparsely Gated Vision-Language Alignment for Fine-Grained Radiology Representations | moe | metadata |  |
| 1428 | 2606.03432 | 2026-06 | A Hybrid Approach For Malware Classification Using Secondary Features Fusion | fresh6 | metadata |  |
| 1429 | 2606.03743 | 2026-06 | Proof-Refactor: Refactoring Generated Formal Proofs into Modular Artifacts | fresh6 | metadata |  |
| 1430 | 2606.03871 | 2026-06 | Visual Instruction Tuning Aligns Modalities through Abstraction | fresh6 | metadata |  |
| 1431 | 2606.04058 | 2026-06 | Spectral Scaling Laws of Muon | small | metadata |  |
| 1432 | 2606.04282 | 2026-06 | FindIt: A Format-Informed Visual Detection Benchmark for Generalist Multimodal LLMs | fresh6 | metadata |  |
| 1433 | 2606.04446 | 2026-06 | D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models | fresh6 | metadata |  |
| 1434 | 2606.04513 | 2026-06 | MapAgent: An Industrial-Grade Agentic Framework for City-scale Lane-level Map Generation | fresh6 | metadata |  |
| 1435 | 2606.04581 | 2026-06 | Multi-SPIN: Multi-Access Speculative Inference for Cooperative Token Generation at the Edge | fresh6 | metadata |  |
| 1436 | 2606.04678 | 2026-06 | Test-Time Compute Scaling for ASR with Depth-Conditioned Looped Transformers | fresh6 | metadata |  |
| 1437 | 2606.04916 | 2026-06 | Worker Utility as Hysteresis: A Preisach Model of Transaction Acceptance in Gig Labour Markets | fresh6 | metadata |  |
| 1438 | 2606.04974 | 2026-06 | SAID: Accelerating Diffusion-Based Language Models via Scaffold-Aware Iterative Decoding | fresh6 | metadata |  |
| 1439 | 2606.05116 | 2026-06 | Graph Set Transformer | fresh6 | metadata |  |
| 1440 | 2606.05250 | 2026-06 | Towards Persistent Case-Based Memory for Autonomous Data Science: A CBR-Augmented R&D-Agent with a Locally Dep | fresh6 | metadata |  |
| 1441 | 2606.05257 | 2026-06 | Scaling Laws for Behavioral Foundation Models over User Event Sequences | small,fresh6 | metadata |  |
| 1442 | 2606.05345 | 2026-06 | PJ-RoPE: A Fourier-Jet-Affine Position Space for Relative Attention | byte | metadata |  |
| 1443 | 2606.05610 | 2026-06 | Predictable Scaling Laws of Optimal Hyperparameters for LLM Continued Pre-training | small | metadata |  |
| 1444 | 2606.06032 | 2026-06 | Catastrophic Forgetting as Accessibility Collapse: A Three-Level Framework for Knowledge Persistence in Contin | fresh6 | metadata |  |
| 1445 | 2606.06566 | 2026-06 | NTILC: Neural Tool Invocation via Learned Compression | fresh6 | metadata |  |
| 1446 | 2606.06725 | 2026-06 | Compute-Optimal Network Design for Echocardiography Myocardial Segmentation and Perfusion Quantification using | small,fresh6 | metadata |  |
| 1447 | 2606.06820 | 2026-06 | SCALE: Scalable Cross-Attention Learning with Extrapolation for Agentic Workflow Scheduling | fresh6 | metadata |  |
| 1448 | 2606.06902 | 2026-06 | TALAN: Task-Aligned Latent Adaptation Networks for Targeted Post-Training of Large Language Models | fresh6 | metadata |  |
| 1449 | 2606.07130 | 2026-06 | Explicit Evidence Grounding via Structured Inline Citation Generation | fresh6 | metadata |  |
| 1450 | 2606.07484 | 2026-06 | A New Scaling Law for Non-Dipolar Magnetic Fields in Rapidly Rotating Stars and Planets | small | metadata |  |
| 1451 | 2606.07710 | 2026-06 | WhiFlash: Accelerating Speculative Decoding with Token-Level Cross-Paradigm Routing | fresh6 | metadata |  |
| 1452 | 2606.07856 | 2026-06 | Teacher-Free Self-Training Amplifies but Does Not Compound: A Pass@$K$ Crossover on a Free-Verifier Domain | fresh6 | metadata |  |
| 1453 | 2606.07978 | 2026-06 | MechLens: Late Crystallization of Factual Knowledge Explains Intervention Effectiveness in Language Models | fresh6 | metadata |  |
| 1454 | 2606.08327 | 2026-06 | Chiaroscuro Attention: Spending Compute in the Dark | fresh6 | metadata |  |
| 1455 | 2606.08347 | 2026-06 | Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs | s2cited:2612.13575 | metadata |  |
| 1456 | 2606.08411 | 2026-06 | AsyncLane: Decoupling Refinement from Advancement in Diffusion Language Model Decoding | fresh6 | metadata |  |
| 1457 | 2606.08417 | 2026-06 | Hacking Generative Perplexity: Why Unconditional Text Evaluation Needs New Metrics | fresh6 | metadata |  |
| 1458 | 2606.08436 | 2026-06 | CACR:Reinforcing Temporal Answer Grounding in Instructional Video via Candidate-Aware Causal Reasoning | fresh6 | metadata |  |
| 1459 | 2606.08804 | 2026-06 | Q-Delta: Beyond Key-Value Associative State Evolution | s2cited:2611.32063 | metadata |  |
| 1460 | 2606.08857 | 2026-06 | PaperMentor: A Human-Centered Multi-Agent Writing Tutor for AI Research Papers on Overleaf | fresh6 | metadata |  |
| 1461 | 2606.09490 | 2026-06 | Scaling laws and local enhancements of buoyancy flux in stratified turbulent flows | small | metadata |  |
| 1462 | 2606.09603 | 2026-06 | Automated IEP Generation from Traditional Chinese Parent-Teacher Interviews via Corpus-Grounded Feature Diffus | fresh6 | metadata |  |
| 1463 | 2606.09658 | 2026-06 | Muon Learns More Robust and Transferable Features than Adam | fresh6 | metadata |  |
| 1464 | 2606.10223 | 2026-06 | Dual-Branch Gated Fusion for Open-Set Audio Deepfake Source Tracing | fresh6 | metadata |  |
| 1465 | 2606.10233 | 2026-06 | ANCHOR: Autoregressive Non-intrusive Chunk-Ordered Refinement for Joint Multi-Resolution Speech Quality Modeli | fresh6 | metadata |  |
| 1466 | 2606.10327 | 2026-06 | The Order Matters: Sequential Fine-Tuning of LLaMA for Coherent Automated Essay Scoring | fresh6 | metadata |  |
| 1467 | 2606.10492 | 2026-06 | PathRelax: Parallel-Path Relaxed Speculative Jacobi Decoding for Accelerating Auto-Regressive Text-to-Image Ge | fresh6 | metadata |  |
| 1468 | 2606.10627 | 2026-06 | Profy: Interpretable Visualization of Expertise-Dependent Motor Skills Toward Supporting Piano Practice | fresh6 | metadata |  |
| 1469 | 2606.10706 | 2026-06 | Unifying Data, Memory, and Compute Efficiency in LLM training: A Survey | fresh6 | metadata |  |
| 1470 | 2606.11317 | 2026-06 | Lectures on Semiclassical Methods for Composite Operators | fresh6 | metadata |  |
| 1471 | 2606.11359 | 2026-06 | Imprints of the Neutral Interstellar Medium on Polarized Synchrotron Emission and Faraday Rotation | fresh6 | metadata |  |
| 1472 | 2606.11700 | 2026-06 | CompRank: Efficient LLM Reranking via Token-Level Compression and Decoding-Free Scoring | fresh6 | metadata |  |
| 1473 | 2606.11817 | 2026-06 | Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code | fresh6 | metadata |  |
| 1474 | 2606.11945 | 2026-06 | uva-irlab-conv at SemEval-2026 Task 8: Multi-Turn RAG with Learned Sparse Retrieval and Listwise Reranking | fresh6 | metadata |  |
| 1475 | 2606.12160 | 2026-06 | A Controlled Study of Decoding-Time Truthfulness Methods on Instruction-Tuned LLMs | fresh6 | metadata |  |
| 1476 | 2606.12231 | 2026-06 | Rule Taxonomy and Evolution in AI IDEs: A Mining and Survey Study | fresh6 | metadata |  |
| 1477 | 2606.12370 | 2026-06 | Breaking Entropy Bounds: Accelerating RL Training via MTP with Rejection Sampling | fresh6 | metadata |  |
| 1478 | 2606.12485 | 2026-06 | Speculative Rollback Correction for Quality-Diverse Web Agent Imitation | fresh6 | metadata |  |
| 1479 | 2606.12876 | 2026-06 | Multi-Bitwidth Quantization for LLMs Using Additive Codebooks | fresh6 | metadata |  |
| 1480 | 2606.13426 | 2026-06 | Accelerating Speculative Diffusions via Block Verification | fresh6 | metadata |  |
| 1481 | 2606.14194 | 2026-06 | Hybrid Classical-Quantum (HCQ) Alzheimer's Classification via Supervised $β$-VAE and Quantum Kernels | fresh6 | metadata |  |
| 1482 | 2606.14347 | 2026-06 | When Language Representations Interact: Separability and Cross-Lingual Effects in LLMs | fresh6 | metadata |  |
| 1483 | 2606.14620 | 2026-06 | Neither Parallel Nor Sequential: How DiffusionGemma Actually Commits Tokens | fresh6 | metadata |  |
| 1484 | 2606.15007 | 2026-06 | Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning | s2cited:2611.03998 | metadata |  |
| 1485 | 2606.15044 | 2026-06 | Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual Large Language Models | byte | metadata |  |
| 1486 | 2606.15378 | 2026-06 | Rethinking the Role of Efficient Attention in Hybrid Architectures | s2cited:2612.28608 | metadata |  |
| 1487 | 2606.15805 | 2026-06 | Mean-Field Parallel Decoding for Discrete Diffusion Language Models | fresh6 | metadata |  |
| 1488 | 2606.16152 | 2026-06 | The Quality-Utility Paradox: Why High-Reward Data Impairs Small Model Mathematical Reasoning | fresh6 | metadata |  |
| 1489 | 2606.16694 | 2026-06 | When Does Depth Matter For In-Context Learning? Adaptive Inference in Deep Transformers | mech | metadata |  |
| 1490 | 2606.16908 | 2026-06 | LESS Is More: Mutual-Stability Sampling for Diffusion Language Models | fresh6 | metadata |  |
| 1491 | 2606.17522 | 2026-06 | An expressivity analysis of hierarchical modelling in deep transformers via bounded-depth grammars | fresh6 | metadata |  |
| 1492 | 2606.17609 | 2026-06 | The Benchmark Illusion: Pruned LLMs Can Pass Multiple Choice but Fail to Answer | s2cited:2612.27951 | metadata |  |
| 1493 | 2606.17900 | 2026-06 | Time-Slotted Multi-Cluster UAV AirComp with Energy-Awareness: A Pointer Network-Assisted Soft Actor-Critic Lea | fresh6 | metadata |  |
| 1494 | 2606.17952 | 2026-06 | SoftMoE: Soft Differentiable Routing for Mixture-of-Experts in LLMs | cited:2608.06398 | metadata |  |
| 1495 | 2606.18004 | 2026-06 | Discovery of a quasi-periodic oscillation non-harmonically related to the Type-C QPO in the hard intermedidate | fresh6 | metadata |  |
| 1496 | 2606.18022 | 2026-06 | Recursive Scaling in Masked Diffusion Models | fresh6 | metadata |  |
| 1497 | 2606.18240 | 2026-06 | Impulse Decoding of Quantum LDPC Codes: A Code-Shortening Perspective on Degeneracy | fresh6 | metadata |  |
| 1498 | 2606.18323 | 2026-06 | Reliable Neural-Codec Text-to-Speech by ASR Self-Verification and Distillation: Near-Zero Catastrophic Failure | fresh6 | metadata |  |
| 1499 | 2606.18394 | 2026-06 | JetSpec: Breaking the Scaling Ceiling of Speculative Decoding with Parallel Tree Drafting | fresh6 | metadata |  |
| 1500 | 2606.18721 | 2026-06 | Rethinking the Pointer Loss in Table Structure Recognition: Geometry-Aware Pointer Loss for Spatial Locality | fresh6 | metadata |  |
| 1501 | 2606.18782 | 2026-06 | RedactionBench | fresh6 | metadata |  |
| 1502 | 2606.19150 | 2026-06 | Complementary Attention Head Pruning for Efficient Transformers | fresh6 | metadata |  |
| 1503 | 2606.19341 | 2026-06 | Native Active Perception as Reasoning for Omni-Modal Understanding | fresh6 | metadata |  |
| 1504 | 2606.19593 | 2026-06 | Stalls and Spequlation: Pipelined Execution for Fault Tolerant Quantum Computation | fresh6 | metadata |  |
| 1505 | 2606.19700 | 2026-06 | TerraMARS: A Domain-Adapted Small-Language-Model Pipeline for Mars Terraforming Literature | fresh6 | metadata |  |
| 1506 | 2606.19755 | 2026-06 | SafeSpec: Fast and Safe LLM via Dynamic Reflective Sampling | fresh6 | metadata |  |
| 1507 | 2606.19953 | 2026-06 | ConsisFormer: Compute-Efficient Transformer for Wireless Foundation Models Based on Channel Consistency | fresh6 | metadata |  |
| 1508 | 2606.20743 | 2026-06 | Massive Activations Are Architecturally Robust: A Controlled Scratch/Commitment Residual Stream Test | fresh6 | metadata |  |
| 1509 | 2606.20890 | 2026-06 | Topic-to-Timestamp Alignment by Constrained Evidence Selection | fresh6 | metadata |  |
| 1510 | 2606.20936 | 2026-06 | Comparing Transformers and Hybrid Models at the Token Level | fresh6 | metadata |  |
| 1511 | 2606.20993 | 2026-06 | Phonemes to the Rescue: Multilingual Tokenization Based on International Phonetic Alphabet | byte | metadata |  |
| 1512 | 2606.21023 | 2026-06 | Demystifying Numerical Instability in LLM Inference: Achieving Reproducible Inference for Mission-Critical Tas | fresh6 | metadata |  |
| 1513 | 2606.21604 | 2026-06 | Learning to Place Guards by Reinforcement: A Geo-Free Neural Policy for the Vertex-Guard Art Gallery Problem | fresh6 | metadata |  |
| 1514 | 2606.21689 | 2026-06 | Clinical Term Extraction using Open-Source Small Language Models | fresh6 | metadata |  |
| 1515 | 2606.21848 | 2026-06 | Keyless Attention: Value-Space Routing and Value-Only Caching for Efficient Transformers | fresh6 | metadata |  |
| 1516 | 2606.22158 | 2026-06 | Improving Reasoning in Vision-Language Models via Perception Verified Self-Training | fresh6 | metadata |  |
| 1517 | 2606.22227 | 2026-06 | Crust glass formation reveals the neutron star birth properties in IGR J17480-2446 | fresh6 | metadata |  |
| 1518 | 2606.22511 | 2026-06 | Breaking the Likelihood Trap: Variance-Calibrated Modulation for Large Language Model Decoding | fresh6 | metadata |  |
| 1519 | 2606.22578 | 2026-06 | Context-Aware Distillation and Ablation for Text2DSL | fresh6 | metadata |  |
| 1520 | 2606.22597 | 2026-06 | MapReason-OSM: Can Vision-Language Models Make Graph-Verifiable Mobility Decisions from Street Maps ? | fresh6 | metadata |  |
| 1521 | 2606.22627 | 2026-06 | Orthogonal Representation Editing: Decoupling Semantic Entanglement in Batch Knowledge Editing of LLMs | fresh6 | metadata |  |
| 1522 | 2606.23567 | 2026-06 | Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models | fresh6 | metadata |  |
| 1523 | 2606.23623 | 2026-06 | dVLA-RL: Reinforcement Learning over Denoising Trajectories for Discrete Diffusion Vision-Language-Action Mode | fresh6 | metadata |  |
| 1524 | 2606.23948 | 2026-06 | Layer-wise Probing of wav2vec 2.0 and Whisper for Consonant Cluster Reduction in African American English | fresh6 | metadata |  |
| 1525 | 2606.23992 | 2026-06 | RASC+: Retrieval-Constrained LLM Adjudication for Clinical Value Set Authoring | fresh6 | metadata |  |
| 1526 | 2606.24051 | 2026-06 | DriveStack-VLA: Render-Teacher Alignment for BEV-Based DeepStack Vision-Language-Action Model | fresh6 | metadata |  |
| 1527 | 2606.24375 | 2026-06 | MATCH: Flow Matching for Multi-View Anomaly Detection | fresh6 | metadata |  |
| 1528 | 2606.24381 | 2026-06 | On the Stability of Prompt Ranking in Large Language Model Evaluation | fresh6 | metadata |  |
| 1529 | 2606.24447 | 2026-06 | P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling | fresh6 | metadata |  |
| 1530 | 2606.24722 | 2026-06 | Decentralised AI Training and Inference with BlockTrain | byte | metadata |  |
| 1531 | 2606.24773 | 2026-06 | Posterior Refinement: Few-Step Language Generation via Any-Order Flow Maps | fresh6 | metadata |  |
| 1532 | 2606.24898 | 2026-06 | Dense Supervision Is Not Enough: The Readout Blind Spot in Looped Language Models | fresh6 | metadata |  |
| 1533 | 2606.24950 | 2026-06 | MacroLens: A Multi-Task Benchmark for Contextual Financial Reasoning under Macroeconomic Scenarios | fresh6 | metadata |  |
| 1534 | 2606.24982 | 2026-06 | Latent Block-Diffusion Temporal Point Processes: A Semi-Autoregressive Framework for Asynchronous Event Sequen | fresh6 | metadata |  |
| 1535 | 2606.25008 | 2026-06 | Neural Scaling Universality: If Exponents Are Fixed, Time to Understand Coefficients | fresh6 | metadata |  |
| 1536 | 2606.25014 | 2026-06 | Probing Confining Dark Sectors with Cosmological Perturbations | fresh6 | metadata |  |
| 1537 | 2606.25042 | 2026-06 | Information from coincidences | fresh6 | metadata |  |
| 1538 | 2606.25091 | 2026-06 | Speculation at a Distance: Where Edge-Cloud Speculative Decoding Actually Pays Off | fresh6 | metadata |  |
| 1539 | 2606.25193 | 2026-06 | LLM4MTLs: Automated Generation and Empirical Evaluation of Model Transformation Languages | fresh6 | metadata |  |
| 1540 | 2606.25272 | 2026-06 | Characterizing Robustness in Semantic Code Clone Detection | fresh6 | metadata |  |
| 1541 | 2606.25331 | 2026-06 | Improved Large Language Diffusion Models | fresh6 | metadata |  |
| 1542 | 2606.25342 | 2026-06 | Lifelong In-Context Learning with Transformers Requires Parametric Forms of Attention | mech | metadata |  |
| 1543 | 2606.25366 | 2026-06 | Reliability-Asymmetric Spacecraft Autonomy: Co-Designing a Capable Learned GNC Stack with a Verified, Adaptati | fresh6 | metadata |  |
| 1544 | 2606.25519 | 2026-06 | Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models | fresh6 | metadata |  |
| 1545 | 2606.25605 | 2026-06 | Constraint Tax in Open-Weight LLMs: An Empirical Study of Tool Calling Suppression Under Structured Output Con | fresh6 | metadata |  |
| 1546 | 2606.25759 | 2026-06 | NEURON-Fabric: Architecture-Runtime Co-Design for Controlled Low-Bit Gradient Communication | fresh6 | metadata |  |
| 1547 | 2606.25987 | 2026-06 | Weave of Formal Thought | fresh6 | metadata |  |
| 1548 | 2606.26373 | 2026-06 | Hybrid privacy-aware semantic search: SVD-truncated document geometry and CKKS-encrypted query reranking under | fresh6 | metadata |  |
| 1549 | 2606.26556 | 2026-06 | WQ-Fusion: Dynamic Gated Attention for Cross-Domain Audio Representation | arch | metadata |  |
| 1550 | 2606.26618 | 2026-06 | Closing the Quality Gap in Low-Resource Text-to-Speech: LoRA Fine-Tuning of VoxCPM2 for Khmer and Korean | byte | metadata |  |
| 1551 | 2606.26706 | 2026-06 | Intracranial Aneurysm Classification and Segmentation via Tri-Axial ROI and Multi-Task Learning | fresh6 | metadata |  |
| 1552 | 2606.26744 | 2026-06 | HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding with Gated Residual Reduction | fresh6 | metadata |  |
| 1553 | 2606.26757 | 2026-06 | Batch-Invariant Spectral Intelligence for Robust and Explainable Insect Authentication | fresh6 | metadata |  |
| 1554 | 2606.26801 | 2026-06 | Improving Vision-Language-Action Model Fine-Tuning with Structured Stage and Keyframe Supervision | fresh6 | metadata |  |
| 1555 | 2606.26917 | 2026-06 | GEOALIGN: Geometric Rollout Curation for Robust LLM Reinforcement Learning | fresh6 | metadata |  |
| 1556 | 2606.26982 | 2026-06 | Auditing Framing-Sensitive Behavioral Instability in Large Language Models for Mental Health Interactions | fresh6 | metadata |  |
| 1557 | 2606.27019 | 2026-06 | MinGram: A Minimalist Unigram Tokenizer with High Compression and Competitive Morphological Alignment | fresh6 | metadata |  |
| 1558 | 2606.27474 | 2026-06 | Speculative Refinement: A Hybrid Autoregressive Diffusion Decoding Strategy and Its Behavior Across Benchmarks | fresh6 | metadata |  |
| 1559 | 2606.27627 | 2026-06 | HybridCodec: Modeling Discrete and Continuous Representations for Efficient Speech Language Models | fresh6 | metadata |  |
| 1560 | 2606.27818 | 2026-06 | Scalable and Differentiable Point-Cloud Registration Using Maximum Mean Discrepancy | fresh6 | metadata |  |
| 1561 | 2606.27824 | 2026-06 | Pepti-drift: Scalable Safe-Active Peptide Generation Without Inference-Time Guidance | fresh6 | metadata |  |
| 1562 | 2606.28251 | 2026-06 | Push Puppet Networks: Structured Bayesian Pruning Algorithm for Language Model Compression | fresh6 | metadata |  |
| 1563 | 2606.28732 | 2026-06 | CTC-Seeded Token Edit Refinement for Non-Autoregressive Speech Recognition | fresh6 | metadata |  |
| 1564 | 2606.28898 | 2026-06 | PASTA: A Paraphrasing And Self-Training Approach for Knowledge Updating in LLMs | fresh6 | metadata |  |
| 1565 | 2606.29095 | 2026-06 | HorizonRelight: Relighting Long-horizon Videos Consistently via Diffusion Transformers | fresh6 | metadata |  |
| 1566 | 2606.29117 | 2026-06 | An Integrated Two-Stage Deep-Learning Tool for Rapid Post-Hurricane Damage Identification and Repair Schedulin | fresh6 | metadata |  |
| 1567 | 2606.29150 | 2026-06 | Flow Reasoning Models: Turning Flows Into Efficient Recurrent Reasoners | fresh6 | metadata |  |
| 1568 | 2606.29347 | 2026-06 | Does Regime-Gated Attention Help Stock Return Prediction? A Leakage-Controlled, Pre-Registered Evaluation | arch | metadata |  |
| 1569 | 2606.29571 | 2026-06 | Anisotropy Decides Cosine vs. Rank Metrics for Text Embeddings | fresh6 | metadata |  |
| 1570 | 2606.30147 | 2026-06 | T2LDM++: A Self-Conditioned Representation Guided Diffusion Model for Realistic Text-to-LiDAR Scene Generation | fresh6 | metadata |  |
| 1571 | 2606.30247 | 2026-06 | Grounding LLM Reasoning under Incomplete Graph Evidence | fresh6 | metadata |  |
| 1572 | 2606.30449 | 2026-06 | Internal-State Probes Read the Situation, Not the Action: Three Negative Results for Pre-Action Misalignment M | fresh6 | metadata |  |
| 1573 | 2606.30669 | 2026-06 | Local Pheromone Network: Sparse Local Learning with Multi-Scale Synaptic Trails, Consolidation, and Replay | s2cited:2612.00773 | metadata |  |
| 1574 | 2606.30905 | 2026-06 | How Human Feedback Shapes AI-generated Community Notes | fresh6 | metadata |  |
| 1575 | 2606.31160 | 2026-06 | ReasonSpec-VLA: VLAs acceleration with Reasoning-Aware Speculative Decoding | fresh6 | metadata |  |
| 1576 | 2606.31203 | 2026-06 | Nonlinear modeling of the scaling law for the m/n=3/2 error field penetration threshold | small | metadata |  |
| 1577 | 2606.31252 | 2026-06 | Embodied CAD: Solver-Grounded LLM Agents for Parametric B-Rep Assembly Modeling | fresh6 | metadata |  |
| 1578 | 2606.31527 | 2026-06 | How Bilingual Are SSL Speech Models? Cross-Lingual Probing of Articulatory Encoding with Finnish and Russian E | fresh6 | metadata |  |
| 1579 | 2607.11895 | 2026-06 | AgentSociety 2: An Integrated Research Environment for Executable Social Science | fresh6 | metadata |  |
| 1580 | 2607.16237 | 2026-06 | Quantizing Recursive Reasoning Models | s2cited:2612.20448 | metadata |  |
| 1581 | 2607.18285 | 2026-06 | Edge-Efficient Transformer for End-to-End RF Spectrum Monitoring | fresh6 | metadata |  |
| 1582 | 2607.20492 | 2026-06 | PhantomFill: When the Form Demands an Answer, Language Models Invent One | fresh6 | metadata |  |
| 1583 | 2607.22634 | 2026-06 | PRESTO: Prefix-Aligned Tree Drafting for Diffusion Speculative Decoding | fresh6 | metadata |  |
| 1584 | 2607.22646 | 2026-06 | Extracting Algorithms in Pre-trained LLMs: A Case on Hidden Markov Models | fresh6 | metadata |  |
| 1585 | 2607.22662 | 2026-06 | CuraWeb: Joint Optimization of Quality, Redundancy, and Diversity for Web-Scale Pretraining Data | fresh6 | metadata |  |
| 1586 | 2607.24783 | 2026-06 | Unified Semantic Modeling Framework for Large-Scale Job Understanding at LinkedIn | fresh6 | metadata |  |
| 1587 | 2608.00011 | 2026-06 | DLLM-TTS: Block Discrete Diffusion Language Model for Text-to-Speech Synthesis | fresh6 | metadata |  |
| 1588 | 2608.21365 | 2026-06 | KSE-Web: An Analysis of Hybrid Retrieval and LLM-Assisted Query Expansion for Low-Resource Khmer Semantic Sear | fresh6 | metadata |  |
| 1589 | 2608.26140 | 2026-06 | Affix Cache for Diffusion Large Language Models | fresh6 | metadata |  |
| 1590 | 2609.05428 | 2026-06 | Grid Checkpointing: an Innovative Rollback Support for Speculative Simulation | fresh6 | metadata |  |
| 1591 | 2607.00479 | 2026-07 | Ghost in the Kernel: In-Context Learning with Efficient Transformers via Domain Generalization | mech,fresh6 | metadata |  |
| 1592 | 2607.00551 | 2026-07 | Talking Politics with Artificial Intelligence | fresh6 | metadata |  |
| 1593 | 2607.00588 | 2026-07 | A Dominant Self-Conditioning Direction Drives Repetition in Unconditional Continuous Diffusion Language Models | fresh6 | metadata |  |
| 1594 | 2607.00755 | 2026-07 | KineticXGPU: A Tensorized Collision Operator for Dark-Sector Self-Scattering | fresh6 | metadata |  |
| 1595 | 2607.01283 | 2026-07 | Scaling Laws for Grid-Based Approximate Nearest Neighbor Search in High Dimensions | fresh6 | metadata |  |
| 1596 | 2607.01511 | 2026-07 | Revisiting Chain-of-Thought Reasoning under Limited Supervision: Semi-supervised Chain-of-Thought Learning | fresh6 | metadata |  |
| 1597 | 2607.01893 | 2026-07 | Spec-AUF: Accept-Until-Fail Training under Train-Inference Misalignment for Masked Block Drafters | fresh6 | metadata |  |
| 1598 | 2607.01987 | 2026-07 | Understanding Geometric Representations in Self-Supervised Vision Transformers via Subspace Intervention | fresh6 | metadata |  |
| 1599 | 2607.02140 | 2026-07 | Probing Chemical Language Models: Effects of Pre-training and Fine-tuning | fresh6 | metadata |  |
| 1600 | 2607.02237 | 2026-07 | When Token Compression Breaks: Structural Pruning vs. Token Reduction for Robust ViT Segmentation under High C | fresh6 | metadata |  |
| 1601 | 2607.02344 | 2026-07 | Self-Gating Attention for Efficient Time Series Forecasting | arch | metadata |  |
| 1602 | 2607.02686 | 2026-07 | ASK in the Dark: Uncertainty-Gated LLM Assistance under Partial Observability | fresh6 | metadata |  |
| 1603 | 2607.02770 | 2026-07 | Gemma 4 Technical Report | s2cited:2612.13575 | metadata |  |
| 1604 | 2607.02781 | 2026-07 | Safe Inference-Time Alignment via Lagrangian Reward Augmentation | fresh6 | metadata |  |
| 1605 | 2607.02869 | 2026-07 | Reward Granularity in RLVR: Comparing Process and Outcome Reward Structures for Mathematical Reasoning in Smal | fresh6 | metadata |  |
| 1606 | 2607.02963 | 2026-07 | Parallelized Autoregressive Decoding for Omni-Modal Dense Video Captioning | fresh6 | metadata |  |
| 1607 | 2607.03333 | 2026-07 | SPORK: Self-Speculative Forking to Accelerate Agentic LLM Inference | fresh6 | metadata |  |
| 1608 | 2607.03515 | 2026-07 | Relevance-Based Embeddings: Lightweight Candidate Retrieval via Heavy-Ranker Calls | fresh6 | metadata |  |
| 1609 | 2607.03652 | 2026-07 | ELiTeFormer: An Efficient Transformer for FPGAs | fresh6 | metadata |  |
| 1610 | 2607.04068 | 2026-07 | UniSGR: Unified Framework for Semantic ID Generation and Ranking | fresh6 | metadata |  |
| 1611 | 2607.04222 | 2026-07 | Unsupervised Features Mining via Activation Geometry | fresh6 | metadata |  |
| 1612 | 2607.04470 | 2026-07 | Regime-Conditional Stabilisation of LLM-Augmented Cooperative Multi-Agent Reinforcement Learning | fresh6 | metadata |  |
| 1613 | 2607.04472 | 2026-07 | EVAS: Efficient Multimodal Temporal Forgery Localization via Audio-Visual Synergy and Steered Boundary Calibra | fresh6 | metadata |  |
| 1614 | 2607.05008 | 2026-07 | Comparison of Loss Functions for Robust Deep Learning-based Echocardiography Segmentation when Learning with P | fresh6 | metadata |  |
| 1615 | 2607.05016 | 2026-07 | Algorithmically Presented Numbers and Canonical Representations in Cryptographic Protocols | byte | metadata |  |
| 1616 | 2607.05147 | 2026-07 | DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation | fresh6 | metadata |  |
| 1617 | 2607.05250 | 2026-07 | Streaming Neural Speech Codecs through Time-Invariant Representations | fresh6 | metadata |  |
| 1618 | 2607.05316 | 2026-07 | How Much is Left? LLMs Linearly Encode Their Remaining Output Length | fresh6 | metadata |  |
| 1619 | 2607.05689 | 2026-07 | UCSC NLP at SemEval-2026 Task 10: Boundary-Aware Span Extraction and RoBERTa Classification for Conspiracy Det | fresh6 | metadata |  |
| 1620 | 2607.05722 | 2026-07 | Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation De | fresh6 | metadata |  |
| 1621 | 2607.06027 | 2026-07 | Fréchet Distance Loss on Speech Representations for Text-to-Speech Synthesis | byte | metadata |  |
| 1622 | 2607.06601 | 2026-07 | TriRoute: Unified Learned Routing for Joint Adaptive Attention, Experts, and KV-Cache Allocation | fresh6 | metadata |  |
| 1623 | 2607.06613 | 2026-07 | Pre-Training on Software Engineering Texts: Effects on Domain Adaptation and General-Language Understanding | fresh6 | metadata |  |
| 1624 | 2607.06659 | 2026-07 | The Treble Clef radio phoenix and its old nonthermal filaments | fresh6 | metadata |  |
| 1625 | 2607.06763 | 2026-07 | Trees from Marginals: Autoregressive drafting with factorized priors | fresh6 | metadata |  |
| 1626 | 2607.07026 | 2026-07 | Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata | fresh6 | metadata |  |
| 1627 | 2607.07142 | 2026-07 | Small Language Model-based Control for BBR over Low Earth Orbit Satellite Internet | fresh6 | metadata |  |
| 1628 | 2607.07386 | 2026-07 | Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity | s2cited:2612.24932 | metadata |  |
| 1629 | 2607.07388 | 2026-07 | TF-Engram: A Train-Free Engram with SSD-Backed Memory for Large Language Models | s2cited:2612.13575 | metadata |  |
| 1630 | 2607.07409 | 2026-07 | DeLS-Spec: Decoupled Long-Short Contexts for Parallel Speculative Drafting | fresh6 | metadata |  |
| 1631 | 2607.08769 | 2026-07 | Geometry and Gradient-based Partitioning for Panoramic Outdoor Reconstruction | fresh6 | metadata |  |
| 1632 | 2607.08930 | 2026-07 | BlockServe: Block-Grained Continuous Batching for High-Throughput Diffusion LLM Serving | fresh6 | metadata |  |
| 1633 | 2607.08968 | 2026-07 | Every Sample Counts: Supervised Fine-Tuning of Language Models with Pointwise Constraints | fresh6 | metadata |  |
| 1634 | 2607.09530 | 2026-07 | FreyaTTS: A Compact Tokenizer-Free Flow-Matching Transformer for Turkish-First Speech Synthesis | byte | metadata |  |
| 1635 | 2607.09791 | 2026-07 | Gauge dependence and structured-output corruption in sign-branched repetition penalties: measurements across m | fresh6 | metadata |  |
| 1636 | 2607.11097 | 2026-07 | Revisiting Matching Response and Swept Feature Volumes for Wide-baseline Omnidirectional Stereo | fresh6 | metadata |  |
| 1637 | 2607.11116 | 2026-07 | The Equilibrium Is the Initialization: Lazy Identity Collapse in Physics-Structured Deep Equilibrium Reasoning | arch | metadata |  |
| 1638 | 2607.11192 | 2026-07 | GDP.pdf: Benchmarking Grounded Multimodal Reasoning over Professional PDF Documents | s2cited:2611.03998 | metadata |  |
| 1639 | 2607.11951 | 2026-07 | GRID: Grammar-Railed Decoding for Enterprise SQL Generation | fresh6 | metadata |  |
| 1640 | 2607.12341 | 2026-07 | Policy-Conditioned Constrained Decoding for Column-Level Access Control in Text-to-SQL | fresh6 | metadata |  |
| 1641 | 2607.12446 | 2026-07 | Measuring Ultralight-Axion Coherence with Galaxy Polarization Correlations | fresh6 | metadata |  |
| 1642 | 2607.12655 | 2026-07 | Anti-Unification Completeness Analysis in PVS | fresh6 | metadata |  |
| 1643 | 2607.12696 | 2026-07 | Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for Mixture-of-Experts | fresh6 | metadata |  |
| 1644 | 2607.12707 | 2026-07 | Are gate-all-around 2D CFETs the optimal architecture for the A2 node and beyond? | fresh6 | metadata |  |
| 1645 | 2607.13020 | 2026-07 | The Carbon-Dependent Binary Frequency of CEMP-no Stars | fresh6 | metadata |  |
| 1646 | 2607.13431 | 2026-07 | Discrete Diffusion Models: A Unified Framework from Tokenization to Generation | fresh6 | metadata |  |
| 1647 | 2607.13940 | 2026-07 | A Self-Evolving Agent for Longitudinal Personal Health Management | fresh6 | metadata |  |
| 1648 | 2607.14399 | 2026-07 | Instrument Effects in Language-Model Honesty Evaluation: An Auditable Single-System Demonstration | fresh6 | metadata |  |
| 1649 | 2607.14480 | 2026-07 | Lower-Resource, Higher Scores: Language Bias in LLM Evaluators | byte | metadata |  |
| 1650 | 2607.14645 | 2026-07 | Autoregressive Modeling of Film with Applications in Video Montage | fresh6 | metadata |  |
| 1651 | 2607.14647 | 2026-07 | D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding | fresh6 | metadata |  |
| 1652 | 2607.15084 | 2026-07 | Quantifying Training Membership Information in the Hyperspherical Embedding Geometry of Face Recognition Model | fresh6 | metadata |  |
| 1653 | 2607.15175 | 2026-07 | Linear representations of grammaticality in neural language models | fresh6 | metadata |  |
| 1654 | 2607.15421 | 2026-07 | qZACH-ViT: Quantization-Aware Intrinsic Explanations with Recursive Attribution-Stabilized Optimization | byte | metadata |  |
| 1655 | 2607.15437 | 2026-07 | Two-component large-scale radio emission in Abell 2244 | fresh6 | metadata |  |
| 1656 | 2607.15525 | 2026-07 | Kolmogorov--Arnold Networks for Small Language Models | fresh6 | metadata |  |
| 1657 | 2607.15544 | 2026-07 | EpiNarrate: Agentic Generation of Grounded Narratives from Epidemiological Scenario Projections | fresh6 | metadata |  |
| 1658 | 2607.15555 | 2026-07 | LLMs Encode Relevance as a Layer-Wise Cross-Lingual Signal | fresh6 | metadata |  |
| 1659 | 2607.15565 | 2026-07 | Ask Twice, Look Twice: Prompt Echoing Resolves the Question-First Paradox in Vision-Language Models | fresh6 | metadata |  |
| 1660 | 2607.15819 | 2026-07 | In-context learning of closed form solution to simple linear regression task using transformer with linear sel | mech | metadata |  |
| 1661 | 2607.15899 | 2026-07 | ContinuityBench: A Benchmark and Systems Study of Stateful Failover in Multi-Provider LLM Routing | fresh6 | metadata |  |
| 1662 | 2607.16117 | 2026-07 | Rate-Utility Frontiers for Language Encodings: Comparing Tokens, Bytes, and Pixels Under Controlled Linguistic | byte | metadata |  |
| 1663 | 2607.16339 | 2026-07 | LaCache: Exact Caching and Precision-Adaptive Inference for Diffusion Large Language Models | fresh6 | metadata |  |
| 1664 | 2607.17019 | 2026-07 | Regularize or Localize: When Training-Time KV-Cache Geometry Pays Under Quantization | fresh6 | metadata |  |
| 1665 | 2607.17299 | 2026-07 | WAR: Workload-Aware Rollouts for Synchronous Agentic Reinforcement Learning | fresh6 | metadata |  |
| 1666 | 2607.17425 | 2026-07 | Decoder-Preserving Sparse Autoencoders: Which Readouts Survive Sparse Compression? | fresh6 | metadata |  |
| 1667 | 2607.17570 | 2026-07 | A Weisfeiler-Leman Characterization of Global-Attention Graph Transformers for Mixed-Integer Linear Programs | fresh6 | metadata |  |
| 1668 | 2607.17612 | 2026-07 | Rarity-Aware Discrete Diffusion with Spatially Consistent Decoding for Photo-Realistic Image Super-Resolution | fresh6 | metadata |  |
| 1669 | 2607.17652 | 2026-07 | FlowBlock: Wavefront-Parallel Decoding for Self-Correcting Diffusion Language Models | fresh6 | metadata |  |
| 1670 | 2607.17770 | 2026-07 | Measuring Monosemanticity in Sparse Autoencoders via Latent Activation Coherence | fresh6 | metadata |  |
| 1671 | 2607.18039 | 2026-07 | Evidence-in-the-Loop: Trace-Driven Optimization for Customer-Service LLM Agents | fresh6 | metadata |  |
| 1672 | 2607.18114 | 2026-07 | How Does Alignment Tuning Shape Representations of Sycophancy and Related Cue-Induced Biases in LLMs? | fresh6 | metadata |  |
| 1673 | 2607.18152 | 2026-07 | jina-reranker-v3.5: An Efficient Listwise Reranker with Hybrid Attention and Self-Distillation | fresh6 | metadata |  |
| 1674 | 2607.18163 | 2026-07 | OR Else: A Differentiable Trust Region for Policy Optimization | fresh6 | metadata |  |
| 1675 | 2607.18302 | 2026-07 | A Better Start for Language Models: Domain-Conditional Position Offsets | fresh6 | metadata |  |
| 1676 | 2607.18357 | 2026-07 | Decode-Time Grammars: Constrained LLM Generation over a Refinement Order of Grammar Fragments | fresh6 | metadata |  |
| 1677 | 2607.19223 | 2026-07 | AdaFlash: Adaptive Speculative Decoding via On-Policy Distilled Diffusion Drafters | fresh6 | metadata |  |
| 1678 | 2607.19708 | 2026-07 | Contact-Persistent Full Actuation for Aerial Physical Interaction | fresh6 | metadata |  |
| 1679 | 2607.20129 | 2026-07 | CUSUM-Shaped Inference-Time Monitoring and Targeted Re-Decoding for Quantized Small Language Model Reasoning | fresh6 | metadata |  |
| 1680 | 2607.21427 | 2026-07 | Context-weighted Discrete Flow Matching | fresh6 | metadata |  |
| 1681 | 2607.21731 | 2026-07 | RED-PIM: Reducing Data Movement for Transformers using Processing-in-Memory | fresh6 | metadata |  |
| 1682 | 2607.21752 | 2026-07 | Parameter-free Adaptive Sparse Attention via Compression-Based Content Selection | byte | metadata |  |
| 1683 | 2607.21866 | 2026-07 | Scaling Laws for Classical Machine Learning on Tabular Data: A Benchmark Study | small | metadata |  |
| 1684 | 2607.22043 | 2026-07 | Scaling Native Multimodal Pre-Training From Scratch | fresh6 | metadata |  |
| 1685 | 2607.22083 | 2026-07 | Nanbeige4.2-3B: Unlocking Agentic Capabilities in a Compact Model | s2cited:2612.11533 | metadata |  |
| 1686 | 2607.22094 | 2026-07 | Transforming Keystroke Noise to Text: Self-Supervised Acoustic Eavesdropping Attacks on Keyboards | fresh6 | metadata |  |
| 1687 | 2607.22334 | 2026-07 | Cross-Tokenizer On-Policy Distillation via Byte-Prefix Marginalization | byte | metadata |  |
| 1688 | 2607.22376 | 2026-07 | A Factorial Study of Synthetic Data Generation for Low-Resource Machine Translation using Grammar Books | fresh6 | metadata |  |
| 1689 | 2607.22694 | 2026-07 | Bayesian Repetition Penalty: A Principled Adjacent-Conditional Framework for Reversing Attention Collapse in A | fresh6 | metadata |  |
| 1690 | 2607.22704 | 2026-07 | Visible-Light Imaging Diagnosis of Neutral Particle Emission Tomography in the Tokamak Divertor: An Efficient  | fresh6 | metadata |  |
| 1691 | 2607.22720 | 2026-07 | CausalGate: Causal Importance Distillation for Transformer Module Pruning | fresh6 | metadata |  |
| 1692 | 2607.22884 | 2026-07 | CHiPS: Character Histograms and Positional Signals for Lightweight Authorship Attribution in Romanian Texts | fresh6 | metadata |  |
| 1693 | 2607.23377 | 2026-07 | Predict before you train: Scaling Laws for particle physics foundation models | small | metadata |  |
| 1694 | 2607.23854 | 2026-07 | Understanding Human-like Solutions in Combinatorial Optimization via Learning and Search | fresh6 | metadata |  |
| 1695 | 2607.24040 | 2026-07 | Pointer-Augmented Autoregressive Generation of Patent Claims with Joint Topology and Content Decoding | fresh6 | metadata |  |
| 1696 | 2607.24434 | 2026-07 | DraftExpert: Expansion-Aware Self-Speculative Decoding for End-Device MoE Inference | fresh6 | metadata |  |
| 1697 | 2607.24542 | 2026-07 | From transcription to semantic corpus analysis: unsupervised learning of sentence representations for ancient  | fresh6 | metadata |  |
| 1698 | 2607.24598 | 2026-07 | QueenVIS: Rethinking Image-Only Training for Video Instance Segmentation via Query Enrichment | fresh6 | metadata |  |
| 1699 | 2607.24653 | 2026-07 | Kimi K3: Open Frontier Intelligence | s2cited:2611.32063 | metadata |  |
| 1700 | 2607.24841 | 2026-07 | Neuromorphic Diffusion Language Models: Addressing Compute and Memory Bottlenecks via Sparsity and Block Denoi | fresh6 | metadata |  |
| 1701 | 2607.24869 | 2026-07 | Ranked by Position: Order Sensitivity as an Exploitable Attack Surface in LLM Listwise Recommenders | fresh6 | metadata |  |
| 1702 | 2607.25082 | 2026-07 | PLATO: Pointer Learner for Agent and Task Openness | fresh6 | metadata |  |
| 1703 | 2607.25091 | 2026-07 | Towards Robust Reinforcement Learning for Small-Scale Language Model Agents | fresh6 | metadata |  |
| 1704 | 2607.25357 | 2026-07 | Raven: High-Recall Sequence Modeling with Sparse Memory Routing | s2cited:2612.06276 | metadata |  |
| 1705 | 2607.25823 | 2026-07 | Hypothesis-Driven Shelf Generation for Personalised Recommendation | fresh6 | metadata |  |
| 1706 | 2607.25852 | 2026-07 | AngelSpec: Towards Real-World High Performance Inference with Speculative Decoding | fresh6 | metadata |  |
| 1707 | 2607.25915 | 2026-07 | Penelope: Localized Latent Recurrence for Efficient Structured Reasoning | fresh6 | metadata |  |
| 1708 | 2607.26016 | 2026-07 | MDTransformer: A Hardware-Software Co-Design of Mode-Division Photonic Transformer Accelerator with Inverse-De | fresh6 | metadata |  |
| 1709 | 2607.26119 | 2026-07 | Probing the Origins of Reasoning Performance: Representational Quality for Mathematical Problem-Solving in RL  | fresh6 | metadata |  |
| 1710 | 2607.26523 | 2026-07 | The Art of Not Forgetting A Local Learning Architecture for Continual Learning | byte | metadata |  |
| 1711 | 2607.26565 | 2026-07 | Representation Trajectories Matters: Complementary Evidence for OOD Detection and Image Classification | fresh6 | metadata |  |
| 1712 | 2607.26838 | 2026-07 | Tight Generalization Bound for AdaBoost | fresh6 | metadata |  |
| 1713 | 2607.27011 | 2026-07 | Qwen-Audio-3.0-Gen-Preview Technical Report | fresh6 | metadata |  |
| 1714 | 2607.27122 | 2026-07 | Towards Grounded GI Endoscopy VQA via Multi-Task Learning on Small VLMs | fresh6 | metadata |  |
| 1715 | 2607.27172 | 2026-07 | Improving Item Discoverability in e-Commerce Search via Related Intent Generation | fresh6 | metadata |  |
| 1716 | 2607.27386 | 2026-07 | Beyond the Bidirectional Promise: Re-evaluating the Robustness of Diffusion Language Models | fresh6 | metadata |  |
| 1717 | 2607.27832 | 2026-07 | The X-ray catalogue of FGK stars within 10 pc: The coronal temperature-brightness relation explained with the  | small | metadata |  |
| 1718 | 2607.28056 | 2026-07 | Angular Momentum Evolution from Core to Disk Scales in the Early Phase of Star Formation: Constraints from HH  | fresh6 | metadata |  |
| 1719 | 2607.29031 | 2026-07 | Auto-JEPA: A Latent World Model of Continuous Intent for End-to-End Autonomous Driving | fresh6 | metadata |  |
| 1720 | 2607.29250 | 2026-07 | Data Turnstile: A Scalable Open Framework for Function-Calling Data Generation | fresh6 | metadata |  |
| 1721 | 2608.00030 | 2026-07 | SLMs as Multi-Agent Routers: A Progressive SFT and Reinforcement Learning Approach | fresh6 | metadata |  |
| 1722 | 2608.00146 | 2026-07 | DiffusionGemma Technical Report | fresh6 | metadata |  |
| 1723 | 2608.11231 | 2026-07 | LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs | s2cited:2612.28608 | metadata |  |
| 1724 | 2608.14653 | 2026-07 | Do Uncertainty Signals Help? A Systematic Study of Uncertainty-Aware Decoding with Rollback Mechanisms | fresh6 | metadata |  |
| 1725 | 2608.21384 | 2026-07 | Beyond Two Bytes per Letter: Tokenization Overhead in Cyrillic AI Systems | byte | metadata |  |
| 1726 | 2609.02897 | 2026-07 | Margins, Not Windows: Training-Free Per-Step Lossy Speculative Decoding | fresh6 | metadata |  |
| 1727 | 2609.19148 | 2026-07 | Modality Discrepancy Transformer for Ambivalence and Hesitancy Recognition | fresh6 | metadata |  |
| 1728 | 2609.20830 | 2026-07 | Reviser: Writing and Editing Text with Autoregressive Cursor Actions | fresh6 | metadata |  |
| 1729 | 2608.00434 | 2026-08 | AdaMTP: An Adaptive Training Paradigm for Multi-Token Prediction | fresh6 | metadata |  |
| 1730 | 2608.00485 | 2026-08 | SERL-SQL: Selective Hindsight Distillation for Text-to-SQL Reinforcement Agentic Learning | fresh6 | metadata |  |
| 1731 | 2608.00531 | 2026-08 | CURE: Local Uncertainty Repair for Block-Parallel Speculative Decoding | fresh6 | metadata |  |
| 1732 | 2608.00582 | 2026-08 | Writing-System-Level Tokenizer Adaptation for Byte-Level BPE | byte | metadata |  |
| 1733 | 2608.00837 | 2026-08 | Pruned BPE: Post-training Visibility Pruning and Token Reallocation for Byte Pair Encoding | byte | metadata |  |
| 1734 | 2608.01598 | 2026-08 | PICTURE: Enhancing Theory-of-Mind in Large Language Models by Revealing, Not Hiding, Characters' Lack of Knowl | fresh6 | metadata |  |
| 1735 | 2608.01651 | 2026-08 | Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs | fresh6 | metadata |  |
| 1736 | 2608.01738 | 2026-08 | SPEAR: Selection-aware Personalized End-to-end Adaptive Rewriting and Retrieval for Community Search | fresh6 | metadata |  |
| 1737 | 2608.01826 | 2026-08 | Multi-View Unified Camera Fields: Geometry-Shaped Action-Facing Representations for RGB-Only Multi-Camera VLA  | fresh6 | metadata |  |
| 1738 | 2608.01865 | 2026-08 | Analyzing Speech Condition Effects in Dysarthric ASR: A Layer-wise Probing Study | fresh6 | metadata |  |
| 1739 | 2608.02123 | 2026-08 | From Chains to Trees: Parent-Conditioned Drafting for Semi-Autoregressive Speculative Decoding | fresh6 | metadata |  |
| 1740 | 2608.02515 | 2026-08 | LiveMem: Maintaining Memory State Continuity in Long-Running LLM Inference | s2cited:2611.32063 | metadata |  |
| 1741 | 2608.02791 | 2026-08 | Better, Stronger, Faster, and Broader: Structured All-Mask Prediction for MLLM-Based Segmentation | fresh6 | metadata |  |
| 1742 | 2608.02989 | 2026-08 | AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding | fresh6 | metadata |  |
| 1743 | 2608.03035 | 2026-08 | Language Models Encode the Contextual Truth of Propositions | fresh6 | metadata |  |
| 1744 | 2608.03065 | 2026-08 | Efficient Grammar-Constrained Decoding via Parser Stack Classification | fresh6 | metadata |  |
| 1745 | 2608.03089 | 2026-08 | Scalable Frequency- and Length-Aware Subdocument Deduplication for Large Language Model Pretraining | fresh6 | metadata |  |
| 1746 | 2608.03091 | 2026-08 | Position Bias Undermines Preference Consistency in Listwise LLM-Based Reranking | fresh6 | metadata |  |
| 1747 | 2608.03494 | 2026-08 | Beyond Initialization Loss: A Systematic Study of Token Embedding Initialization Strategies for LLM Vocabulary | fresh6 | metadata |  |
| 1748 | 2608.03573 | 2026-08 | SFT Conflicts, RL Coexists: A Theoretical and Empirical Analysis of Multi-Task Learning for LLMs | fresh6 | metadata |  |
| 1749 | 2608.03599 | 2026-08 | Disentangling Language Modeling and Boundaries | fresh6 | metadata |  |
| 1750 | 2608.03803 | 2026-08 | M-GATE: Multilingual Grammar, Accuracy in Translation, and Efficiency Benchmark for Large Language Models | fresh6 | metadata |  |
| 1751 | 2608.03887 | 2026-08 | Omega-S: A Functional Resilience Index for LLM Fine-Tuning | fresh6 | metadata |  |
| 1752 | 2608.03892 | 2026-08 | Intertemporal Preference Steering in Qwen3 via Contrastive Activation Addition | fresh6 | metadata |  |
| 1753 | 2608.04169 | 2026-08 | On Design Principles for Efficient Heterogeneous DRAM-PIM-GPU Systems | fresh6 | metadata |  |
| 1754 | 2608.04348 | 2026-08 | iStructTab: Structured Feature Sequencing for Multimodal Learning of Image and Tabular Data | fresh6 | metadata |  |
| 1755 | 2608.04355 | 2026-08 | The Calibration Floor: Format Repair Can Masquerade as Self-Correction at Small-to-Mid Scale | fresh6 | metadata |  |
| 1756 | 2608.04428 | 2026-08 | Deltoris: Enabling Real-time VLA Inference in Embodied AI via Bit-level Sparsity and Speculative Inference | fresh6 | metadata |  |
| 1757 | 2608.04678 | 2026-08 | Kathleen Writes: Autoregressive Generation and Data Scaling Without Attention | byte,fresh6 | metadata |  |
| 1758 | 2608.04944 | 2026-08 | A geometry-based deep equilibrium model for image restoration under multiplicative Gamma noise | arch | metadata |  |
| 1759 | 2608.05088 | 2026-08 | MALT: Lightweight Curvature-Aware Muon via Diagonal Preconditioning | fresh6 | metadata |  |
| 1760 | 2608.05303 | 2026-08 | EdgeXpert: An Edge Device for Memory-Efficient LLM Inference with Mixture-of-Experts and Speculative Decoding | fresh6 | metadata |  |
| 1761 | 2608.05329 | 2026-08 | Frozen but Not Always Accessible: A Representation Analysis of Genomic Language Models | fresh6 | metadata |  |
| 1762 | 2608.05472 | 2026-08 | Matrix Zonotopic Attention: A Context-Adaptive Value Projection for Set Transformers | fresh6 | metadata |  |
| 1763 | 2608.05493 | 2026-08 | Learning Context-Free Grammars for Grammar-Constrained Decoding via Declarative Agentic Programming with Guara | fresh6 | metadata |  |
| 1764 | 2608.05643 | 2026-08 | Refining Over Resampling: Test-Time Self-Correction for LLM Reasoning | fresh6 | metadata |  |
| 1765 | 2608.05859 | 2026-08 | Evidential Rule Learning for Interpretable Classification with Abstention | fresh6 | metadata |  |
| 1766 | 2608.05956 | 2026-08 | Certifying Collective Reasoning in Multi-Agent Systems via Koopman Spectral Analysis | fresh6 | metadata |  |
| 1767 | 2608.06628 | 2026-08 | Retrofitting Linear Attention into Diffusion Language Models | fresh6 | metadata |  |
| 1768 | 2608.06638 | 2026-08 | MI-MIDI: Mechanistic Interpretability of Text-to-MIDI Generation Models via Probing, Lenses and Steering | fresh6 | metadata |  |
| 1769 | 2608.06641 | 2026-08 | From Documentation to Zero-day Vulnerabilities: LLM-Driven Fuzzing of JavaScript Engines in PDF Readers | fresh6 | metadata |  |
| 1770 | 2608.06908 | 2026-08 | Calibrating WEAT Against Anisotropy: ZCA Whitening as a Geometric Pre-Processing Step for Embedding Associatio | fresh6 | metadata |  |
| 1771 | 2608.07009 | 2026-08 | HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management | s2cited:2612.15197 | metadata |  |
| 1772 | 2608.07897 | 2026-08 | Semantic-Aided Iterative Decoding for Uplink Non-Orthogonal Transmission | byte,fresh6 | metadata |  |
| 1773 | 2608.08086 | 2026-08 | Archer: Adaptive Reuse of Cached Hidden States for Efficient Rollback in Diffusion Language Models | fresh6 | metadata |  |
| 1774 | 2608.08097 | 2026-08 | OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching | s2cited:2612.15197 | metadata |  |
| 1775 | 2608.08113 | 2026-08 | Think Deep, Speak Once: Relit, A Recursive Latent Implicit Transformer Framework | fresh6 | metadata |  |
| 1776 | 2608.08159 | 2026-08 | When Is a Steerable Concept Representation Real? Measurement Confounds in a Cross-Family Audit of Neuroscience | fresh6 | metadata |  |
| 1777 | 2608.08570 | 2026-08 | FailForge: Distilling Procedural Competence from Persistent Failures into Code Agents | fresh6 | metadata |  |
| 1778 | 2608.08989 | 2026-08 | How Far Do Foundation Models Transfer to Infant Signals? A Cross-Dataset Transfer Audit with a Unified Need On | byte | metadata |  |
| 1779 | 2608.09432 | 2026-08 | ZetaGPT: A Reference Implementation of Positional--Encoding--Free State--Space--Attention Language Models | fresh6 | metadata |  |
| 1780 | 2608.09444 | 2026-08 | Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching | s2cited:2612.20448 | metadata |  |
| 1781 | 2608.09656 | 2026-08 | EgoHieraLoc: A Cortically Inspired Hierarchical Segmentation-Guided Framework for Egocentric Visual Query Loca | fresh6 | metadata |  |
| 1782 | 2608.09880 | 2026-08 | Financial Numerical Prediction and Allocation as Token Generation | fresh6 | metadata |  |
| 1783 | 2608.10137 | 2026-08 | The Parser Already Knows: Lightweight Bias Correction in Constrained Decoding | fresh6 | metadata |  |
| 1784 | 2608.10188 | 2026-08 | What Actually Serializes GPU LZ77 Decode: Three Decoders, Three Mechanisms, and an Encode-Time Lever That Remo | byte | metadata |  |
| 1785 | 2608.10279 | 2026-08 | Withholding the Completing Chunk: Exact Release-Boundary Equivalence for Production Streaming Guardrails | fresh6 | metadata |  |
| 1786 | 2608.10430 | 2026-08 | Actionable Hallucination Detection: Translating Latent Uncertainty into Agentic Critique | fresh6 | metadata |  |
| 1787 | 2608.10602 | 2026-08 | Gaussian Sculpting: End-to-End Controllable Surface Reconstruction via Field Optimization | fresh6 | metadata |  |
| 1788 | 2608.10605 | 2026-08 | Compute-Optimal Is Not Cluster-Optimal: Systems-Aware Scaling for Sparse Mixture-of-Experts | fresh6 | metadata |  |
| 1789 | 2608.11071 | 2026-08 | Scaling Laws for Majority-based Opinion Dynamics in the Presence of Stubborn Agents | small | metadata |  |
| 1790 | 2608.11205 | 2026-08 | AdvFD: Boosting Visual Generation via Adversarial Fr'echet Distance Loss | fresh6 | metadata |  |
| 1791 | 2608.11352 | 2026-08 | ODE-Based Transformer Decoders for Iterative Sign Language Translation | fresh6 | metadata |  |
| 1792 | 2608.11579 | 2026-08 | Efficient Compilation for Hamiltonian Simulation via Global Binary Symplectic Form Simplification | fresh6 | metadata |  |
| 1793 | 2608.11593 | 2026-08 | Luna-TTS Family Technical Report | fresh6 | metadata |  |
| 1794 | 2608.11719 | 2026-08 | Do Not Let CNOTs Overwhelm the Decoder: Scheduling Transversal Gates for Fast FTQC | fresh6 | metadata |  |
| 1795 | 2608.12082 | 2026-08 | Rethinking Language Model-Based Generative Speech Enhancement in the Latent Space of a Neural Audio Codec | fresh6 | metadata |  |
| 1796 | 2608.12086 | 2026-08 | Look What the Probes Dragged In! Real-World Chest X-ray Shortcuts in MedCLIP | fresh6 | metadata |  |
| 1797 | 2608.12149 | 2026-08 | Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Pla | s2cited:2612.18111 | metadata |  |
| 1798 | 2608.12574 | 2026-08 | Trie Automata for Constrained Decoding over Large Finite Sets | fresh6 | metadata |  |
| 1799 | 2608.12898 | 2026-08 | TeleOCR: Navigating Document Parsing Across Digital and Camera-Captured Documents | fresh6 | metadata |  |
| 1800 | 2608.12913 | 2026-08 | Decoupled Contrastive Decoding via Expert-Aligned Drafting | fresh6 | metadata |  |
| 1801 | 2608.12932 | 2026-08 | FlashDrive: Flash Vision-Language-Action Inference for Autonomous Driving | fresh6 | metadata |  |
| 1802 | 2608.13277 | 2026-08 | Mixture of Training: Recombining Small-Scale Scaffolded Pretraining Runs into a Larger Language Model | fresh6 | metadata |  |
| 1803 | 2608.13420 | 2026-08 | Enhancing Virtual Agents through SLMs and Edge-Computing: An Exploratory Evaluation of Think and Memory Proces | fresh6 | metadata |  |
| 1804 | 2608.13925 | 2026-08 | CForce: Boosting Parallel Decoding for dLLMs via Consistency Forcing | fresh6 | metadata |  |
| 1805 | 2608.13942 | 2026-08 | Maximizing Nonclassicality of Massive Objects via Quantum Zeno Effect | fresh6 | metadata |  |
| 1806 | 2608.13959 | 2026-08 | Repair, Not Improvement: Decomposing Constrained Decoding in Tool-Call Abstention | fresh6 | metadata |  |
| 1807 | 2608.14026 | 2026-08 | MMDynOpt-Agent: Dynamic Optimization for Multimodal Large Language Model Reasoning via Reinforcement Learning | fresh6 | metadata |  |
| 1808 | 2608.14210 | 2026-08 | How Much Do Legal RAG Systems Still Hallucinate? | fresh6 | metadata |  |
| 1809 | 2608.14387 | 2026-08 | Linearised quantum signal processing | fresh6 | metadata |  |
| 1810 | 2608.14691 | 2026-08 | The Quantum Shortcut: Complex Phase-State Dynamics Reduce the Optimization Steps of Sequence Models | byte | metadata |  |
| 1811 | 2608.15018 | 2026-08 | S2-MoE: Enabling Efficient Self-Speculative Decoding for Mixture-of-Experts on Edge Devices | fresh6 | metadata |  |
| 1812 | 2608.15046 | 2026-08 | Certifying Compressed Language Models: An Audit and a Statistical Toolkit | fresh6 | metadata |  |
| 1813 | 2608.15080 | 2026-08 | A Pilot Study of Autocompleting Tokenizers | byte,fresh6 | metadata |  |
| 1814 | 2608.15207 | 2026-08 | ICL-SEC: Iterative Cross-Layer Semantic Error Correction | fresh6 | metadata |  |
| 1815 | 2608.15223 | 2026-08 | TRACE-BN: Transferring Bangla-English Tutoring Behavior to a Sub-1B Offline Language Model | fresh6 | metadata |  |
| 1816 | 2608.15239 | 2026-08 | Learning reshapes power-law anisotropy in internal representations | fresh6 | metadata |  |
| 1817 | 2608.15297 | 2026-08 | TinyDETR-Pose: Towards End-to-End Real-Time Single-Stage 6DoF Object Pose Estimation with Lightweight Transfor | fresh6 | metadata |  |
| 1818 | 2608.15323 | 2026-08 | When Do Concepts Become Functionally Sufficient During Language-Model Training? | fresh6 | metadata |  |
| 1819 | 2608.15343 | 2026-08 | Feed-Forward Hierarchical Gaussian Diffusion for Extreme CT Reconstruction | fresh6 | metadata |  |
| 1820 | 2608.15425 | 2026-08 | NumerosityVLM: A Cognitively Inspired Benchmark for Interpreting Numerosity Representations in Vision-Language | fresh6 | metadata |  |
| 1821 | 2608.15533 | 2026-08 | DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding | s2cited:2612.28739 | metadata |  |
| 1822 | 2608.16023 | 2026-08 | Cached LLM Probability Retrieval for Speech Recognition | fresh6 | metadata |  |
| 1823 | 2608.16326 | 2026-08 | KC-BFPRL: Knowledge-Guided Multi-UAV Collaboration for Grassland Restoration via Bilevel Formerpointer-Based R | fresh6 | metadata |  |
| 1824 | 2608.16353 | 2026-08 | HalluTracer: Pre-Decoding Truthfulness Prediction via Depth-Averaged Probe-Logit | fresh6 | metadata |  |
| 1825 | 2608.16783 | 2026-08 | Quantum Simulation of QCD in Axial Gauge | fresh6 | metadata |  |
| 1826 | 2608.16844 | 2026-08 | Proteus: Incremental Memory Activation for Long-Context Sequence Modeling | s2cited:2611.32063 | metadata |  |
| 1827 | 2608.17183 | 2026-08 | Benchmarking the Benchmarks: Evaluating Automated Safety Benchmarks for Small Language Models | fresh6 | metadata |  |
| 1828 | 2608.17237 | 2026-08 | Training-Free Agentic Computer Vision for Structural Component Detection in 2D Structural Framing Plans | fresh6 | metadata |  |
| 1829 | 2608.17286 | 2026-08 | Abra: Scaling Diffusion Image Training | fresh6 | metadata |  |
| 1830 | 2608.17325 | 2026-08 | What Tokens are Learned when Tokenization is Optimized Jointly with Language Modeling? | byte,fresh6 | metadata |  |
| 1831 | 2608.17567 | 2026-08 | Domain-Adapted Molecular Language Models for Efficient Search of Make-on-Demand Libraries | fresh6 | metadata |  |
| 1832 | 2608.17966 | 2026-08 | SFMformer: A Spatial-Frequency Modulation Transformer for Lightweight Image Super-Resolution | fresh6 | metadata |  |
| 1833 | 2608.18062 | 2026-08 | TokEval: A Tokenizer Evaluation Suite | fresh6 | metadata |  |
| 1834 | 2608.18656 | 2026-08 | FlashAttention for Scalable Vector Architectures | fresh6 | metadata |  |
| 1835 | 2608.19075 | 2026-08 | ReWEIGH the Evidence: Calibrating Token-Level Ordinal Visual Evidence to Mitigate Hallucinations in Large Visi | fresh6 | metadata |  |
| 1836 | 2608.19385 | 2026-08 | Beyond Recognition: Compact Multi-Domain Arabic Manuscript HTR with Candidate-Selection Analysis and Evidence- | fresh6 | metadata |  |
| 1837 | 2608.19491 | 2026-08 | Activation-Keyed Momentum: An Anisotropic Momentum Update via the Delta Rule | fresh6 | metadata |  |
| 1838 | 2608.19534 | 2026-08 | AEGIS: Attention-Embedding Gradient Isolation Shield - Triple-Channel Gradient Masking for Privacy-Preserving  | fresh6 | metadata |  |
| 1839 | 2608.19567 | 2026-08 | Block3D: Efficient Text-to-3D Generation via Block-Wise Diffusion | fresh6 | metadata |  |
| 1840 | 2608.19748 | 2026-08 | Truncate Bad, Upweight Good: BoN-Style Distillation via Rank-Based Classification | fresh6 | metadata |  |
| 1841 | 2608.20011 | 2026-08 | Manifold Drift in Flow Preference Optimization: A Root Cause of Reward Hacking | fresh6 | metadata |  |
| 1842 | 2608.20210 | 2026-08 | Daedalus-150M: A Convolution-Attention Hybrid Designed for CPU Inference | fresh6 | metadata |  |
| 1843 | 2608.20290 | 2026-08 | Phantom Gains: Auditing Self-Improvement Against a Measured Null | fresh6 | metadata |  |
| 1844 | 2608.20326 | 2026-08 | $TCP_α$: Margin-Controlled Confidence estimation for reliable Music Information Retrieval | fresh6 | metadata |  |
| 1845 | 2608.20632 | 2026-08 | Sparse Token Routing in Efficient Transformers | fresh6 | metadata |  |
| 1846 | 2608.20720 | 2026-08 | AffordAny: Open-World 3D Affordance Grounding from Monocular RGB Images via Vision-Language-Guided Geometric R | fresh6 | metadata |  |
| 1847 | 2608.20743 | 2026-08 | Is Multimodal Speculative Decoding Ready for Diffusion-Based Parallel Drafting? A Survey and Empirical Diagnos | fresh6 | metadata |  |
| 1848 | 2608.20768 | 2026-08 | Beyond Endpoint Gains: A Weight-Delta Audit of Medical Specialization | fresh6 | metadata |  |
| 1849 | 2608.20839 | 2026-08 | SAC-Copula: Quality-Preserving Watermarking for Diffusion Language Models via Smooth Correlated Gumbel Fields | fresh6 | metadata |  |
| 1850 | 2608.21447 | 2026-08 | BIMScript: Material-Aware Structured Scene Programs for BIM Ingestion | fresh6 | metadata |  |
| 1851 | 2608.21837 | 2026-08 | Towards Bitstream-corrupted Harsh Visual Understanding: Through Bitstream Language Modeling as Robust Semantic | byte,fresh6 | metadata |  |
| 1852 | 2608.22065 | 2026-08 | Discovering Dual-Origin Slow Wind from Solar Orbiter with Self-Supervised Contrastive Learning | fresh6 | metadata |  |
| 1853 | 2608.22338 | 2026-08 | AcroMELD: Recovering Interactive PDF Forms with Structure-Aware Graph Set Transformers | fresh6 | metadata |  |
| 1854 | 2608.22614 | 2026-08 | What AstroPT knows about galaxies, and what that can teach us about LLMs | fresh6 | metadata |  |
| 1855 | 2608.22758 | 2026-08 | XTC: Head-Aware Sampling by Excluding Top Choices | fresh6 | metadata |  |
| 1856 | 2608.22760 | 2026-08 | ByteAction: Byte-space Action Recognition Foundation Model | byte | metadata |  |
| 1857 | 2608.23001 | 2026-08 | PatchWrite: One Line, Not One Section -- Compile-Gated, Validity-Preserving Editing for AI-Drafted Manuscripts | fresh6 | metadata |  |
| 1858 | 2608.23391 | 2026-08 | Cross-Domain, Multi-Task Data-to-Text Generation without In-Domain Training Data | fresh6 | metadata |  |
| 1859 | 2608.23419 | 2026-08 | Robustness of IR Models to Collection Growth | fresh6 | metadata |  |
| 1860 | 2608.23634 | 2026-08 | The Blending Ratio Is Not Where the Performance Is: Diagnosing Prototype Blending for Few-Shot Adaptation of V | fresh6 | metadata |  |
| 1861 | 2608.23725 | 2026-08 | Response Renormalization for Critical Deep Equilibrium Models | arch | metadata |  |
| 1862 | 2608.23830 | 2026-08 | Mitigating Exploration Bias in RL for Multi-Instruction Following | fresh6 | metadata |  |
| 1863 | 2608.24004 | 2026-08 | AgentSpec: Speculative Decoding for Batch Inference of LLM Agents | fresh6 | metadata |  |
| 1864 | 2608.24105 | 2026-08 | DRRG: A Discrete Diffusion Framework for Radiology Report Generation | fresh6 | metadata |  |
| 1865 | 2608.24411 | 2026-08 | ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping | fresh6 | metadata |  |
| 1866 | 2608.24462 | 2026-08 | Mahalanobis-Based Multi-Head Attention for Complex State Propagation | fresh6 | metadata |  |
| 1867 | 2608.24603 | 2026-08 | Gripper-aware Vision Language Action Models | fresh6 | metadata |  |
| 1868 | 2608.24658 | 2026-08 | Parason: Revealing Subtask and Trial Parallelism in LLM Reasoning | fresh6 | metadata |  |
| 1869 | 2608.25104 | 2026-08 | SWIM: Step-Wise Integrated Measure for Session-supervised List Evaluation in Generative Re-ranking | fresh6 | metadata |  |
| 1870 | 2608.25138 | 2026-08 | Drift Variation Autoencoder: Unifying Generation and Representation Learning through Conditional Posterior Flo | fresh6 | metadata |  |
| 1871 | 2608.25580 | 2026-08 | V-Rubrics: Visual Faithfulness via Rubric-Based Reinforcement Learning | fresh6 | metadata |  |
| 1872 | 2608.25679 | 2026-08 | Foundations of Global Ocean Climate Modelling at all Scales | fresh6 | metadata |  |
| 1873 | 2608.25738 | 2026-08 | MeMark: Membrane-Space Watermarking for Spiking Neural Networks | fresh6 | metadata |  |
| 1874 | 2608.25768 | 2026-08 | MoganBert-TR: A Turkish Encoder Foundation Model Trained from Scratch with a CLM-to-MLM Curriculum | fresh6 | metadata |  |
| 1875 | 2608.26004 | 2026-08 | AsymSpec: Context-Asymmetric Speculative Decoding for Agentic LLMs | fresh6 | metadata |  |
| 1876 | 2608.26449 | 2026-08 | Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility | byte | metadata |  |
| 1877 | 2608.26676 | 2026-08 | FOCUS & RePAIR: Mitigating Text Degeneration via Token-Level Guidance for Pruned Large Language Models | fresh6 | metadata |  |
| 1878 | 2608.26926 | 2026-08 | A Layer Importance Metric for Quantization Accounting for the Speed-Quality Trade-off in Autoregressive Models | fresh6 | metadata |  |
| 1879 | 2608.27354 | 2026-08 | Super-Resolution of Range-Doppler Maps: A Case Study with Chirp-Sequence Radar and Transformer | fresh6 | metadata |  |
| 1880 | 2608.27796 | 2026-08 | ReToolSQL: Agentic Reinforcement Learning for Robust Text-to-SQL | fresh6 | metadata |  |
| 1881 | 2608.28001 | 2026-08 | FocusGen: Expanding Visual Design Exploration with a Simulated Focus Group of Persona Agents | fresh6 | metadata |  |
| 1882 | 2608.28151 | 2026-08 | Nested Byte-Level Vocabularies Are Cheap to Deploy and Expensive to Share: A Pre-Registered Negative Result | byte,fresh6 | metadata |  |
| 1883 | 2608.28229 | 2026-08 | Stay Within Your Bounds: Distance-Guided Decoding for Guaranteed Context-Free Grammar Compliance | fresh6 | metadata |  |
| 1884 | 2608.28678 | 2026-08 | Evaluating Constrained Iterative Refinement for Scalable Vector Graphics Generation with Off-the-Shelf VLMs | fresh6 | metadata |  |
| 1885 | 2608.29174 | 2026-08 | Sustained Heterogeneity: an emergent collective mechanism in LLM-driven traffic | fresh6 | metadata |  |
| 1886 | 2608.29249 | 2026-08 | Validating FKG.in: Soundness Assessment in LLM-Augmented Indian Food Knowledge | fresh6 | metadata |  |
| 1887 | 2608.29578 | 2026-08 | The Edge Spectrum of Choice-Derived Item Graphs: Strong and Weak Edges Encode Different Relations in Collabora | fresh6 | metadata |  |
| 1888 | 2608.29618 | 2026-08 | Multi-Access Speculative Inference: Uplink or Downlink? | fresh6 | metadata |  |
| 1889 | 2608.30092 | 2026-08 | Arkios: An Open Bilingual English-Nepali Language Model Trained From Scratch, with a Devanagari-Aware Tokenize | byte,fresh6 | metadata |  |
| 1890 | 2608.30252 | 2026-08 | Strong Drafts Need Compact Memories: Long-Context Speculative Decoding with Compressed KV Cache | fresh6 | metadata |  |
| 1891 | 2608.30310 | 2026-08 | Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs | s2cited:2612.28608 | metadata |  |
| 1892 | 2608.30320 | 2026-08 | On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability | fresh6 | metadata |  |
| 1893 | 2608.30337 | 2026-08 | In-Context Learning with Tabular Foundation Models and Problem Transformations for Multilabel Antimicrobial Pr | mech | metadata |  |
| 1894 | 2608.30384 | 2026-08 | RSLM: Training-Free Vector Quantization for Approximate Nearest Neighbor Search | fresh6 | metadata |  |
| 1895 | 2609.00196 | 2026-08 | WHALE: A Simple Recipe for Joint Harness-Weight Optimization | fresh6 | metadata |  |
| 1896 | 2609.00297 | 2026-08 | Geometry-aware Latent Autoregressive Generative Model for PDEs in Complex Domains | fresh6 | metadata |  |
| 1897 | 2609.00355 | 2026-08 | Vision Is Not Overhead: One-Pass Block Drafting for Lossless Speculative Decoding in Vision-Language Models | fresh6 | metadata |  |
| 1898 | 2609.11955 | 2026-08 | R2VC: Modular Fact-Checking with Retrieval, Verification, and Confidence Calibration | fresh6 | metadata |  |
| 1899 | 2609.22098 | 2026-08 | TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding | fresh6 | metadata |  |
| 1900 | 2609.22135 | 2026-08 | Read-Best Is Not Steer-Best: A Probing--Steering Layer Dissociation in Omni-Modal Large Language Models | fresh6 | metadata |  |
| 1901 | 2609.22156 | 2026-08 | The Limits of Speculation: Bounding Speculative Decoding in Mixture-of-Experts | fresh6 | metadata |  |
| 1902 | 2609.22197 | 2026-08 | Dissecting Hierarchical Reasoning Models: A Mechanistic Study | fresh6 | metadata |  |
| 1903 | 2609.26126 | 2026-08 | The Cost of Conservation: Coordination-Memory Laws for Exact-Support Generation | fresh6 | metadata |  |
| 1904 | 2609.27758 | 2026-08 | Hard Negatives Reveal What Easy Negatives Hide: Cross-Lingual Harmfulness Representations Degrade with Resourc | fresh6 | metadata |  |
| 1905 | 2609.27811 | 2026-08 | A Decade of Climate Polarization on Brazilian YouTube using Language Models | fresh6 | metadata |  |
| 1906 | 2609.29504 | 2026-08 | PROOF: Profiling Reliability of Object-Level Facts in Large Language Models | fresh6 | metadata |  |
| 1907 | 2610.28642 | 2026-08 | Controllable Generative Recommendation via Guided Token Refinement | fresh6 | metadata |  |
| 1908 | 2611.33161 | 2026-08 | Constraint-Aware Test-Time Scoring for LLM and VLM Candidate Selection | fresh6 | metadata |  |
| 1909 | 2609.00561 | 2026-09 | Comparison of Algebraic Block Multi-Coloring and Leiden Methods for Parallel Preconditioning in the ICCG Metho | fresh6 | metadata |  |
| 1910 | 2609.00590 | 2026-09 | CRAFT: Fine-Tuning Pre-hoc Explainability in AI-native 6G RAN | fresh6 | metadata |  |
| 1911 | 2609.00610 | 2026-09 | Streaming4D: Accelerate 4D World Models via Block-wise Video Generation and Incremental Reconstruction | fresh6 | metadata |  |
| 1912 | 2609.00667 | 2026-09 | From Saliency to Discriminability: Rank-Preserving Visual Token Pruning for VLM Rerankers | fresh6 | metadata |  |
| 1913 | 2609.00816 | 2026-09 | Can Scene Text Recognition Read Rare Compositions? | fresh6 | metadata |  |
| 1914 | 2609.01068 | 2026-09 | OUTLETS: Output-Length Prediction from Speculative Decoding Backbones | fresh6 | metadata |  |
| 1915 | 2609.01081 | 2026-09 | StateSwap: Probing Support-Elimination Hidden States in Multiple-Choice Questions | fresh6 | metadata |  |
| 1916 | 2609.01279 | 2026-09 | Some Emotions Run Deeper: Layer-wise Probing and Causal Intervention in Large Language Models | fresh6 | metadata |  |
| 1917 | 2609.01431 | 2026-09 | Efficiently Estimating Optimal Hyperparameter Scaling Laws through Power-Law Entropy Search | small | metadata |  |
| 1918 | 2609.01551 | 2026-09 | What, Where, and How: Probing Spatiotemporal Representations in Video Foundation Models | fresh6 | metadata |  |
| 1919 | 2609.01560 | 2026-09 | H3-World: Turning Language Understanding into World Control | fresh6 | metadata |  |
| 1920 | 2609.02339 | 2026-09 | AGI Maze Prediction Datasets: A Compact Benchmark for Learning World Dynamics with Transformers | byte | metadata |  |
| 1921 | 2609.02411 | 2026-09 | The Diagnosis a Reporter Leaves Unspoken: Surfacing Frozen Tumor Features for Brain-Tumor MRI Reporting | fresh6 | metadata |  |
| 1922 | 2609.02514 | 2026-09 | AceSpec: An Asymmetric Edge-Cloud Collaborative Framework for Communication-Efficient LLM Inference | fresh6 | metadata |  |
| 1923 | 2609.03181 | 2026-09 | Jina-OCR-v1: Efficient Document Parsing with Speculative Decoding and Dense Verifiable Rewards | fresh6 | metadata |  |
| 1924 | 2609.03273 | 2026-09 | Contextual Tamil Spelling and Grammar Correction Using Progressively Fine-Tuned Sequence-to-Sequence Transform | fresh6 | metadata |  |
| 1925 | 2609.03320 | 2026-09 | Beyond .WAV: Design and Software Verification of VocalCap, a Traceable Browser-Based Audio Capture System for  | byte | metadata |  |
| 1926 | 2609.03376 | 2026-09 | Spruce: Scalable Private Outsourced Retrieval Using Compact Embeddings | fresh6 | metadata |  |
| 1927 | 2609.03441 | 2026-09 | Does SRL Pave the Road to Explainable Reasoning? Lessons Learned from an Implementer's Perspective | fresh6 | metadata |  |
| 1928 | 2609.03747 | 2026-09 | Closing the Semantic-Edge Gap: Tiny Language Models for 6G Wireless Intelligence | distill | metadata |  |
| 1929 | 2609.04262 | 2026-09 | Low-Latency Spell Correction for Japanese Music Search Queries | byte | metadata |  |
| 1930 | 2609.04264 | 2026-09 | Spectral-Target Physical Latent Structuring for JEPA-Style World Models | fresh6 | metadata |  |
| 1931 | 2609.04336 | 2026-09 | MedProb: Probing Internal Representations of Vision-Language Models for Medical Question Answering | fresh6 | metadata |  |
| 1932 | 2609.04434 | 2026-09 | What Attention Recalls and Recurrence Controls in Hybrid Language Models | s2cited:2612.28608 | metadata |  |
| 1933 | 2609.04646 | 2026-09 | Importance-Aware Low-Rank Distillation of Diffusion Transformers | distill | metadata |  |
| 1934 | 2609.04778 | 2026-09 | Diffusion Language Models for Mobile Edge Agentic AI: Foundations, Applications, and Challenges | fresh6 | metadata |  |
| 1935 | 2609.04803 | 2026-09 | Hierarchical Possession-Aware Graph Pointer Network for Pass Receiver Selection | fresh6 | metadata |  |
| 1936 | 2609.04819 | 2026-09 | A Systematic Comparison of Multilingual Interpretability Methods Reveals Anisotropy-Driven Failures | fresh6 | metadata |  |
| 1937 | 2609.05097 | 2026-09 | NEAT-POCKET: Pocket-Conditioned Autoregressive 3D Molecular Generation with a Neighborhood-Guided Set Transfor | fresh6 | metadata |  |
| 1938 | 2609.05388 | 2026-09 | Think-Verify-Revise: Neuro-Symbolic Visual Reasoning with Vision-Language Models and Dynamic Logic Tensor Netw | fresh6 | metadata |  |
| 1939 | 2609.05782 | 2026-09 | Distilling Vision-Language Models for On-Device Fire Understanding | distill | metadata |  |
| 1940 | 2609.05801 | 2026-09 | Evidence-Aligned Local Composition of Discrete Experts for Sequence Restoration | byte | metadata |  |
| 1941 | 2609.06020 | 2026-09 | What Does Animal Re-Identification Learn? Linear Biological Concepts and Their Origins in Visual Representatio | fresh6 | metadata |  |
| 1942 | 2609.06041 | 2026-09 | SpecCoder: Specification-Aware Code Generation with Curriculum Dual-Task Reinforcement Learning | fresh6 | metadata |  |
| 1943 | 2609.06226 | 2026-09 | Scratchy: Visual-Scratchpad Multimodal Reasoning for Cryptographic Proof Generation in EasyCrypt | fresh6 | metadata |  |
| 1944 | 2609.06498 | 2026-09 | DFlow: Enabling Verifier Information Flow in Block Diffusion Speculative Decoding | fresh6 | metadata |  |
| 1945 | 2609.06663 | 2026-09 | ECOKV: Geometry-Aware KV Cache Eviction via Complementary Diversity Metrics | fresh6 | metadata |  |
| 1946 | 2609.06974 | 2026-09 | Train Overcomplete, Deploy Compact: Scaling Recovery Capacity for Structured LLM Pruning | distill | metadata |  |
| 1947 | 2609.07002 | 2026-09 | WM-Craftnet: World Synesthesia Model for Generalizable and Robust Dexterous In-Hand Manipulation | fresh6 | metadata |  |
| 1948 | 2609.07111 | 2026-09 | From LLM-Generated Specifications to Learned Quadruped Locomotion | fresh6 | metadata |  |
| 1949 | 2609.07286 | 2026-09 | TAD: Token-Adaptive Contrastive Decoding with Confidence-Guided Gating for Hallucination Mitigation in Large A | fresh6 | metadata |  |
| 1950 | 2609.07306 | 2026-09 | RouteRelay: Event-Triggered Cross-Layer Route Reuse for Efficient Dynamic Sparse Attention | fresh6 | metadata |  |
| 1951 | 2609.07688 | 2026-09 | Silent Metronome: Rhythmic Grounding for Live Music Accompaniment | fresh6 | metadata |  |
| 1952 | 2609.08391 | 2026-09 | From Coordinates to Candidate Regions: Temporal Change Localization via Region Selection in Remote Sensing Mul | fresh6 | metadata |  |
| 1953 | 2609.08394 | 2026-09 | Windows Malware Detector as a Compound AI System: Trade-Offs in Accuracy, Efficiency, and Adversarial Robustne | fresh6 | metadata |  |
| 1954 | 2609.08661 | 2026-09 | Partial Superimposed Pilot-Aided Sparse Vector Transmission for High-Mobility URLLC | fresh6 | metadata |  |
| 1955 | 2609.08709 | 2026-09 | Chimaera: A Mixture-of-Graph-Experts Architecture for Cross-Task and Cross-Dataset Graph Learning | fresh6 | metadata |  |
| 1956 | 2609.09124 | 2026-09 | Canonical Color as a Lens into Concept Decodability in Vision Encoders and VLMs | fresh6 | metadata |  |
| 1957 | 2609.09283 | 2026-09 | Gravitational quantum friction and the information-loss problem | fresh6 | metadata |  |
| 1958 | 2609.09662 | 2026-09 | PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling | fresh6 | metadata |  |
| 1959 | 2609.09691 | 2026-09 | Looped GPT-BERT: Trading Parameters for Computation in Small Language Modeling | fresh6 | metadata |  |
| 1960 | 2609.09748 | 2026-09 | Epoch: Compiling Diffusion Blocks for Sparse MoE Serving | fresh6 | metadata |  |
| 1961 | 2609.09902 | 2026-09 | Contrastive Projection: Reading Transformer Internals by Differencing Logit Lenses | fresh6 | metadata |  |
| 1962 | 2609.09934 | 2026-09 | Collision-Free Schedule Acquisition through Slotted ALOHA: Scaling Laws and Fluctuations | small | metadata |  |
| 1963 | 2609.09974 | 2026-09 | Towards Stress-Aware Sentence-Level Filipino G2P With Weakly-Supervised ByT5 Fine-Tuning | byte | metadata |  |
| 1964 | 2609.10321 | 2026-09 | On-Policy Distillation for Vision-Language Model Adaptation, an Effective Paradigm on Low-Quality Multimodal D | distill | metadata |  |
| 1965 | 2609.10322 | 2026-09 | Geometry Without Coordinates: LiDAR Diffusion as a 3D Feature Bridge | fresh6 | metadata |  |
| 1966 | 2609.11231 | 2026-09 | A Voice-Interactive Multi-Agent System for Smart Operating Rooms: Architecture Design and Key Technologies | byte,fresh6 | metadata |  |
| 1967 | 2609.11253 | 2026-09 | MUtE: A Dual Framework for Concept Erasure and Counterfactual Interventions | fresh6 | metadata |  |
| 1968 | 2609.11260 | 2026-09 | Preference Optimization with LALM Feedback for Continuous Autoregressive Non-Verbal Vocalization Generation | fresh6 | metadata |  |
| 1969 | 2609.11310 | 2026-09 | Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Lan | fresh6 | metadata |  |
| 1970 | 2609.11315 | 2026-09 | Routing by Reasoning Need: Trajectory-Aware Decoding Control for Diffusion Vision-Language Models | fresh6 | metadata |  |
| 1971 | 2609.11431 | 2026-09 | LLMs as Post-hoc Auditors of Physiological Plausibility in Symbolic Regression: A Clinician-Evaluated Case Stu | fresh6 | metadata |  |
| 1972 | 2609.11475 | 2026-09 | IPv6 Hitlist Service: Lessons Learned From 10 Years of Operation | fresh6 | metadata |  |
| 1973 | 2609.11486 | 2026-09 | FreeFlow: A Bias-free Hierarchical Transformer for Optical Flow Estimation | fresh6 | metadata |  |
| 1974 | 2609.11799 | 2026-09 | SpecGuard: Inference-Time Backdoor Detection For Free | fresh6 | metadata |  |
| 1975 | 2609.11804 | 2026-09 | Logit Refiner: Improving Visual Autoregressive Models via Intra-Scale Dependency Modeling | fresh6 | metadata |  |
| 1976 | 2609.11998 | 2026-09 | Fixed State, Long Reach: What a Constant-Size Cache Buys Block Diffusion at Scale | fresh6 | metadata |  |
| 1977 | 2609.12303 | 2026-09 | Breaking the Token Ceiling: Distilling Smaller, Stronger Byte Models | byte | metadata |  |
| 1978 | 2609.12728 | 2026-09 | X-Pred MeanFlow for Streaming Token-to-Mel Speech Decoding | fresh6 | metadata |  |
| 1979 | 2609.12913 | 2026-09 | Parameter-Efficient Retrievers for Polish and European Languages | distill | metadata |  |
| 1980 | 2609.13053 | 2026-09 | Dynin-Robotics: Omnimodal Unified Diffusion Vision-Language-Action Model | fresh6 | metadata |  |
| 1981 | 2609.13287 | 2026-09 | LLaDA-UI: Bringing Block-wise Diffusion to Vision-Language GUI Agents | fresh6 | metadata |  |
| 1982 | 2609.13449 | 2026-09 | MORTIS: Quadrature-compatible cofactor gauges and optimal material margins in finite elasticity | fresh6 | metadata |  |
| 1983 | 2609.13470 | 2026-09 | OrchSLM: Probing the Dynamics of Small Language Model Orchestration | fresh6 | metadata |  |
| 1984 | 2609.13478 | 2026-09 | BadEngram: Backdoor Attack on Gated Memory Components in LLMs | s2cited:2612.13575 | metadata |  |
| 1985 | 2609.13580 | 2026-09 | FLoKD: Adaptive Knowledge Distillation for Federated Low-Rank LLM over Wireless Networks | distill | metadata |  |
| 1986 | 2609.14643 | 2026-09 | BigMoMo: Efficient Inference of Large-Scale MoE with Speculative Decoding on Mobile Devices | fresh6 | metadata |  |
| 1987 | 2609.14717 | 2026-09 | Carryover Drafting: Recycling Rejected States for Speculative Decoding | fresh6 | metadata |  |
| 1988 | 2609.14967 | 2026-09 | A Corpus-Aligned Uthmani-to-Standard Quranic Word Mapping and a Deterministic Recitation Validator | byte | metadata |  |
| 1989 | 2609.15070 | 2026-09 | DA-DLM: Explicitly Modeling Token Dependencies in Diffusion Language Models | fresh6 | metadata |  |
| 1990 | 2609.15126 | 2026-09 | MoME: Mixture-of-Memory Embeddings for Context-Aware Sparse Lookup | s2cited:2612.13575 | metadata |  |
| 1991 | 2609.15256 | 2026-09 | Thinking in Tokens, Talking in Bits: A Practical Interface for Token Communication | fresh6 | metadata |  |
| 1992 | 2609.15545 | 2026-09 | The Token Before the Value Is the Key | s2cited:2612.28608 | metadata |  |
| 1993 | 2609.15611 | 2026-09 | Multi-View Molecular Representation Learning with Hierarchical Graphs and Contextualized Fingerprints | fresh6 | metadata |  |
| 1994 | 2609.16450 | 2026-09 | Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling | fresh6 | metadata |  |
| 1995 | 2609.16485 | 2026-09 | Certified Inference and Training for Deep Equilibrium Networks: A Continuation Framework with Polynomial Compl | arch | metadata |  |
| 1996 | 2609.16486 | 2026-09 | VPRef: A Cross-Domain Benchmark for Referring Remote Sensing Image Segmentation | fresh6 | metadata |  |
| 1997 | 2609.16498 | 2026-09 | Geospatial Metadata Improves Discoverability by Connecting Datasets Across Scientific Disciplines | fresh6 | metadata |  |
| 1998 | 2609.16514 | 2026-09 | The Evolving Bottleneck in Speech Generation: Interface Co-design and Staged Alignment from CosyVoice to Qwen- | fresh6 | metadata |  |
| 1999 | 2609.16637 | 2026-09 | Can Knowledge Transfer Parameters Be Learned? LePoKet for Efficient Robotic Vision | fresh6 | metadata |  |
| 2000 | 2609.16646 | 2026-09 | What Do Hallucinations Reveal About Multimodal Reasoning? Diagnosing Visual Grounding Failures via Contrastive | fresh6 | metadata |  |
| 2001 | 2609.16660 | 2026-09 | Rewarding Reasoning, Not Answers: Fixing and Bounding Test-Time Reinforcement Learning on Medical QA | fresh6 | metadata |  |
| 2002 | 2609.17184 | 2026-09 | LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers | s2cited:2612.11533 | metadata |  |
| 2003 | 2609.17241 | 2026-09 | ECHO: Early-layer Collaborative Hierarchical Orchestration with Bonus Logits in Speculative Decoding | fresh6 | metadata |  |
| 2004 | 2609.17410 | 2026-09 | Uncountably many local isomorphism types of compactly generated simple groups | fresh6 | metadata |  |
| 2005 | 2609.17515 | 2026-09 | What Breaks Under Pruning in Smart Homes, and When? Evaluating LLM Degradation Across Architectures and Task C | fresh6 | metadata |  |
| 2006 | 2609.17691 | 2026-09 | Accelerating Diffusion Sampling via Speculative Draft Trees | fresh6 | metadata |  |
| 2007 | 2609.17863 | 2026-09 | The Inference Engineering Pareto Atlas: Which Optimizations Dominate the Cost, Quality, and Latency Frontier? | fresh6 | metadata |  |
| 2008 | 2609.17943 | 2026-09 | ASPIRE: Asynchronous Batched Self-Speculative Decoding for Long-Context LLM Inference | fresh6 | metadata |  |
| 2009 | 2609.18080 | 2026-09 | Decodability is Not Causality: Dissociating Probe Readouts from Behavioral Drivers via SAE Decomposition | fresh6 | metadata |  |
| 2010 | 2609.18170 | 2026-09 | Two-Parameter Family of Nonlinear Dirac Equations With Scalar-Scalar plus Vector-Vector Interactions | fresh6 | metadata |  |
| 2011 | 2609.18245 | 2026-09 | A3P5 NEMESIS Integrated Rover Design for Environmental Reconnaissance and Robotic Sampling with Reproducible M | fresh6 | metadata |  |
| 2012 | 2609.18248 | 2026-09 | Quanta: A Self-Contained Python Library for Hybrid Retrieval over Quantised Embeddings, Lexical Indexes, and K | fresh6 | metadata |  |
| 2013 | 2609.18304 | 2026-09 | Rollback the World, Keep the Reflection: Rollback-Induced Reflection for Long-Horizon LLM Agents | distill | metadata |  |
| 2014 | 2609.18516 | 2026-09 | Align, Integrate, and Fire: Efficient Token-Level Alignment for Zero-Shot SpeechLLMs | distill | metadata |  |
| 2015 | 2609.18672 | 2026-09 | Selection Is Retrieval, Abstention Is Not: On-Device Tool Routing over 70 Korean-English Actions | fresh6 | metadata |  |
| 2016 | 2609.18739 | 2026-09 | A Scalable Framework for Automated NER Annotation Correction in Low-Resource Languages | fresh6 | metadata |  |
| 2017 | 2609.19242 | 2026-09 | Block Parallelism For Efficient Distributed Long-Context Diffusion Language Model Training | fresh6 | metadata |  |
| 2018 | 2609.19507 | 2026-09 | Wake interactions drive synchronized vortex merging in a hovering quadcopter | fresh6 | metadata |  |
| 2019 | 2609.19622 | 2026-09 | Geometric Gain Graph: Zero-Token Graph Construction for Multi-Hop RAG | byte | metadata |  |
| 2020 | 2609.19659 | 2026-09 | EmbodiedMind: Adaptive Data Curation and Prefix-Tree Reinforcement Learning for Efficient Embodied Intelligenc | fresh6 | metadata |  |
| 2021 | 2609.19787 | 2026-09 | Dense Feature Representation over Sequence Modeling: A Solution to the KDD Cup 2026 UniRec Challenge | fresh6 | metadata |  |
| 2022 | 2609.19812 | 2026-09 | Absence is Presence: Understanding Visual Scene Negative Events Under Safety Cognitive Constraint | fresh6 | metadata |  |
| 2023 | 2609.19969 | 2026-09 | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression | s2cited:2612.13575 | metadata |  |
| 2024 | 2609.20004 | 2026-09 | EPIG-Tree: Compute-Optimal Branching for Gradient-Efficient Reinforcement Learning | fresh6 | metadata |  |
| 2025 | 2609.20078 | 2026-09 | FlipToSee: A Probabilistic Stable Placement Prior for Active Visual Exploration via Regrasping | fresh6 | metadata |  |
| 2026 | 2609.20129 | 2026-09 | Local Sparsity Enables Unsupervised LLM Safety Detection | fresh6 | metadata |  |
| 2027 | 2609.20186 | 2026-09 | To Copy or Not to Copy: Controlling Speculative Decoding via Intrinsic Model Signals | fresh6 | metadata |  |
| 2028 | 2609.20904 | 2026-09 | Bio-MF: Low-Latency and High-Fidelity EEG-to-fNIRS Cross-Modal Generation for Hybrid Motor-Imagery Brain--Comp | fresh6 | metadata |  |
| 2029 | 2609.21341 | 2026-09 | What Stops a Small Language Model From Driving a Database Agent | fresh6 | metadata |  |
| 2030 | 2609.21638 | 2026-09 | Detectability limits of scaling laws | small | metadata |  |
| 2031 | 2609.21827 | 2026-09 | RheoSampling: Resolving the One-Hot Dilemma in Stochastic Dynamic-Tree Speculative Decoding | fresh6 | metadata |  |
| 2032 | 2609.22219 | 2026-09 | Knowing, and Saying It Only When Asked: LLM Endognostics and the Schizognosis of Minerva-7B | fresh6 | metadata |  |
| 2033 | 2609.22327 | 2026-09 | Visual Graph Reasoning via Knowledge Compilation | fresh6 | metadata |  |
| 2034 | 2609.22463 | 2026-09 | Toward Personalized Sleep Guidance from Wearable Data Using Language Models | fresh6 | metadata |  |
| 2035 | 2609.22471 | 2026-09 | Efficient Mixture-of-Experts with Speculative Decoding via Expert Coactivation | fresh6 | metadata |  |
| 2036 | 2609.22519 | 2026-09 | The Choreographic Genome: Amplifying the Silent Structure of Text into Dance | byte | metadata |  |
| 2037 | 2609.22988 | 2026-09 | Rethinking Pivot Programming Languages in Code Language Models | fresh6 | metadata |  |
| 2038 | 2609.23033 | 2026-09 | WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models | s2cited:2612.11533 | metadata |  |
| 2039 | 2609.23307 | 2026-09 | Semantic Candidate-Job Matching: A Comparative Evaluation of Dense Embedding Models in Hybrid Retrieval | fresh6 | metadata |  |
| 2040 | 2609.23449 | 2026-09 | PSD: Pseudo Self-Distillation of Memory Representation Capabilities for LLM Agents | fresh6 | metadata |  |
| 2041 | 2609.23539 | 2026-09 | SemDHT: Certified Semantic Discovery for Peer-to-Peer Agent Networks over Exact-Key DHTs | fresh6 | metadata |  |
| 2042 | 2609.23582 | 2026-09 | ARID: A Deployable Edge AI System for Structured Information Extraction from Industrial Maintenance Work Order | fresh6 | metadata |  |
| 2043 | 2609.23601 | 2026-09 | PREM: Prefix-Steered Recurrent Memory for Long-Video Understanding | byte | metadata |  |
| 2044 | 2609.23900 | 2026-09 | LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models | fresh6 | metadata |  |
| 2045 | 2609.23959 | 2026-09 | Open-Jev Judgments on CallScreenBench: Calibrated One-Pass Scam Screening with a Small Language Model | fresh6 | metadata |  |
| 2046 | 2609.24042 | 2026-09 | Q-DEQ: Discrete Solving and Quantization for Deep Equilibrium Models in Time Series Forecasting under Edge Dep | arch | metadata |  |
| 2047 | 2609.24177 | 2026-09 | Efficient LLM Distillation for Bangladesh Legal Context: A Smartphone-Compatible Retrieval-Augmented Generatio | distill | metadata |  |
| 2048 | 2609.24196 | 2026-09 | LoopCD: Loop-wise Contrastive Decoding for Improving Reasoning in Looped Language Models | fresh6 | metadata |  |
| 2049 | 2609.24197 | 2026-09 | H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache | fresh6 | metadata |  |
| 2050 | 2609.24346 | 2026-09 | LADDER: Graph-Guided Diffusion Language Models for Efficient Multi-Hop Reasoning | fresh6 | metadata |  |
| 2051 | 2609.24422 | 2026-09 | Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models | fresh6 | metadata |  |
| 2052 | 2609.24452 | 2026-09 | Do LiDAR Language Models Really Understand Spatio-temporal Relationships? | fresh6 | metadata |  |
| 2053 | 2609.24847 | 2026-09 | SPECTRA: Adaptive Execution of Speculative Decoding on a Runtime-Reconfigurable Tiled Architecture | fresh6 | metadata |  |
| 2054 | 2609.25081 | 2026-09 | ufakzeka-1: Building and Evaluating a 151M-Parameter Turkish Language Model from Scratch | byte,fresh6 | metadata |  |
| 2055 | 2609.25334 | 2026-09 | MT-ProtBERT: Multi-task Learning ProtBERT for Intrinsically Disordered Proteins Classification with Scarce Dat | fresh6 | metadata |  |
| 2056 | 2609.25379 | 2026-09 | Narrowband Voice Communication Using Streaming Neural Compression | fresh6 | metadata |  |
| 2057 | 2609.25570 | 2026-09 | Recovering Agentic Sovereignty: Mitigating the Consensus Paradox via Contrastive Epistemic Decoding | fresh6 | metadata |  |
| 2058 | 2609.25624 | 2026-09 | Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures | fresh6 | metadata |  |
| 2059 | 2609.25643 | 2026-09 | Ladders of Thought: A Self-Evolving Curriculum of Progressively Simplified Reasoning Traces | distill | metadata |  |
| 2060 | 2609.25707 | 2026-09 | Interactive TTS: Dynamic Speaking Style Adaptation for Expressive Speech Synthesis | fresh6 | metadata |  |
| 2061 | 2609.26638 | 2026-09 | Diffusion Drafts, AR Verifies: Accelerating Document OCR with Self-Speculative Decoding | fresh6 | metadata |  |
| 2062 | 2609.26796 | 2026-09 | Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs | fresh6 | metadata |  |
| 2063 | 2609.26893 | 2026-09 | ACTS: A multi-tier benchmark evaluating LLM cipher identification under controlled blind conditions | byte | metadata |  |
| 2064 | 2609.27233 | 2026-09 | Distilling Sequential Computation in Transformer Language Models | fresh6 | metadata |  |
| 2065 | 2609.27359 | 2026-09 | Automated Extraction of Records of Processing Activities (RoPA) Using Hybrid RAG and Locally Deployed Large La | fresh6 | metadata |  |
| 2066 | 2609.27385 | 2026-09 | Forecast Workflow Bench: Evaluating Language-Model Decisions with Budgeted Forecast Tools | fresh6 | metadata |  |
| 2067 | 2609.27406 | 2026-09 | Only Pay What You Must Spend: On-Demand Privacy Budget Payment for Differentially Private RAG | fresh6 | metadata |  |
| 2068 | 2609.27517 | 2026-09 | Not What You Meant: Can LLMs Follow a Specified Negation Semantics? | fresh6 | metadata |  |
| 2069 | 2609.28117 | 2026-09 | Scaling Attention Head Analysis via Gradient-Based Attribution in Context-Aware Machine Translation | fresh6 | metadata |  |
| 2070 | 2609.28399 | 2026-09 | Memory Attention | s2cited:2612.13575 | metadata |  |
| 2071 | 2609.28416 | 2026-09 | Agent-Editing World Model: Rethinking World Modeling for LLM Agents | fresh6 | metadata |  |
| 2072 | 2609.28575 | 2026-09 | TWIST: A Proposed Benchmark for Intervention Quality in Conversational Memory, with a Human-Validated Draft-Al | fresh6 | metadata |  |
| 2073 | 2609.29041 | 2026-09 | From Scattered Gaussians to Structured Maps: Efficient Gaussian Splatting Coding via Dual-phase Morton Sorting | fresh6 | metadata |  |
| 2074 | 2609.29060 | 2026-09 | Transformers as Cross-Task Learners: Shared Structure Drives Sample Efficiency in In-Context Learning | mech | metadata |  |
| 2075 | 2609.29287 | 2026-09 | AEGIS: Audio Endogenous Guarding via Internal Signals Against Large Audio-Language Model Jailbreaks | fresh6 | metadata |  |
| 2076 | 2609.29394 | 2026-09 | RACaP: Agentic Reasoning, Acting, and Coding as Policies for Evolvable Robot Learning | fresh6 | metadata |  |
| 2077 | 2609.29812 | 2026-09 | FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates | s2cited:2612.11533 | metadata |  |
| 2078 | 2609.30121 | 2026-09 | What, When, and How: Audio Description as Constrained Global Optimization | fresh6 | metadata |  |
| 2079 | 2609.30264 | 2026-09 | AD-WM: Action-Discriminative World Models for Counterfactual Model Predictive Control | fresh6 | metadata |  |
| 2080 | 2609.30342 | 2026-09 | Low-Rank Friction for Memory-Efficient Transformer Pretraining | fresh6 | metadata |  |
| 2081 | 2609.30836 | 2026-09 | PTC-Decoder: Towards Intelligent SLMs on Offline Resource-Constrained Edge Devices | fresh6 | metadata |  |
| 2082 | 2609.30996 | 2026-09 | The Linear Representation Hypothesis for Vision-Language-Action Models | fresh6 | metadata |  |
| 2083 | 2609.31003 | 2026-09 | Weaponizing Ground Truth: Data Poisoning Attacks by Exploiting Boundary Misalignment Between Antivirus Softwar | byte | metadata |  |
| 2084 | 2609.31009 | 2026-09 | G$^2$PTQ: Improving LLM Post-Training Quantization with Generalized Gradient Compensation | fresh6 | metadata |  |
| 2085 | 2609.31012 | 2026-09 | Breaking the Black Box: Byte-Level Boundary Inference of Real-World Antivirus Systems | byte | metadata |  |
| 2086 | 2609.31038 | 2026-09 | Aurora-X: Built for Extreme Time Series Forecasting | fresh6 | metadata |  |
| 2087 | 2609.31081 | 2026-09 | Set Transformer inference of the neutron star equation of state from stellar observations | fresh6 | metadata |  |
| 2088 | 2609.31224 | 2026-09 | Acoustic-to-Text KV Compression for Full-Duplex Speech Models | distill | metadata |  |
| 2089 | 2609.31397 | 2026-09 | Intent2Tc: Automated Intent-to-Traffic Control Translation with Language Models | fresh6 | metadata |  |
| 2090 | 2609.31458 | 2026-09 | Nonparametric In-Context Learning under Growing Geometric Complexity: Minimax Optimality and Local Geometry-Ad | mech | metadata |  |
| 2091 | 2609.31540 | 2026-09 | Can You Check That? The Checkability Boundary for Local LLM Network Automation | fresh6 | metadata |  |
| 2092 | 2609.31788 | 2026-09 | SelfCue: Making a 3D CT Report Generator Say What It Already Knows | fresh6 | metadata |  |
| 2093 | 2609.31895 | 2026-09 | The Young-E(3) Tensor Product Decomposition for Rotation and Permutation Equivariant Cluster Expansions | fresh6 | metadata |  |
| 2094 | 2609.32049 | 2026-09 | EngramRAG: Dynamic Usage-Weighted Topology and Synaptic Consolidation for Multi-Hop Agentic Memory | fresh6 | metadata |  |
| 2095 | 2609.32060 | 2026-09 | Depth Laws for the Precision Floor of Trained Neural Networks: Amplification, Residual Scaling, and a Quantiza | fresh6 | metadata |  |
| 2096 | 2609.32123 | 2026-09 | READ-Bench: Benchmarking Historical Instance Retrieval for Time-Series Diagnosis | fresh6 | metadata |  |
| 2097 | 2609.32168 | 2026-09 | A Priority-Aware Dual-Channel Feature Fusion Method for Urban Rail Service Traffic Classification | byte | metadata |  |
| 2098 | 2609.32269 | 2026-09 | Before Answering: Evidence Sufficiency under Size-Matched Memory Construction | fresh6 | metadata |  |
| 2099 | 2609.32445 | 2026-09 | Masking Frequent Tokens Sharpens Direct Preference Optimization | fresh6 | metadata |  |
| 2100 | 2609.32484 | 2026-09 | Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling | fresh6 | metadata |  |
| 2101 | 2609.32529 | 2026-09 | SetOPD: From Few Visual Exemplars to Multimodal Candidate Sets for Remote-Sensing Open-Prompt Detection | fresh6 | metadata |  |
| 2102 | 2609.32617 | 2026-09 | The Alignment Paradox: How Post-Training Amplifies Confident Hallucinations in Language Models | fresh6 | metadata |  |
| 2103 | 2609.32681 | 2026-09 | RCVLA: 4D Radar-Grounded Semantic Reasoning and Trajectory Arbitration for Autonomous Driving | fresh6 | metadata |  |
| 2104 | 2609.32757 | 2026-09 | Readout is not Recovery: Dissociating Coordinate Emission from Visual-Corruption Repair in Vision-Language Mod | fresh6 | metadata |  |
| 2105 | 2609.32792 | 2026-09 | Understanding and Exploiting Anisotropy in Post-Training | fresh6 | metadata |  |
| 2106 | 2609.32809 | 2026-09 | Overwhelmed by Choice: Studying LLM Decision Making at Scale | fresh6 | metadata |  |
| 2107 | 2609.32833 | 2026-09 | Permutation-Equivariant Flow Matching for Alignment-Free Neural Weight Generation | fresh6 | metadata |  |
| 2108 | 2609.32898 | 2026-09 | When Less Compute Is More: Adaptive Early Exit Improves Pretrained Outlier Detection | fresh6 | metadata |  |
| 2109 | 2609.32900 | 2026-09 | Constraints Are Graphs, Not Chains: Exact Decoding for Diffusion Language Models | fresh6 | metadata |  |
| 2110 | 2609.32942 | 2026-09 | The Key Handoff: Retrieval in Hybrid Language Models | s2cited:2612.28608 | metadata |  |
| 2111 | 2609.32980 | 2026-09 | Feasible Flow Matching for Graph Reconstruction via Within-Sampling Primal-Dual Guidance | fresh6 | metadata |  |
| 2112 | 2609.33093 | 2026-09 | How Linear Attention Remembers | s2cited:2612.28608 | metadata |  |
| 2113 | 2609.33306 | 2026-09 | LoopTrack: A Simple Baseline for Parameter-Efficient Transformer Tracking | fresh6 | metadata |  |
| 2114 | 2609.33385 | 2026-09 | OLED-MoE: Accelerating MoE-Based dLLM Inference via Inter-Iteration Locality-Aware Expert Offloading | fresh6 | metadata |  |
| 2115 | 2609.33395 | 2026-09 | Preserving Morphemes: Morphology-Guided Pre-Tokenization for Nepali | byte,fresh6 | metadata |  |
| 2116 | 2609.33450 | 2026-09 | Native Association: Confidence-Aware Human Perception in the Wild with a Foundation VLM | fresh6 | metadata |  |
| 2117 | 2609.33601 | 2026-09 | JustQuant: You Don't Need Smoothing, SVD, or Rotation for 4-Bit Activation Quantization | distill | metadata |  |
| 2118 | 2609.33652 | 2026-09 | Tsubame: Tree Replay for Diffusion-Based Speculative Decoding | fresh6 | metadata |  |
| 2119 | 2609.33720 | 2026-09 | From Granular Revision Operations to Meaningful Revision Units: Evaluating LLMs for Revision Boundary Detectio | fresh6 | metadata |  |
| 2120 | 2609.33727 | 2026-09 | A Statistical Perspective on Knowledge Distillation: Foundations, Classical Methods, and Large Language Model  | distill | metadata |  |
| 2121 | 2609.33791 | 2026-09 | Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models? | distill | metadata |  |
| 2122 | 2609.33887 | 2026-09 | Faster Block-Diffusion Serving with Distribution-Free Risk Guarantees | fresh6 | metadata |  |
| 2123 | 2609.33947 | 2026-09 | Simple Diffusion Language Models Are More Effective Few-Step Generators Than Reported | fresh6 | metadata |  |
| 2124 | 2609.34079 | 2026-09 | GenoMorph: Pathway-Grounded Genomic Disease Reasoning via Adaptive Latent Computation | fresh6 | metadata |  |
| 2125 | 2609.34082 | 2026-09 | K-OPSD: Verifiable On-Policy Self-Distillation for Post-Training Vision-Language Models on AEC Drawings | fresh6 | metadata |  |
| 2126 | 2609.34253 | 2026-09 | DreamingGoose: Staged Distillation from Autoregressive Transformers to Bidirectional Recurrent Diffusion Langu | fresh6 | metadata |  |
| 2127 | 2609.34388 | 2026-09 | Reciprocal Guidance: Orchestrating Draft and Verify Budgets for Advancing the Diffusion-AR Self-Speculation Fr | fresh6 | metadata |  |
| 2128 | 2609.34408 | 2026-09 | Distilling Visual Reasoning into Text Space | distill | metadata |  |
| 2129 | 2609.34539 | 2026-09 | TSGate: Timestep-Aware Gated Attention for Diffusion Transformers | arch | metadata |  |
| 2130 | 2609.34571 | 2026-09 | PersonaManifold: Revealing and Exploiting Curved Geometry in LLM Persona Representations | fresh6 | metadata |  |
| 2131 | 2609.34729 | 2026-09 | Edge-Level Automorphism in GNNs: A Quantitative Framework and Effective Designs For Link Prediction | fresh6 | metadata |  |
| 2132 | 2609.34776 | 2026-09 | Page-Aware Retrieval-Augmented Generation for EvalLLM 2026: A Five-Variant Study on French PDFs | fresh6 | metadata |  |
| 2133 | 2609.35188 | 2026-09 | Beneath the Tokens: A Performance Engineering Study of Multi-Token Prediction in GPU-Accelerated LLM Inference | fresh6 | metadata |  |
| 2134 | 2609.35274 | 2026-09 | Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria | fresh6 | metadata |  |
| 2135 | 2609.35362 | 2026-09 | d-OPD: Future-Aware On-Policy Distillation for Block Diffusion Language Models | fresh6 | metadata |  |
| 2136 | 2609.35425 | 2026-09 | Semantic Prefix Oracles for LLM Decoding: Contracts and Differential Validation | fresh6 | metadata |  |
| 2137 | 2609.35457 | 2026-09 | How Far Are We from Removing the Visual Encoder? Scaling Laws for Encoder-Free Multimodal Pretraining | small,fresh6 | metadata |  |
| 2138 | 2609.35459 | 2026-09 | Compressed LLM Reprogramming for Vision-Aided Beam Prediction in Vehicular Networks | distill | metadata |  |
| 2139 | 2609.35486 | 2026-09 | Who Is Left of Whom? Tracing Spatial Evidence and Role Binding in Relative-Position Reasoning | fresh6 | metadata |  |
| 2140 | 2609.35502 | 2026-09 | Structured Latent Modeling for Supervised Multimodal Information Decomposition | fresh6 | metadata |  |
| 2141 | 2609.35514 | 2026-09 | One Proposal for Every Margin: Zero-Shot Amortized Sequential Importance Sampling for Binary Matrices | fresh6 | metadata |  |
| 2142 | 2609.35553 | 2026-09 | Simplex Diffusion Models | fresh6 | metadata |  |
| 2143 | 2609.35578 | 2026-09 | FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models | s2cited:2612.13575 | metadata |  |
| 2144 | 2609.35599 | 2026-09 | Signatures of semantic search in the activations of large language models | fresh6 | metadata |  |
| 2145 | 2609.35694 | 2026-09 | Reasoning with Continuous Latent Diffusion | fresh6 | metadata |  |
| 2146 | 2609.35719 | 2026-09 | AI Agent Swarms as Researchers: Progress, Challenges, and Open Questions | fresh6 | metadata |  |
| 2147 | 2609.35793 | 2026-09 | Learning from the Gap Between Pass@K and Pass@1 | fresh6 | metadata |  |
| 2148 | 2609.35932 | 2026-09 | Same Bytes, Different Authority: Reserved-Token Representations in Chat-Template Prompt Injection | byte | metadata |  |
| 2149 | 2609.35970 | 2026-09 | Causal and Interpretable Structures in LLM Compositional Tasks | fresh6 | metadata |  |
| 2150 | 2609.36357 | 2026-09 | HyperZip: Efficient Data Compression through Personalized Diffusion LLMs with Hypernetworks | fresh6 | metadata |  |
| 2151 | 2609.36371 | 2026-09 | LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents | byte | metadata |  |
| 2152 | 2609.36590 | 2026-09 | SEED: Self-Speculative Decoding via Implicit Encoder-Decoder | fresh6 | metadata |  |
| 2153 | 2609.36601 | 2026-09 | SAKI: Maximal-Coupling-Routed Teacher Supervision for On-Policy Distillation | fresh6 | metadata |  |
| 2154 | 2609.36630 | 2026-09 | A Comprehensive Survey of Agent Distillation across Models, Artifacts, and Harnesses | distill | metadata |  |
| 2155 | 2609.36695 | 2026-09 | Know Thyself, Teach Thyself: Internal Information Flow for Selective Self-Distillation | distill | metadata |  |
| 2156 | 2609.36734 | 2026-09 | Distilling What Matters: Confidence-Aware Selective Distillation for Large Language Models | distill | metadata |  |
| 2157 | 2609.36860 | 2026-09 | IronLLM: Forging Compact Edge-Native Language Models for Real-Time Embodied Intelligence | fresh6 | metadata |  |
| 2158 | 2609.36867 | 2026-09 | State Trace Rationale As Auxiliary Task in Reinforcement Learning | fresh6 | metadata |  |
| 2159 | 2609.36938 | 2026-09 | Efficient Agentic LLM Serving over SSD-based Sparse KV Storage | s2cited:2612.15197 | metadata |  |
| 2160 | 2609.36941 | 2026-09 | Practical Secrets Extraction against Black-box LLMs | distill | metadata |  |
| 2161 | 2609.36945 | 2026-09 | Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of  | fresh6 | metadata |  |
| 2162 | 2609.37029 | 2026-09 | LongSpark: Efficient speculative decoding with a fixed-cost parallel drafter | fresh6 | metadata |  |
| 2163 | 2609.37158 | 2026-09 | GLASS: Global Latent Aggregation with Slot-based Set Decoding for Scalable All-Atom Crystal Generation | fresh6 | metadata |  |
| 2164 | 2609.37263 | 2026-09 | Beyond Attention Imbalance: Mitigating Hallucinations via Spectral Surgery | fresh6 | metadata |  |
| 2165 | 2609.37532 | 2026-09 | DScale: Scaling Block-Diffusion Speculative Decoding with Adaptive Verification | fresh6 | metadata |  |
| 2166 | 2609.37538 | 2026-09 | AVSG: Accelerated Vectorized Sparse Gather for Efficient KV Cache Offload in Sparse-Attention LLM Serving | fresh6 | metadata |  |
| 2167 | 2609.37574 | 2026-09 | MERGE: Multi-LLM Ensemble for Retrieval via Generative Enrichment | fresh6 | metadata |  |
| 2168 | 2609.37659 | 2026-09 | Are In-Context Images Worth 10 Dimensions? | fresh6 | metadata |  |
| 2169 | 2609.37842 | 2026-09 | Scaling Influence Functions in LLMs through Eigenbasis-Corrected One-Bit Gradient Projection | fresh6 | metadata |  |
| 2170 | 2609.37887 | 2026-09 | Behavioral Capacity Certificates for Quantized Language Models | fresh6 | metadata |  |
| 2171 | 2609.37974 | 2026-09 | On Trajectory-Aware Training for Masked Diffusion Language Models | fresh6 | metadata |  |
| 2172 | 2609.38261 | 2026-09 | NinaXander: Feasibility and Limits of Composing Frozen Language Models Across Architecture Families via a Shar | fresh6 | metadata |  |
| 2173 | 2609.38473 | 2026-09 | Re-ranking and Late Interaction Drive Retrieval Quality: A Controlled Comparison of RAG Strategies for Scienti | fresh6 | metadata |  |
| 2174 | 2609.38523 | 2026-09 | MM-FinEval: A Multi-Task Multimodal Benchmark for Real-World Financial Forecasting | fresh6 | metadata |  |
| 2175 | 2609.38566 | 2026-09 | aRieL - Reinforcement Learning for the Ariel Space Telescope Scheduling | fresh6 | metadata |  |
| 2176 | 2609.38668 | 2026-09 | Z-Sigil: A Public-Key Cryptosystem with Chained Selection over a Fiber Bundle of Module-Lattice Keys | byte | metadata |  |
| 2177 | 2609.38714 | 2026-09 | Hard-Region Supervision: #1 on the Waymo Open Dataset 2D Video Panoptic Segmentation Leaderboard | fresh6 | metadata |  |
| 2178 | 2609.38798 | 2026-09 | GraphCert: Bootstrap Agentic Graph Reasoning with Certified Evidence Rubrics | fresh6 | metadata |  |
| 2179 | 2609.39001 | 2026-09 | The Invisible Language Tax: Token Premiums of French and Regional Languages in 2026 LLM Tokenizers, and a Fren | byte | metadata |  |
| 2180 | 2609.39277 | 2026-09 | A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models | s2cited:2612.20448 | metadata |  |
| 2181 | 2609.39321 | 2026-09 | GRPO Training Dynamics for Small Language Models | fresh6 | metadata |  |
| 2182 | 2609.39346 | 2026-09 | Offline Guidance, Online Reasoning: Reusing LLM Feedback for Small Language Models | distill | metadata |  |
| 2183 | 2609.39552 | 2026-09 | Ghost in the Encoder: Decodable Artist Identity Representations in Lyrics-to-Song Generation | fresh6 | metadata |  |
| 2184 | 2609.39560 | 2026-09 | Self-Repulsive Sampling for Diffusion Language Models | fresh6 | metadata |  |
| 2185 | 2609.39600 | 2026-09 | GroundAnything: Reconciling Parallel Decoding with Precise Visual Grounding at Flash Speed | fresh6 | metadata |  |
| 2186 | 2609.39739 | 2026-09 | Stable Transformers for Graph Generation | fresh6 | metadata |  |
| 2187 | 2609.39869 | 2026-09 | GrammarRL: Effective Grammar-Constrained Decoding via Reinforcement Learning | fresh6 | metadata |  |
| 2188 | 2609.39920 | 2026-09 | MCD: Causal Distillation of Multimodal In-Context Learning in Large Vision-Language Models | distill | metadata |  |
| 2189 | 2609.39973 | 2026-09 | EWAM: Emergent Depth-Wise Specialization in a Unified Embodied Model -- From Semantic Understanding through Vi | fresh6 | metadata |  |
| 2190 | 2610.00196 | 2026-09 | GPEC: Efficient Pre-LLM Gaussian Process Embedding Correction for Cardiac Video Caption Generation | fresh6 | metadata |  |
| 2191 | 2610.00207 | 2026-09 | ShatterQuant: Breaking Uniform Precision with Block-Wise Mixed-Precision on a Systolic Transformer Hardware Ac | fresh6 | metadata |  |
| 2192 | 2610.00321 | 2026-09 | CAST: Cost-Aware Speculative Trees from One-Pass Block Drafters | fresh6 | metadata |  |
| 2193 | 2610.00656 | 2026-09 | Lingtai: What Concept Geometry Reveals--and Does Not Reveal--About LLM Inference | fresh6 | metadata |  |
| 2194 | 2610.10552 | 2026-09 | Freeze the Decoder, Heal the Encoder: Parameter-Efficient Adaptation for SVD-Based KV-Cache Compression | fresh6 | metadata |  |
| 2195 | 2611.28001 | 2026-09 | Social-Qwen: From Individual Nonverbal Cues and Emotion to Multiparty Social Dynamics Understanding with Instr | distill | metadata |  |
| 2196 | 2610.00888 | 2026-10 | Match the Distribution, Not the Compute: Post-Training Multi-Token Prediction Heads | fresh6 | metadata |  |
| 2197 | 2610.00894 | 2026-10 | Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models | fresh6 | metadata |  |
| 2198 | 2610.00997 | 2026-10 | Distilling Directional Verification | distill | metadata |  |
| 2199 | 2610.01064 | 2026-10 | JoinGR: Learning to Traverse Join Graphs for Table Retrieval | fresh6 | metadata |  |
| 2200 | 2610.01121 | 2026-10 | Cost Comparisons for Random and Deterministic Scans in Component-Wise Markov Chains | fresh6 | metadata |  |
| 2201 | 2610.01172 | 2026-10 | Learning Rate Transfer for Hybrid Transformer-SSM Architectures | fresh6 | metadata |  |
| 2202 | 2610.01296 | 2026-10 | ITC-MoE: Importance-guided Token-aware Compression for MoE Diffusion Language Models | fresh6 | metadata |  |
| 2203 | 2610.01324 | 2026-10 | Evaluating Biomedical Reranking for LLM-Based Question Answering over Longitudinal Clinical Notes | fresh6 | metadata |  |
| 2204 | 2610.01569 | 2026-10 | Managing Context and Communication in Distributed Agentic UAV Swarms | fresh6 | metadata |  |
| 2205 | 2610.01595 | 2026-10 | Before It Fades: Reinforcing Temporal Representations at Inference Time in VideoLLMs | fresh6 | metadata |  |
| 2206 | 2610.01634 | 2026-10 | Yo-ByT5: High-Fidelity Yorùbá Diacritic Restoration and Its Robustness to Quantization | byte | metadata |  |
| 2207 | 2610.01950 | 2026-10 | MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference | fresh6 | metadata |  |
| 2208 | 2610.01984 | 2026-10 | Universal Byte-Level Encoding: UTF-8/UTF-16 Routing to Reduce Cross-Script Token-Budget Disparities | byte,fresh6 | metadata |  |
| 2209 | 2610.02142 | 2026-10 | Keyword Harnesses Fail Open: A Cheap Diagnostic Ladder for Tool-Use Claims in Small Language Models | fresh6 | metadata |  |
| 2210 | 2610.02185 | 2026-10 | Decoding Looped Transformers Better for (Almost) Free | fresh6 | metadata |  |
| 2211 | 2610.02378 | 2026-10 | THPL: A Vision-to-Language Decision Support Framework for Rainbow Trout Feeding Management in RAS | fresh6 | metadata |  |
| 2212 | 2610.02800 | 2026-10 | BitNest: Bit-Nested Speculative Decoding for Memory-Efficient LLM Inference Acceleration | fresh6 | metadata |  |
| 2213 | 2610.02831 | 2026-10 | AMBER: Multi-View Adaptive Budget Allocation for Listwise Vision-Language Reranking | fresh6 | metadata |  |
| 2214 | 2610.02976 | 2026-10 | Relevant Evidence Decoding for Audio-Visual Hallucination Mitigation | fresh6 | metadata |  |
| 2215 | 2610.03039 | 2026-10 | HyperThink: Text-to-Parameter Hypernetworks for Efficient Reasoning | fresh6 | metadata |  |
| 2216 | 2610.03213 | 2026-10 | Toward SLM-based agentic task-tool intent matching | fresh6 | metadata |  |
| 2217 | 2610.03268 | 2026-10 | Shrome at Touché: Soft-Vote Ensembling and Counter-Causal Augmentation for Causality Extraction | fresh6 | metadata |  |
| 2218 | 2610.03333 | 2026-10 | Equivariant Visual-Tactile Diffusion Policy for Contact-Rich Manipulation | fresh6 | metadata |  |
| 2219 | 2610.03463 | 2026-10 | Generalization of Transformer-Based Neural Quantum States via In-Context Learning | mech | metadata |  |
| 2220 | 2610.03626 | 2026-10 | Depth as Time in One-Step Generative Models | fresh6 | metadata |  |
| 2221 | 2610.03673 | 2026-10 | Quantum Simulation on Riemannian Manifolds | fresh6 | metadata |  |
| 2222 | 2610.03842 | 2026-10 | KVE-KD: Key Visual Evidence-Guided Knowledge Distillation for Vision-Language Models | distill | metadata |  |
| 2223 | 2610.04002 | 2026-10 | Do Language Models Need a Trainable Input Embedding Table? Fixed Minimal Token Codes at 1.7B-Class Scale | fresh6 | metadata |  |
| 2224 | 2610.04033 | 2026-10 | Gated Graph Neural Networks for Learning Hidden Independent Cascade Dynamics | fresh6 | metadata |  |
| 2225 | 2610.04098 | 2026-10 | Representation-Aligned Auxiliary Supervision for Language Model Adaptation | fresh6 | metadata |  |
| 2226 | 2610.04198 | 2026-10 | ALoDLM: Adaptively Looped Diffusion Language Models | fresh6 | metadata |  |
| 2227 | 2610.04272 | 2026-10 | Rethinking Self-Distillation for Multi-Teacher Capability Merging | fresh6 | metadata |  |
| 2228 | 2610.04403 | 2026-10 | Saying, Not Knowing: Aggressively GGUF-Quantized Small Language Models Still Write Rare Words They Can No Long | fresh6 | metadata |  |
| 2229 | 2610.04566 | 2026-10 | RiskFly: Frustum-Aligned Spatio-Temporal Risk Fields for One-Stage Agile Flight in Dynamic Clutter | fresh6 | metadata |  |
| 2230 | 2610.04727 | 2026-10 | Investigating Spatiotemporal Redundancy in Video Transformer for Collision Anticipation | fresh6 | metadata |  |
| 2231 | 2610.04867 | 2026-10 | Greedy Local Learning for Language Model Pretraining: Gaps and Objective Design | fresh6 | metadata |  |
| 2232 | 2610.04898 | 2026-10 | A Systematic Analysis of the Predictive Power of LM Surprisal in Reading Chinese | ngram | metadata |  |
| 2233 | 2610.04977 | 2026-10 | Do LLMs Understand Sequential Structure? A Controlled Study of Inference and Generation | ngram | metadata |  |
| 2234 | 2610.05131 | 2026-10 | RoMod: Temporal Routing Modulation via Mixture-of-Experts for Video Anomaly Detection | fresh6 | metadata |  |
| 2235 | 2610.05323 | 2026-10 | Grammar-Guided Code Watermarking with Green Temperature | fresh6 | metadata |  |
| 2236 | 2610.05373 | 2026-10 | Towards Unbiased On-Policy Distillation for Block Diffusion Language Models | fresh6 | metadata |  |
| 2237 | 2610.05707 | 2026-10 | Difference Feature Map Distillation: Transferring Inter-Sample Relational Knowledge Towards Efficient Transfor | fresh6 | metadata |  |
| 2238 | 2610.05774 | 2026-10 | AdaSpark: Adaptive DSpark with Online Learning for Tree Verification and N-gram Fill | fresh6 | metadata |  |
| 2239 | 2610.05879 | 2026-10 | Learning to Learn a Language | byte,fresh6 | metadata |  |
| 2240 | 2610.06011 | 2026-10 | D-Loop: Looped Diffusion Drafting for Speculative Decoding | fresh6 | metadata |  |
| 2241 | 2610.06031 | 2026-10 | LightMTP: Lightweight Latent Multi-Token Prediction | fresh6 | metadata |  |
| 2242 | 2610.06056 | 2026-10 | ROT: Rotating Hidden States towards Contextual Vectors for Hallucination Mitigation in LVLMs | fresh6 | metadata |  |
| 2243 | 2610.06204 | 2026-10 | Do Small Language Models Learn to Negotiate? A Controlled Scaling Study of RL-Trained Sellers | fresh6 | metadata |  |
| 2244 | 2610.06318 | 2026-10 | Wiring Matters: Injection Topology and Initialization of Affordance Heads in Vision-Language-Action Policies | fresh6 | metadata |  |
| 2245 | 2610.06387 | 2026-10 | Scaling Down the Scaling Laws: Parameter Efficiency and Compute-Optimal Training in Resource-Constrained Large | fresh6 | metadata |  |
| 2246 | 2610.06617 | 2026-10 | RealtimeWAM: One-Step Asynchronous World Action Models | fresh6 | metadata |  |
| 2247 | 2610.06685 | 2026-10 | Aligning Multimodal Patient Evidence with Biomedical Knowledge Graphs for Clinical LLMs | fresh6 | metadata |  |
| 2248 | 2610.06784 | 2026-10 | How to scale your HEP ML models: A recipe for robust architecture comparisons at scale | fresh6 | metadata |  |
| 2249 | 2610.06996 | 2026-10 | Mask-Guided KV Cache Eviction in Block Diffusion Language Models | fresh6 | metadata |  |
| 2250 | 2610.07070 | 2026-10 | Turnslide: Scalable Multi-Turn Data Synthesis by Walking a Finite-State Machine | fresh6 | metadata |  |
| 2251 | 2610.07093 | 2026-10 | Small Language Models for Smart Data Model Classification at the Edge: A Cost-Aware Hybrid Approach | fresh6 | metadata |  |
| 2252 | 2610.07121 | 2026-10 | SoloQ: Calibration-Free Quantization for Diffusion Language Models | fresh6 | metadata |  |
| 2253 | 2610.07209 | 2026-10 | Forecasting the Growth of Social Media Information Cascades: Towards Human-in-the-Loop Misinformation Triage | fresh6 | metadata |  |
| 2254 | 2610.07247 | 2026-10 | Learning What to Distill: Bilevel Top-K Token Selection for Self-Distillation in Large Language Models | distill | metadata |  |
| 2255 | 2610.07405 | 2026-10 | What pass@k Cannot Measure: Evaluating Diversity and Capability Retention after Post-Training | fresh6 | metadata |  |
| 2256 | 2610.07426 | 2026-10 | AccentCL: Robust Accent Classification with Incremental Expansion | fresh6 | metadata |  |
| 2257 | 2610.07553 | 2026-10 | Which and When to Admit: Gradient Admission for Data-Centric Small Language Model Finetuning | fresh6 | metadata |  |
| 2258 | 2610.07606 | 2026-10 | VALSE: Vertical Adaptive Layer Skipping for Efficient Inference in Large Language Models | fresh6 | metadata |  |
| 2259 | 2610.07659 | 2026-10 | DLoop: Looped Speculative Decoding | fresh6 | metadata |  |
| 2260 | 2610.07676 | 2026-10 | Exact-Solution Volume and Length Generalization in Transformers | pos | metadata |  |
| 2261 | 2610.07706 | 2026-10 | WASD: Wasserstein-based Knowledge Distillation for Large Language Models | distill | metadata |  |
| 2262 | 2610.07780 | 2026-10 | APEX: Speculate smarter, not deeper | ngram,fresh6 | metadata |  |
| 2263 | 2610.07913 | 2026-10 | Multimodal Knowledge Distillation for Gastric Adenocarcinoma Classification from Whole-Slide Images | distill | metadata |  |
| 2264 | 2610.07936 | 2026-10 | Pseudowords as probes: Large Language Models show little of the sublexical sensitivity that governs human pseu | ngram | metadata |  |
| 2265 | 2610.08208 | 2026-10 | STRUCTURALCOST: A controlled reading time dataset for modeling human sentence processing difficulty | ngram | metadata |  |
| 2266 | 2610.08429 | 2026-10 | RAPO-Sol: Retrieval-Augmented Preference Optimization for Repository-Level Solidity Code Generation | fresh6 | metadata |  |
| 2267 | 2610.08439 | 2026-10 | Rapid Sequence Cost Evaluation for Multi-Spacecraft Rendezvous: A Permutation-Invariant Set Transformer | fresh6 | metadata |  |
| 2268 | 2610.08540 | 2026-10 | Toward Alignment Scaling Laws: A Framework and First Preregistered Measurements | small | metadata |  |
| 2269 | 2610.08559 | 2026-10 | Latent space bias directions in LLMs capture confidence, not fairness | fresh6 | metadata |  |
| 2270 | 2610.08592 | 2026-10 | CNet: A Complex-Valued Deep Learning Framework with Wirtinger Autodifferentiation and FFT--Hadamard Convolutio | byte,fresh6 | metadata |  |
| 2271 | 2610.08716 | 2026-10 | Disentangling Paradigm, Identifier, and Decoding in Generative Retrieval | fresh6 | metadata |  |
| 2272 | 2610.09063 | 2026-10 | Multi-Label Topic Assignment via LLM Distillation: A Comparative Analysis of Generative vs. Discriminative Stu | fresh6 | metadata |  |
| 2273 | 2610.09124 | 2026-10 | Spatial Induction Heads: In-Context Learning of Multidimensional Cellular Automata | mech | metadata |  |
| 2274 | 2610.09139 | 2026-10 | Breaking the Space Barrier and its Application to Language Model Inference | fresh6 | metadata |  |
| 2275 | 2610.09200 | 2026-10 | StyleFields: Multi-Scale AdaIN-Modulated Implicit SDFs for Coarse-to-Fine 3D Shape Reconstruction and Editing | fresh6 | metadata |  |
| 2276 | 2610.09209 | 2026-10 | Multi-Objective Aligned Small Language Model Framework for SUD Patient Dialogue Generation | distill,fresh6 | metadata |  |
| 2277 | 2610.09311 | 2026-10 | Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization | fresh6 | metadata |  |
| 2278 | 2610.09346 | 2026-10 | OnlineQAT: On-Policy Distillation for Ultra-Low-Bit Large Language Models | fresh6 | metadata |  |
| 2279 | 2610.09647 | 2026-10 | When Rank Rises as LLMs Degrade | fresh6 | metadata |  |
| 2280 | 2610.09802 | 2026-10 | DisParQ: Self-Supervised Part Concepts for Interpretable Vision Foundation Models | fresh6 | metadata |  |
| 2281 | 2610.10042 | 2026-10 | Learning to Accumulate Knowledge with Mutual Information | distill | metadata |  |
| 2282 | 2610.10114 | 2026-10 | Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position | s2cited:2612.18111 | metadata |  |
| 2283 | 2610.10342 | 2026-10 | Position Forcing: Self-Conditioning 3D Generation | fresh6 | metadata |  |
| 2284 | 2610.10411 | 2026-10 | Training Parallel Speculative Draft Models by Directly Minimizing Expected Decoding Rounds | fresh6 | metadata |  |
| 2285 | 2610.10533 | 2026-10 | EngramEdit: Decoupled Knowledge Updates in LLMs through Conditional Memory | ngram | metadata |  |
| 2286 | 2610.10630 | 2026-10 | Phase-HDC: Replacing Optimizer History with Gradient Thresholds in Discrete Phase Learning | byte | metadata |  |
| 2287 | 2610.10641 | 2026-10 | Coverage-Aware Reasoning with Medical Tokens for Diagnosis Prediction | fresh6 | metadata |  |
| 2288 | 2610.10646 | 2026-10 | Masked Generative Motion Planning with Geometry-Guided Token Search | fresh6 | metadata |  |
| 2289 | 2610.10738 | 2026-10 | Lossy Compressive Text Autoencoders | fresh6 | metadata |  |
| 2290 | 2610.10854 | 2026-10 | KDFP: A first-principles approach to knowledge distillation in large language models | distill | metadata |  |
| 2291 | 2610.10990 | 2026-10 | Omni-Diffusion-Distill: Few-Step Distillation of Unified Multimodal Diffusion Large Language Models | fresh6 | metadata |  |
| 2292 | 2610.11167 | 2026-10 | PIVOT: Perplexity-Informed KD-to-RL Transition Scheduling for Vertical-Domain Few-Shot Distillation | fresh6 | metadata |  |
| 2293 | 2610.11174 | 2026-10 | IntactWorld: Joint World Modeling with Intact Features | fresh6 | metadata |  |
| 2294 | 2610.11223 | 2026-10 | SafeInferCom: Safe Inference-Time Compute via Verifier-Guided Mid-Generation Intervention for Robotic Task Pla | fresh6 | metadata |  |
| 2295 | 2610.11284 | 2026-10 | DynaTE: Accelerating Diffusion LLMs via Dynamic Token Execution | fresh6 | metadata |  |
| 2296 | 2610.11303 | 2026-10 | Efficient Multi-Granularity Knowledge Transfer for Radiology Report Generation | distill | metadata |  |
| 2297 | 2610.11472 | 2026-10 | From Chain-of-Thought to Loops: Non-Autoregressive Latent Reasoning via Looped Transformers | fresh6 | metadata |  |
| 2298 | 2610.11520 | 2026-10 | When Can You Prune Your Network? A Study of Intermediate Neurons in Multilingual Speech Parsing | fresh6 | metadata |  |
| 2299 | 2610.11790 | 2026-10 | Easy to anticipate, hard to compute: boundary dependence finds the computed outputs that entropy patching miss | byte,fresh6 | metadata |  |
| 2300 | 2610.11907 | 2026-10 | Beyond Visual Enhancement: Adaptive Multi-Context Steering to Mitigate LVLM Hallucinations | fresh6 | metadata |  |
| 2301 | 2610.12114 | 2026-10 | Universal Textual Teaching for LLMs | distill | metadata |  |
| 2302 | 2610.12144 | 2026-10 | Language-Specific Effects of Tokenizer Choice in Multilingual Language Models | fresh6 | metadata |  |
| 2303 | 2610.12183 | 2026-10 | A Closer Look at Agentic BBO: Benchmarking LLM Agents for Black-Box Optimization | fresh6 | metadata |  |
| 2304 | 2610.12571 | 2026-10 | An all-transistor physical-learning transformer can be trained to perform in-context learning | mech | metadata |  |
| 2305 | 2610.12582 | 2026-10 | One Model to Loop Them All: Elastic Latent Recurrence for Language Models | s2cited:2611.03998 | metadata |  |
| 2306 | 2610.12599 | 2026-10 | STAPLE: Static Sparse Upcycling of Pretrained Checkpoints via Embedding Modules | s2cited:2612.13575 | metadata |  |
| 2307 | 2610.12707 | 2026-10 | Unsupervised Multimodal Reward Modeling | fresh6 | metadata |  |
| 2308 | 2610.12806 | 2026-10 | Trainable Quantum-Native Language Models: Dissipative Memory, Capacity Limits, and Hardware Validation | byte,ngram,fresh6 | metadata |  |
| 2309 | 2610.12998 | 2026-10 | Evaluating LLM Creativity through Long-Tail Performance | ngram | metadata |  |
| 2310 | 2610.13035 | 2026-10 | GeoGR: Spatial-Semantic Token Compression and Group Routing for Efficient 3D VLMs | fresh6 | metadata |  |
| 2311 | 2610.13112 | 2026-10 | Does Location Matter? A Black-Box Causal Audit Reveals Model-Dependent Audio Grounding in LALM Hallucination | fresh6 | metadata |  |
| 2312 | 2610.13113 | 2026-10 | Continually Post-training Small Models via Synthetic Self-distillation | fresh6 | metadata |  |
| 2313 | 2610.13134 | 2026-10 | Neurograf v1: An End-to-End Romanian-First Language Model Family | byte,fresh6 | metadata |  |
| 2314 | 2610.13143 | 2026-10 | Measurable Semantic 3D Gaussian Splatting with Joint Region and Depth Supervision for Interactive Building Ins | fresh6 | metadata |  |
| 2315 | 2610.13215 | 2026-10 | Monarch-MoE: Structured Experts for Multimodal Continual Instruction Tuning | fresh6 | metadata |  |
| 2316 | 2610.13506 | 2026-10 | Lossless Inference Acceleration for ASR via EAGLE-Style Speculative Decoding | fresh6 | metadata |  |
| 2317 | 2610.13527 | 2026-10 | S-Space: Exploring Spatial Workspace in Multimodal Language Models | fresh6 | metadata |  |
| 2318 | 2610.13606 | 2026-10 | CorrFlow: Exact and Permutation-Equivariant Flow Matching on the Correlation Elliptope | fresh6 | metadata |  |
| 2319 | 2610.13607 | 2026-10 | BLiMPPI: Benchmark of Linguistic Minimal Pairs for Polarity Items | ngram | metadata |  |
| 2320 | 2610.13674 | 2026-10 | Not All Dimensions Are Equal: Outlier-Aware Attention Linearization with Grouped Quadratic Kernels | fresh6 | metadata |  |
| 2321 | 2610.13704 | 2026-10 | Benchmarking Content-Defined Chunking Algorithms for Data Deduplication | byte | metadata |  |
| 2322 | 2610.13735 | 2026-10 | Orthros: Phase-Aware Heterogeneous Attention for Efficient Transformers | fresh6 | metadata |  |
| 2323 | 2610.13778 | 2026-10 | ReplaySSM: Cache SSM Inputs, Not State | fresh6 | metadata |  |
| 2324 | 2610.13834 | 2026-10 | On the Design Space of Continuous Diffusion Language Models | fresh6 | metadata |  |
| 2325 | 2610.13896 | 2026-10 | Structural Automata for Neural Semantic Parsing | fresh6 | metadata |  |
| 2326 | 2610.14309 | 2026-10 | ASSET: Adaptive Speech Segmentation via Reinforcement Learning | fresh6 | metadata |  |
| 2327 | 2610.14378 | 2026-10 | Tokenization-Invariant Watermarking: A Byte-Local Method for LLM Text | byte | metadata |  |
| 2328 | 2610.14427 | 2026-10 | ByteMark: A Unified Byte-Level Watermark for Detection Across Language Models | byte,fresh6 | metadata |  |
| 2329 | 2610.14754 | 2026-10 | GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs | s2cited:2612.28608 | metadata |  |
| 2330 | 2610.14921 | 2026-10 | Representation Drift in Continual Learning: LoRA versus N-gram Memory | ngram | metadata |  |
| 2331 | 2610.14970 | 2026-10 | FleetPilot: Fine-Grained Steering Empowers Real-World LLM Personalization | fresh6 | metadata |  |
| 2332 | 2610.15034 | 2026-10 | Faithful Query Resolution for Conversational Search | fresh6 | metadata |  |
| 2333 | 2610.15146 | 2026-10 | Compute-Optimal Scaling Laws for Spiking Language Models | fresh6 | metadata |  |
| 2334 | 2610.15203 | 2026-10 | Do LLMs differentiate linguistic traits internally?: A layer-wise analysis | fresh6 | metadata |  |
| 2335 | 2610.15218 | 2026-10 | Running Fewer Loops Removes Refusal Behaviour in Recurrent-Depth Language Models | s2cited:2612.20448 | metadata |  |
| 2336 | 2610.15254 | 2026-10 | Cascade: GPU-Accelerated Out-of-Core Suffix Array Construction for LLM Corpora | fresh6 | metadata |  |
| 2337 | 2610.15345 | 2026-10 | CodeWalk: Generating Coding Benchmarks by Walking a Problem Graph | fresh6 | metadata |  |
| 2338 | 2610.15382 | 2026-10 | Understanding ChatGPT Citations: Evidence from Production Web Search Across Model Generations | fresh6 | metadata |  |
| 2339 | 2610.15398 | 2026-10 | GA-SVD: Generation-aware Singular Value Decomposition for LLM Compression | distill | metadata |  |
| 2340 | 2610.15417 | 2026-10 | SpecFit: Not All Draft Tokens Cost the Same in Offloaded MoE Inference | fresh6 | metadata |  |
| 2341 | 2610.15431 | 2026-10 | Harnessing SPAD Noise: Test-Time Gated Attention for Indoor Depth Estimation | arch | metadata |  |
| 2342 | 2610.15527 | 2026-10 | A Step in the Right Place: Understanding and Optimizing Timestep Placement in Continuous Diffusion Language Mo | fresh6 | metadata |  |
| 2343 | 2610.15574 | 2026-10 | The Fragility and Dynamics of LLM Pruning-Recovery Steps | s2cited:2612.27951 | metadata |  |
| 2344 | 2610.15642 | 2026-10 | Recall What Is Missing: Composing Evidence from Long-Term Agent Memory | fresh6 | metadata |  |
| 2345 | 2610.15715 | 2026-10 | History Replays Itself: Unleashing Long-Context Capability in Linear Attention | fresh6 | metadata |  |
| 2346 | 2610.15864 | 2026-10 | Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction | fresh6 | metadata |  |
| 2347 | 2610.16004 | 2026-10 | Integration of a CME Flux Rope Model with Magnetic Field Draping in Heliospheric Simulations | pos | metadata |  |
| 2348 | 2610.16160 | 2026-10 | FlowVLA: Enabling World Dynamics Understanding through Pluggable 3D Flow Learning | fresh6 | metadata |  |
| 2349 | 2610.16171 | 2026-10 | DeepThink: A Conceptual Model for Knowledge-Addressable Recurrent Language Modeling | fresh6 | metadata |  |
| 2350 | 2610.16297 | 2026-10 | SLDBench v2: Active Scaling Law Discovery | small | metadata |  |
| 2351 | 2610.16427 | 2026-10 | Resample the Answer: Where to Spend Test-Time Compute in Recursive Reasoning | fresh6 | metadata |  |
| 2352 | 2610.16551 | 2026-10 | Aditya-L1 and SDO Observations of a Confined X-Class Flare with an EUV Late Phase: Thermal and Nonthermal Emis | pos | metadata |  |
| 2353 | 2610.16597 | 2026-10 | DEFlow: Deep Equilibrium Flow Maximum-Entropy Reinforcement Learning | arch | metadata |  |
| 2354 | 2610.16645 | 2026-10 | Learning Incompressible 3D Flows from Sparse Samples: A Set Transformer Approach to Divergence-Free Kernel Fit | fresh6 | metadata |  |
| 2355 | 2610.16722 | 2026-10 | Lost in Contrast: Instruction-Preserving Decoding for Reliable Visual Question Answering | fresh6 | metadata |  |
| 2356 | 2610.16817 | 2026-10 | Growing to See: Efficient Pretraining of Self-Supervised Vision Transformers | fresh6 | metadata |  |
| 2357 | 2610.17065 | 2026-10 | TILE: Bridging LLMs and Table Foundation Models for Tabular Learning with Strings | fresh6 | metadata |  |
| 2358 | 2610.17141 | 2026-10 | MARS: Systematic Multi-Level Acceleration for World Action Models | fresh6 | metadata |  |
| 2359 | 2610.17187 | 2026-10 | MSVAE: Rethinking Musical Semantics in Continuous Latent Spaces | fresh6 | metadata |  |
| 2360 | 2610.17197 | 2026-10 | Regenerative Coding: Deleting Code Without Losing Knowledge? A Case Study with babregen and Local Small Langua | fresh6 | metadata |  |
| 2361 | 2610.17384 | 2026-10 | Measure Neural Mappings | fresh6 | metadata |  |
| 2362 | 2610.17461 | 2026-10 | Distilling Text LMs into Speech-to-Speech LMs by Matching Internal Text Predictions | distill | metadata |  |
| 2363 | 2610.17520 | 2026-10 | Chromatic Block-Gibbs p-Bit Decoding of QLDPC Codes | fresh6 | metadata |  |
| 2364 | 2610.17590 | 2026-10 | Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models | fresh6 | metadata |  |
| 2365 | 2610.17607 | 2026-10 | Facts Don't Speak Louder than Words: The Behavioral Essence of Long-CoT Distillation | fresh6 | metadata |  |
| 2366 | 2610.17725 | 2026-10 | Beyond Model Scaling: Rethinking Sequence Construction for Transformer-based Network Intrusion Detection | fresh6 | metadata |  |
| 2367 | 2610.17853 | 2026-10 | DVTR-KD: Distilling Vision-Language Models via Intermediate Visual Token Reconstruction | distill,fresh6 | metadata |  |
| 2368 | 2610.17948 | 2026-10 | HaloBlock: Faster and Better Decoding for Diffusion Large Language Models | fresh6 | metadata |  |
| 2369 | 2610.18010 | 2026-10 | Fish Audio Drama 3 Technical Report | fresh6 | metadata |  |
| 2370 | 2610.18164 | 2026-10 | Random Probing for Structural Self-Interactions in Graph Neural Networks | fresh6 | metadata |  |
| 2371 | 2610.18331 | 2026-10 | Probing the Geometry of Color Representations in Multilingual Language Models | fresh6 | metadata |  |
| 2372 | 2610.18471 | 2026-10 | Graph Metanetworks for Transformer Based Language Models | fresh6 | metadata |  |
| 2373 | 2610.18604 | 2026-10 | LLM2R: From Large Language Models to 3D Reassemblers | fresh6 | metadata |  |
| 2374 | 2610.18773 | 2026-10 | Jeva: System One Models from First Principles | fresh6 | metadata |  |
| 2375 | 2610.18787 | 2026-10 | Bytes to Threats: Byte-Sequence Transformer For Malware Detection | byte | metadata |  |
| 2376 | 2610.18856 | 2026-10 | Exact Topological Compliance: Generating Persistence-Equivalent Graphs | fresh6 | metadata |  |
| 2377 | 2610.18858 | 2026-10 | Visual Tokens on Demand: Visual Budgeting for Scalable and Efficient Multi-Image Reasoning in Multimodal LLMs | fresh6 | metadata |  |
| 2378 | 2610.18862 | 2026-10 | DoubtLess: Training-Free Contrastive Decoding for Efficient Reasoning | fresh6 | metadata |  |
| 2379 | 2610.18878 | 2026-10 | Inverse Reasoning Models for Efficient Post-Training and Verification from Answer-Only Data | fresh6 | metadata |  |
| 2380 | 2610.19169 | 2026-10 | Verification Turns Capability Gaps into Routing Decisions: Small Language Models for Clinical Documentation | fresh6 | metadata |  |
| 2381 | 2610.19315 | 2026-10 | Historical-Feature Residual Adaptation for Sequential Screening | fresh6 | metadata |  |
| 2382 | 2610.19348 | 2026-10 | Magnetic Reconnection Governs the Entire Lifecycle of Solar Eruptive Magnetic Flux Rope | pos | metadata |  |
| 2383 | 2610.19438 | 2026-10 | Paraphrase Consensus Is Not Self-Consistency: Instruction Reliance and Robustness in VLA Policies | fresh6 | metadata |  |
| 2384 | 2610.19510 | 2026-10 | One Block Ahead: Promoting Sampler State in Diffusion Language Models | fresh6 | metadata |  |
| 2385 | 2610.19601 | 2026-10 | PA1-OPD: One-Step Prefix-Augmented On-Policy Distillation for Language Model Pretraining | distill,fresh6 | metadata |  |
| 2386 | 2610.19627 | 2026-10 | E2DRL: End-to-End Differentiable Reinforcement Learning for 3D Obstacle Avoidance in Quadruped Robots | fresh6 | metadata |  |
| 2387 | 2610.19728 | 2026-10 | Mitigating Video Hallucinations via Attention-Guided Representation Perturbation | fresh6 | metadata |  |
| 2388 | 2610.19758 | 2026-10 | Qwen-MT-Lumen at WMT2026: Instruction-Specialized Translation via Quality-Aware Training and On-Policy Distill | fresh6 | metadata |  |
| 2389 | 2610.19792 | 2026-10 | JetSpec++: Foresight Parallel Drafting with Self Refinements | fresh6 | metadata |  |
| 2390 | 2610.19852 | 2026-10 | Global and Local Entropy Tests for STL Files Under IEEE-754 Validity Constraints | fresh6 | metadata |  |
| 2391 | 2610.20056 | 2026-10 | Flares and flux ropes: an entangled story | pos | metadata |  |
| 2392 | 2610.20083 | 2026-10 | VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs | fresh6 | metadata |  |
| 2393 | 2610.20122 | 2026-10 | XViewRank: Overlap-Conditioned Score Fusion for LLM-Augmented Sparse Retrieval | fresh6 | metadata |  |
| 2394 | 2610.20175 | 2026-10 | TreeSpark: Learning to Draft the Trees You Verify for Speculative Decoding | fresh6 | metadata |  |
| 2395 | 2610.20352 | 2026-10 | ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions | fresh6 | metadata |  |
| 2396 | 2610.20402 | 2026-10 | Posterior Frequencies and the Cost of Not Fitting: A Correction to a Memorization Lower Bound | fresh6 | metadata |  |
| 2397 | 2610.20456 | 2026-10 | The COUNT: Counting N-grams Unlocks Scaling on Host Memory and Training-Free Adaptation | ngram,fresh6 | metadata |  |
| 2398 | 2610.20495 | 2026-10 | A Parsec-Scale Transient High-Frequency-Peaked Radio Source in the Very Large Array Sky Survey Brightening and | fresh6 | metadata |  |
| 2399 | 2610.20543 | 2026-10 | Reliability-Aware Multimodal Sentiment Prediction Under Local Modality Missingness | fresh6 | metadata |  |
| 2400 | 2610.20570 | 2026-10 | Manacá-1B-Instruct-2: Reproducible Safety Alignment for a Native Brazilian-Portuguese LLM. Negative DPO Result | ngram | metadata |  |
| 2401 | 2610.20586 | 2026-10 | Continuum Attention | byte,fresh6 | metadata |  |
| 2402 | 2610.20608 | 2026-10 | Representation Conditioning for Generation | fresh6 | metadata |  |
| 2403 | 2610.20674 | 2026-10 | On the Stability and Convergence of Flow Map Training | fresh6 | metadata |  |
| 2404 | 2610.20687 | 2026-10 | On-Policy Residual Learning for Diffusion Language Models | fresh6 | metadata |  |
| 2405 | 2610.20851 | 2026-10 | Complete or Sparse: A Tale of Two Identifiabilities | fresh6 | metadata |  |
| 2406 | 2610.20865 | 2026-10 | Long-Context Drafting Does Not Require Long-Context Drafters | fresh6 | metadata |  |
| 2407 | 2610.21151 | 2026-10 | CARE-SD: Explainable Reasoning Architecture for Local SLM Self-Disclosure Analysis in Textual Data | fresh6 | metadata |  |
| 2408 | 2610.21356 | 2026-10 | L2GSSL: Label-Efficient Local-to-Global Self-Supervised Learning for Volumetric Healthcare Data | fresh6 | metadata |  |
| 2409 | 2610.21436 | 2026-10 | HyCo: Hybrid Drafting for Cost-Efficient Mobile-Cloud Speculative Decoding | fresh6 | metadata |  |
| 2410 | 2610.21594 | 2026-10 | LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models | s2cited:2612.11533 | metadata |  |
| 2411 | 2610.21810 | 2026-10 | N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language Models | ngram | metadata |  |
| 2412 | 2610.21877 | 2026-10 | Aligning LLMs with Sparse Retrieval via Adaptive Sparse Supervision | distill | metadata |  |
| 2413 | 2610.21950 | 2026-10 | SelectPFN: Amortized Bayesian Variable Selection for Sparse Nonlinear Regression with Prior-Data Fitted Networ | fresh6 | metadata |  |
| 2414 | 2610.22017 | 2026-10 | CARA: Causally Guided Retrieval Agent for Question Answering | fresh6 | metadata |  |
| 2415 | 2610.22035 | 2026-10 | ETH: Data-Balanced Heterogeneous Pipeline Parallelism for Training Large Models | fresh6 | metadata |  |
| 2416 | 2610.22071 | 2026-10 | The Right Byte First: How UTF-16 Helps Multilingual Boundary Prediction | byte,fresh6 | metadata |  |
| 2417 | 2610.22092 | 2026-10 | Onboard Lightweight LLM Reasoning for Human-Aware Safe UAV Navigation | fresh6 | metadata |  |
| 2418 | 2610.22182 | 2026-10 | LAMP: Layerwise Adaptive Mixing of Predictors for Training-Free Few-Shot Vision-Language Adaptation | fresh6 | metadata |  |
| 2419 | 2610.22262 | 2026-10 | Topology-Inspired Fine-Tuning for Wind-Field Super-Resolution | fresh6 | metadata |  |
| 2420 | 2610.22330 | 2026-10 | Designing Transformers for Continuous Diffusion Language Models | fresh6 | metadata |  |
| 2421 | 2610.22428 | 2026-10 | Embeddings Are Overpriced? A Frozen 16 MB Vocabulary for Small and Ternary Language Models | cited:2612.17062 | metadata |  |
| 2422 | 2610.22523 | 2026-10 | Learning the Shared Latent Structure of Cryo-EM Inverse Problems | fresh6 | metadata |  |
| 2423 | 2610.22529 | 2026-10 | Pearl-Chat: Engineering a native Luganda language model from first principles in JAX and Flax NNX | byte,fresh6 | metadata |  |
| 2424 | 2610.22595 | 2026-10 | Diagnosing GNN Failure Modes with Layer-Wise Probe Entropy | fresh6 | metadata |  |
| 2425 | 2610.22655 | 2026-10 | Is a Linear Probe Evidence of a Linear Representation? | fresh6 | metadata |  |
| 2426 | 2610.22703 | 2026-10 | NoveltyScope: A Multi-Agent Research Assistant for Evidence-Grounded Novelty Assessment of Scientific Papers | fresh6 | metadata |  |
| 2427 | 2610.22727 | 2026-10 | OrderFlowDiT: Transport-Regularized Diffusion Transformer for Probabilistic Limit-Order Supply Forecasting | fresh6 | metadata |  |
| 2428 | 2610.22797 | 2026-10 | Reasoning Reranking with Semantic IDs as the Sole Item Representation | fresh6 | metadata |  |
| 2429 | 2610.22820 | 2026-10 | Causal Edit Serialization | fresh6 | metadata |  |
| 2430 | 2610.22906 | 2026-10 | FederatedBytes: Tokenizer-Free, Byte-Level Small Language Models for Efficient Multimodal Federated Learning | byte,fresh6 | metadata |  |
| 2431 | 2610.22981 | 2026-10 | How Murky Before a VLM Knows It Cannot See? Accuracy, Confidence and Abstention on a Physical Visibility Axis | fresh6 | metadata |  |
| 2432 | 2610.23038 | 2026-10 | Where Research Ideation Begins: Forward-Citation Supervision for Actionable Limitation Generation | fresh6 | metadata |  |
| 2433 | 2610.23051 | 2026-10 | Agentic In-Context Learning: What Algorithms Can Transformers Learn in Closed-Loop Interaction? | mech | metadata |  |
| 2434 | 2610.23122 | 2026-10 | LED: Improving Masked Diffusion Language Models by Lookahead Editing | fresh6 | metadata |  |
| 2435 | 2610.23170 | 2026-10 | Chinese Decision: A Family of Language Models for Single-Pass Probabilistic Decision-Making | fresh6 | metadata |  |
| 2436 | 2610.23225 | 2026-10 | ReLaDrift: Recurrent Language Generation via Drifting for Test-Time Scaling | fresh6 | metadata |  |
| 2437 | 2610.23324 | 2026-10 | CatchUp: Depth-Aware Re-Admission of Visual Tokens for Efficient Large Vision-Language Models | fresh6 | metadata |  |
| 2438 | 2610.23453 | 2026-10 | Predictable Scaling: Efficient Model Exploration via Scaling-Law Prediction | small | metadata |  |
| 2439 | 2610.23455 | 2026-10 | HydraLLM: Adaptive Width Slicing for Elastic Text and Vision-Language Models | distill | metadata |  |
| 2440 | 2610.23469 | 2026-10 | When Evidence Vanishes: Distilling Visual-Evidence Dependency in Medical Vision-Language Models | distill | metadata |  |
| 2441 | 2610.23534 | 2026-10 | From Billion-Scale to Million-Scale Language Models: Operational Capabilities for Embedded Post-Exploitation | fresh6 | metadata |  |
| 2442 | 2610.23598 | 2026-10 | RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory | fresh6 | metadata |  |
| 2443 | 2610.23946 | 2026-10 | How Data Scales in Agentic Reinforcement Learning: Laws and Synthesis Strategies | fresh6 | metadata |  |
| 2444 | 2610.23951 | 2026-10 | LatLM: Line-Parallel Language Models with Deferred Commitment | fresh6 | metadata |  |
| 2445 | 2610.24005 | 2026-10 | PACE: Pareto-Adaptive Compression for Efficient Native MLLMs | fresh6 | metadata |  |
| 2446 | 2610.24109 | 2026-10 | BLANC: Adaptive Temporal Scheduling for Sign Language Production | fresh6 | metadata |  |
| 2447 | 2610.24135 | 2026-10 | Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal | fresh6 | metadata |  |
| 2448 | 2610.24166 | 2026-10 | Margin Certificates for Voting Classifiers under Mixing Dependence | fresh6 | metadata |  |
| 2449 | 2610.24199 | 2026-10 | Distillation, Self-Training, and the Fragility of Learned Chemical Reasoning | fresh6 | metadata |  |
| 2450 | 2610.24239 | 2026-10 | Encoder-Free Multimodal LLMs Learn Implicit Encoders | fresh6 | metadata |  |
| 2451 | 2610.24341 | 2026-10 | Optimal Fusion Weights Form Intervals, Not Points: A Latency-Aware Study of Query-Adaptive WRRF | fresh6 | metadata |  |
| 2452 | 2610.24365 | 2026-10 | FlashMap: Flow Map Speculative Decoding | fresh6 | metadata |  |
| 2453 | 2610.24441 | 2026-10 | Transformers as Adaptive Kernel Learners across Tasks for In-Context Learning | mech | metadata |  |
| 2454 | 2610.24452 | 2026-10 | HumanSkill-4D: Training-Free Language Querying of Animatable Gaussian Avatars in Space and Time | fresh6 | metadata |  |
| 2455 | 2610.24722 | 2026-10 | PV-Decoding: Progressive Verification Decoding with Decode Gating for Diffusion Language Models | fresh6 | metadata |  |
| 2456 | 2610.24766 | 2026-10 | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction | fresh6 | metadata |  |
| 2457 | 2610.24826 | 2026-10 | Compose the Horizon: Parameter-Shared Blockwise Forecasting under a Sequential-Compute Trade-off | fresh6 | metadata |  |
| 2458 | 2610.25078 | 2026-10 | CoEvo-RSI: When Harnesses Evolve, Which Models Should Follow? | fresh6 | metadata |  |
| 2459 | 2610.25356 | 2026-10 | CHSM8: A Chess Transformer that Follows Natural-Language Style Prompts | fresh6 | metadata |  |
| 2460 | 2610.25425 | 2026-10 | Mixture-of-Memories: Low-Overhead Language Modeling with Modular Knowledge Injection | fresh6 | metadata |  |
| 2461 | 2610.25805 | 2026-10 | OneChord: Distill What You Rank, Recommend in One Pass | fresh6 | metadata |  |
| 2462 | 2610.25812 | 2026-10 | Is it RL or Data? A Controlled Comparison of GRPO and Rejection-Sampling Fine-Tuning | fresh6 | metadata |  |
| 2463 | 2610.25836 | 2026-10 | Where RL Breaks: Localizing and Repairing Failures via Targeted Continued Pretraining | ngram | metadata |  |
| 2464 | 2610.25906 | 2026-10 | An Analysis of Semantic and Spatio-Temporal Co-evolution for Edge Classification on Dynamic Text-Attributed Gr | fresh6 | metadata |  |
| 2465 | 2610.25947 | 2026-10 | Claim Laundering: When Agent Decision Models Trust Records Over Reality | fresh6 | metadata |  |
| 2466 | 2610.26078 | 2026-10 | DCR-TSF: Dual-Level Compositional Reasoning with Triadic Spherical Fusion for Training-Free Zero-Shot Composed | fresh6 | metadata |  |
| 2467 | 2610.26101 | 2026-10 | Reliable Before Profitable: QuantHarness for Governing Financial Strategy Development with LLM Agents | fresh6 | metadata |  |
| 2468 | 2610.26181 | 2026-10 | Reading Time Modeling with Pixel-Based Language Models | byte | metadata |  |
| 2469 | 2610.26225 | 2026-10 | Rethinking BPE: Merge Selection as Model Selection | fresh6 | metadata |  |
| 2470 | 2610.26313 | 2026-10 | StrucChunk: Structure-Aware Retrieval for Legal Document RAG | fresh6 | metadata |  |
| 2471 | 2610.26425 | 2026-10 | SNO-PI: Label-Scarce SNOMED CT Entity Linking with Pre-trained Encoders and Curated Terminology Knowledge | fresh6 | metadata |  |
| 2472 | 2610.26578 | 2026-10 | Single-Mode Laser Arrays with Size-Invariant Loss Discrimination | fresh6 | metadata |  |
| 2473 | 2610.26660 | 2026-10 | Tandem: Serving Hybrid Linear-Attention GUI Agents on Mobile NPUs | fresh6 | metadata |  |
| 2474 | 2610.26825 | 2026-10 | MemT-1.0: Towards Memory-Native Evolution | s2cited:2612.24932 | metadata |  |
| 2475 | 2610.26913 | 2026-10 | MedPAO-Assist: Edge-Deployable, Modality-Aware Agentic AI for Radiology Report Structuring | fresh6 | metadata |  |
| 2476 | 2610.26948 | 2026-10 | LightCRS: Lightweight Multi-Domain Conversational Recommendation System | fresh6 | metadata |  |
| 2477 | 2610.26972 | 2026-10 | SZED at ArGuard Shared Tasks: Multi-Task Label-Attention and Cross-Modal Fusion for Arabic Hateful Meme Detect | fresh6 | metadata |  |
| 2478 | 2610.26974 | 2026-10 | Transformers Learn Two Competing Sorting Algorithms, and Only One Length-Generalizes | pos | metadata |  |
| 2479 | 2610.27106 | 2026-10 | This is SParTA: A modular, efficient and scalable transformer architecture for jet-tagging | fresh6 | metadata |  |
| 2480 | 2610.27194 | 2026-10 | Learning to Be Different: Component Specialization for Compositional Diffusion Policies | fresh6 | metadata |  |
| 2481 | 2610.27237 | 2026-10 | CEFR-oriented Russian Text Simplification Using Reinforcement Learning | fresh6 | metadata |  |
| 2482 | 2610.27353 | 2026-10 | Exposing Vulnerability Monoculture Through Systemic Adversarial Robustness | fresh6 | metadata |  |
| 2483 | 2610.27379 | 2026-10 | DStill: Trajectory Consistency Distillation for Accelerated One-Step Drafting in Block Diffusion Speculative D | fresh6 | metadata |  |
| 2484 | 2610.27418 | 2026-10 | TokenFlow: Latent Token Rectified Flow Matching for 3D Point Cloud Generation | fresh6 | metadata |  |
| 2485 | 2610.27439 | 2026-10 | Scaling Graph Reasoning in Language Models with Learnable Graph Positional Encodings | fresh6 | metadata |  |
| 2486 | 2610.27473 | 2026-10 | Beyond the Prompt: Recovering Hidden Concepts in Text-to-Image Models | fresh6 | metadata |  |
| 2487 | 2610.27583 | 2026-10 | TeCoP: Accelerating Diffusion Large Language Model Decoding via Tentative Context Pipelining | fresh6 | metadata |  |
| 2488 | 2610.27628 | 2026-10 | PAR: Progress-Aligned Recurrence for Length Generalization in State Tracking | pos | metadata |  |
| 2489 | 2610.27785 | 2026-10 | SLM-SS: Token-Based Speech Separation with Speech Language Models | fresh6 | metadata |  |
| 2490 | 2610.27908 | 2026-10 | Polarity Blindness in LLM Safety: A Systematic Study of Negation, Antonym Substitution, and Adversarial Framin | fresh6 | metadata |  |
| 2491 | 2610.27936 | 2026-10 | From Comparison to Selection: Enhancing Cross-Scale Generalization of Pointer Networks Trained with Reinforcem | fresh6 | metadata |  |
| 2492 | 2610.27944 | 2026-10 | In PRAISE of Attributes: Grounding Retrieval Geometry with Query-Conditioned Subspaces for Person Re-Identific | fresh6 | metadata |  |
| 2493 | 2610.28048 | 2026-10 | On-Policy Transition Distillation | fresh6 | metadata |  |
| 2494 | 2610.28091 | 2026-10 | LatticeRank: Spacing-Ranked Consistency for Native-Grid 3D Medical Image Segmentation | fresh6 | metadata |  |
| 2495 | 2610.28146 | 2026-10 | SKAD: Sketch-Guided Audio-Contrastive Decoding for Reasoning in Large Audio-Language Models | fresh6 | metadata |  |
| 2496 | 2610.28294 | 2026-10 | Adaptive Replay Refinement: Allocating Test-Time Compute Between Revision and Resampling | fresh6 | metadata |  |
| 2497 | 2610.28355 | 2026-10 | Beyond the Point Mass: Acceptance-Derived Weights and Distributional Losses for Speculative Decoding | fresh6 | metadata |  |
| 2498 | 2610.28385 | 2026-10 | RACE: RoPE-Aligned Attention Compression Based on Query-Key Activation Energies | pos | metadata |  |
| 2499 | 2610.28500 | 2026-10 | BitMTP: When Multi-Token Prediction Meets Low-Bit Large Language Models | fresh6 | metadata |  |
| 2500 | 2610.28540 | 2026-10 | Predictive Latents for Autoregressive Language Models: Possibility, Gauge, and Obstruction | fresh6 | metadata |  |
| 2501 | 2610.28559 | 2026-10 | Large Flow Language Models | fresh6 | metadata |  |
| 2502 | 2610.28576 | 2026-10 | The Token-Energy Law of LLM Decode: Active Bytes and Realized Time Account for Joules per Token | byte | metadata |  |
| 2503 | 2610.28602 | 2026-10 | Turning TS2Vec into a Foundation Model for Time Series Classification | fresh6 | metadata |  |
| 2504 | 2610.28619 | 2026-10 | Adaptive Multi-Token Prediction: How far should we go? | fresh6 | metadata |  |
| 2505 | 2610.28671 | 2026-10 | Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation | fresh6 | metadata |  |
| 2506 | 2610.28709 | 2026-10 | STAR-XPC: Set Transformer for Estimating X-ray Transmission in Polymer Composites | fresh6 | metadata |  |
| 2507 | 2610.28799 | 2026-10 | Where Do Legal Factors Live in LLMs? | distill | metadata |  |
| 2508 | 2610.28914 | 2026-10 | D-Skill: Distilling Teacher Knowledge through Agent Skills | distill | metadata |  |
| 2509 | 2610.28922 | 2026-10 | Constrained Tagging for Span Labeling | byte | metadata |  |
| 2510 | 2610.28998 | 2026-10 | FlashNext-RL: A System Optimization Study for Long-Horizon Agentic RL of Qwen3.8-Flash-Next | fresh6 | metadata |  |
| 2511 | 2610.29106 | 2026-10 | DriftNeRF: Cross-Ray Density Drifting for Sparse-View Neural Radiance Fields | fresh6 | metadata |  |
| 2512 | 2610.29136 | 2026-10 | GRAFT: Restoring the Missing Sampling Interface in Continuous Diffusion Language Models | fresh6 | metadata |  |
| 2513 | 2610.29162 | 2026-10 | Why is AI-generated language so hard to understand? | ngram | metadata |  |
| 2514 | 2610.29232 | 2026-10 | Think-Capture: Active 3D Geometry Acquisition for Spatial Reasoning in Vision-Language Models | fresh6 | metadata |  |
| 2515 | 2610.29289 | 2026-10 | Approximate Solomonoff Induction: On the Robustness of Learned Universal Predictors | fresh6 | metadata |  |
| 2516 | 2610.29355 | 2026-10 | GaP-MoE : Explicit Expert Specialization in Mixture-of-Experts via Orthogonal Gradient Accumulation and Projec | fresh6 | metadata |  |
| 2517 | 2610.29378 | 2026-10 | Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories | fresh6 | metadata |  |
| 2518 | 2610.29472 | 2026-10 | OmniSimulator: Aligning Small Language Models for Authentic Heterogeneous Behavior Modeling | fresh6 | metadata |  |
| 2519 | 2610.29518 | 2026-10 | Mitigating Query Shortcuts in Chain-of-Thought with Context-Aware Decoding | fresh6 | metadata |  |
| 2520 | 2610.29527 | 2026-10 | RCSD: Reinforcement and Continual Learning for Domain-Specific Speculative Decoding | fresh6 | metadata |  |
| 2521 | 2610.29727 | 2026-10 | Accept or Repair: Preserving Passage-Supported Answers in Contrastive Decoding | fresh6 | metadata |  |
| 2522 | 2610.29749 | 2026-10 | Metamodel-Guided LLM Decoding for Consistent DSL Generation | fresh6 | metadata |  |
| 2523 | 2610.29866 | 2026-10 | GeoMem-VLA: Internalizing 3D Scene Understanding into Temporal Memory for Vision-Language-Action Models | fresh6 | metadata |  |
| 2524 | 2610.29881 | 2026-10 | Expandable Modality Experts for Medical Vision-Language Learning | fresh6 | metadata |  |
| 2525 | 2610.30067 | 2026-10 | GoiBERT: Compact Vietnamese Language Models via Two-Stage Knowledge Distillation | distill | metadata |  |
| 2526 | 2610.30068 | 2026-10 | Loopholing All the Way: Language Modeling with pure Self-Conditioning | fresh6 | metadata |  |
| 2527 | 2610.30345 | 2026-10 | On the Adversarial Vulnerability of Neural Receivers with Unrolled LDPC Decoders | fresh6 | metadata |  |
| 2528 | 2610.30347 | 2026-10 | FiLM-CAM: Keyed Feature Modulation for Conditional-Access Watermarking | fresh6 | metadata |  |
| 2529 | 2610.30388 | 2026-10 | A Transformer-based Approach for Real-time Multi-agent Path Planning with Varying Initial/Final Conditions | fresh6 | metadata |  |
| 2530 | 2610.30461 | 2026-10 | Short-to-Long: Detached Features for Long-Horizon Value Learning | fresh6 | metadata |  |
| 2531 | 2610.30612 | 2026-10 | The Fusion Tax: A Diagnostic Analysis of When Hybrid Retrieval Hurts | fresh6 | metadata |  |
| 2532 | 2610.30634 | 2026-10 | FedBST: Bilateral Self-Training for Unsupervised Federated Classification | fresh6 | metadata |  |
| 2533 | 2610.30644 | 2026-10 | Speculative Acceptance Does Not Decay with Position: A Full-Length Diagnostic on Long Chain-of-Thought with In | fresh6 | metadata |  |
| 2534 | 2610.30664 | 2026-10 | Compiling Autoregressive LLM Control into Policy-Exact Parallel Inference for Hierarchical RAG | fresh6 | metadata |  |
| 2535 | 2610.30705 | 2026-10 | ULME: Predictive Coupling for Mutually Reinforcing Embedding and Language Modeling | fresh6 | metadata |  |
| 2536 | 2610.30715 | 2026-10 | Meaning Contracts: Local Semantic Geometry in Large Language Models | fresh6 | metadata |  |
| 2537 | 2610.30920 | 2026-10 | DConstrain: Compiling Context-Parameterized Transitions for Diffusion Language Model Constrained Decoding | fresh6 | metadata |  |
| 2538 | 2610.31116 | 2026-10 | A Grammar of French Civil Cassation: A Ground-Level Dataset and Tool | fresh6 | metadata |  |
| 2539 | 2610.31120 | 2026-10 | SetCommit: Coordinated Token Commitments for Few-Step Diffusion Language Model Decoding | fresh6 | metadata |  |
| 2540 | 2610.31125 | 2026-10 | Delta N-gram: Forward-Only Continual Writing into a Language Model's Native N-gram Memory | ngram | metadata |  |
| 2541 | 2610.31252 | 2026-10 | Query-Conditioned Liquid Temporal Grounding for Long-Form Audio | fresh6 | metadata |  |
| 2542 | 2610.31280 | 2026-10 | Beyond Accuracy: Disentangling Decomposition from Typed-State Quality Assurance in Multi-Agent LLM Pipelines | fresh6 | metadata |  |
| 2543 | 2610.31305 | 2026-10 | Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete G | fresh6 | metadata |  |
| 2544 | 2610.31309 | 2026-10 | Extreme Compression of Per-Layer Embeddings via Cross-Layer Latent Vector Quantization | s2cited:2612.13575 | metadata |  |
| 2545 | 2610.31434 | 2026-10 | PerMix: Anomalous sound detection by predicting the perturbation ratio of mixed samples | fresh6 | metadata |  |
| 2546 | 2610.31439 | 2026-10 | Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale | fresh6 | metadata |  |
| 2547 | 2610.31574 | 2026-10 | Rethinking Sequence Compression with Test-time Regression | fresh6 | metadata |  |
| 2548 | 2610.31576 | 2026-10 | What Makes a Good Unmasking Policy? A Controlled Study of Learned Unmasking in Diffusion Language Models | fresh6 | metadata |  |
| 2549 | 2610.31646 | 2026-10 | Low-Bit N-Gram Embeddings for Language Models | ngram | metadata |  |
| 2550 | 2610.31835 | 2026-10 | SAGE: A hybrid vision-language and geometry framework for work-zone pathway prediction under temporary traffic | fresh6 | metadata |  |
| 2551 | 2610.32001 | 2026-10 | QuantumMatterExplorer: An Autonomous Agent for the Discovery of Quantum Many-Body Phases of Matter | fresh6 | metadata |  |
| 2552 | 2610.32013 | 2026-10 | MAGIC: Margin-gated Contrastive Debiasing with Evidence Restoration for VLM Test-time Robustness Scaling | fresh6 | metadata |  |
| 2553 | 2610.32096 | 2026-10 | DELA: Learning Controllable Edits for Diffusion Language Models | fresh6 | metadata |  |
| 2554 | 2610.32193 | 2026-10 | Evidence-Grounded SLM Behavioral Prediction Architecture for Future Assistance Use | fresh6 | metadata |  |
| 2555 | 2610.32220 | 2026-10 | Angular Supervision for Visual Object Grounding in Autoregressive Vision-Language Models | fresh6 | metadata |  |
| 2556 | 2610.32256 | 2026-10 | Representation Learning via Composite Subspace Flow Matching | fresh6 | metadata |  |
| 2557 | 2610.32581 | 2026-10 | From Parameter Rebasin to Functional Transfer Across Heterogeneous Transformers | fresh6 | metadata |  |
| 2558 | 2610.32604 | 2026-10 | LLaCO: Continuous Diffusion for Large Language Models with Competition-Aware Semantic Scheduling | fresh6 | metadata |  |
| 2559 | 2610.32608 | 2026-10 | UAE GovTrust Scope Filtering Gains and Routing Failures in Bilingual Public Service Retrieval | fresh6 | metadata |  |
| 2560 | 2610.32615 | 2026-10 | Restricted isometries in finite-dimensional $\ell^p$-spaces | fresh6 | metadata |  |
| 2561 | 2610.32770 | 2026-10 | On-Policy Self-Training: Data-Free Self-Improvement in Large Language Models | fresh6 | metadata |  |
| 2562 | 2610.32881 | 2026-10 | NgramRL: Accelerating RL Post-Training for Structured Generation via Rollout-Aware N-gram Speculative Decoding | ngram,fresh6 | metadata |  |
| 2563 | 2610.32955 | 2026-10 | Measure Before You Train: Typed Decision Models vs. a Classical Baseline vs. a Generative LLM for Routing a Pe | fresh6 | metadata |  |
| 2564 | 2610.33017 | 2026-10 | AdaptTok-Indic: Script-Aware Adaptive Tokenization for Indic Languages | byte,fresh6 | metadata |  |
| 2565 | 2610.33056 | 2026-10 | Aerial-R1: Reinforcing Aerial Reasoning and Segmentation in MLLMs | fresh6 | metadata |  |
| 2566 | 2610.33318 | 2026-10 | A Deterministic Security Runtime for LLM Agents on MPI and Batch-Scheduled HPC Systems: Consensus-Governed, Ha | fresh6 | metadata |  |
| 2567 | 2610.33391 | 2026-10 | How To Build A Modern Diffusion Language Model | fresh6 | metadata |  |
| 2568 | 2610.33583 | 2026-10 | When the Weakest Language Keeps Moving: ARMOR-DP for Multilingual BabyLM | byte | metadata |  |
| 2569 | 2610.33587 | 2026-10 | Who Verifies the Verifiers? Accountable Semantic Consensus for AI-Mediated Web Information Verification | fresh6 | metadata |  |
| 2570 | 2610.33702 | 2026-10 | Seeing the Options: What Should a Visual Candidate See? | fresh6 | metadata |  |
| 2571 | 2610.33740 | 2026-10 | A Distribution-Matching Perspective on LLM Training Algorithms | distill | metadata |  |
| 2572 | 2610.33745 | 2026-10 | POD-RoPE: Rotary Position Encoding over Physical Observation Distributions for Embodied AI | pos | metadata |  |
| 2573 | 2610.33766 | 2026-10 | StateWise: Teaching Language Models to Track and Obey Evolving Constraints in Multi-Turn Dialogue | fresh6 | metadata |  |
| 2574 | 2610.33775 | 2026-10 | The Hitchhiker's Guide to System 1 Models: Fast Decision-Making Beyond LLMS | fresh6 | metadata |  |
| 2575 | 2610.33776 | 2026-10 | TriageRAG: Failure-Aware Self-Training for Adapting Retrieval-Augmented Language Models to Specialized Domains | fresh6 | metadata |  |
| 2576 | 2610.33811 | 2026-10 | Rectified Language Flow | fresh6 | metadata |  |
| 2577 | 2610.33840 | 2026-10 | Sliding Networks: A Family of Residual Structures Preserving Feature Learning and Feature Diversity | fresh6 | metadata |  |
| 2578 | 2610.34103 | 2026-10 | T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding | distill | metadata |  |
| 2579 | 2610.34124 | 2026-10 | Decision-Native Recommendation with Large Language Models | fresh6 | metadata |  |
| 2580 | 2610.34199 | 2026-10 | SRA: Selective Residual Adaptation for LLM Reasoning Enhancement | distill | metadata |  |
| 2581 | 2610.34427 | 2026-10 | ScaleRLT: Exact Log-Probabilities and Fast Deferred Rollouts for Reinforcement Learning on Looped Transformers | fresh6 | metadata |  |
| 2582 | 2610.34440 | 2026-10 | Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length | fresh6 | metadata |  |
| 2583 | 2610.34563 | 2026-10 | Recursive CLIP: Vision-Language Distillation with Looped Transformer Blocks | distill | metadata |  |
| 2584 | 2610.34582 | 2026-10 | HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget | fresh6 | metadata |  |
| 2585 | 2610.34721 | 2026-10 | Prefetch-Steered Routing: Deterministic Cache-Aware Expert Selection for Offloaded Mixture-of-Experts Decoding | fresh6 | metadata |  |
| 2586 | 2610.34729 | 2026-10 | Semantic SCL Decoding for Polar Codes | byte,fresh6 | metadata |  |
| 2587 | 2610.34875 | 2026-10 | RubriX: A Fast, Fine-Tunable Non-Autoregressive Rubric Judge | fresh6 | metadata |  |
| 2588 | 2610.34886 | 2026-10 | ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning | distill | metadata |  |
| 2589 | 2610.35201 | 2026-10 | DTCA: Denoising Token Credit Assignment for Reinforcement Learning in Diffusion Language Models | fresh6 | metadata |  |
| 2590 | 2610.35328 | 2026-10 | Constrained Decoding: Harmful or Beneficial? Revisiting Its Impact on LLM Performance | fresh6 | metadata |  |
| 2591 | 2610.35378 | 2026-10 | TransECG-SSL: Hybrid Self-Supervised Representation Learning for ECG Arrhythmia Classification | fresh6 | metadata |  |
| 2592 | 2610.35414 | 2026-10 | Unveil the Mask: Jointly-Optimized Diffusion Masked Pretraining for Appearance-Agnostic Operator Verification | fresh6 | metadata |  |
| 2593 | 2610.35804 | 2026-10 | Learning When to Commit: Schedule Distillation for Fast Diffusion Language Models | fresh6 | metadata |  |
| 2594 | 2610.35857 | 2026-10 | Do vision models know that three is three? | fresh6 | metadata |  |
| 2595 | 2610.35985 | 2026-10 | Let the Gate Decide: Per-Lookup Precision for Quantized Conditional Memory in LLMs | ngram | metadata |  |
| 2596 | 2610.36105 | 2026-10 | AGDecode: Semantic Attribute Grammar Derivatives for Safety-Constrained Decoding of Large Language Models | fresh6 | metadata |  |
| 2597 | 2610.36794 | 2026-10 | Select-TTT: Query-Conditioned Selective Fast Weight Updates for In-Place Test-Time Training | fresh6 | metadata |  |
| 2598 | 2610.36801 | 2026-10 | API-TAIL: Detecting Model Substitution in LLM APIs through Temperature-Aligned Likelihood Tails | fresh6 | metadata |  |
| 2599 | 2610.36858 | 2026-10 | Forget the Data, Keep the Capability: MoME, Switchable Unlearning for Retrieval | fresh6 | metadata |  |
| 2600 | 2610.37019 | 2026-10 | V-LUMEN: Visual Lookup Memory for Embedding Scaling in Vision-Language Models | ngram,fresh6 | metadata |  |
| 2601 | 2610.37056 | 2026-10 | Quantized Edge Inference of a Self-Supervised SAR-Optical Encoder on Commodity x86 Hardware | fresh6 | metadata |  |
| 2602 | 2610.37115 | 2026-10 | Self-Regularized Flow Language Models | fresh6 | metadata |  |
| 2603 | 2610.37157 | 2026-10 | What Survives Distillation? A Mechanistic Interpretability Study of GPT-2 and DistilGPT-2 | distill | metadata |  |
| 2604 | 2610.37214 | 2026-10 | Coherent Radio Emission from Flux Rope Mergers in 3D Relativistic Reconnection | pos | metadata |  |
| 2605 | 2610.37266 | 2026-10 | Watermark Basins: Black-Box Detection of Distilled LLMs | ngram | metadata |  |
| 2606 | 2610.37364 | 2026-10 | EmbeddingGemma 2: Unified and Efficient Multimodal Representations | cited:2612.17062 | metadata |  |
| 2607 | 2610.37729 | 2026-10 | Pooled Testing under Congestion: Operational Scaling Laws for Pool-Size Selection | small | metadata |  |
| 2608 | 2610.37903 | 2026-10 | Think Twice: The Metis-1.6 Technical Report | ngram,fresh6 | metadata |  |
| 2609 | 2610.38095 | 2026-10 | Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agent | fresh6 | metadata |  |
| 2610 | 2610.38171 | 2026-10 | B2P-Corr: Batch-to-Population Gradient Estimators for Non-Decomposable Correlation Losses | fresh6 | metadata |  |
| 2611 | 2610.38255 | 2026-10 | ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories | fresh6 | metadata |  |
| 2612 | 2610.38303 | 2026-10 | Don't Ask the LLM: Visual Token Pruning with Spectral Structure and Semantic Relevance | fresh6 | metadata |  |
| 2613 | 2610.38331 | 2026-10 | Multi-Token Prediction Done Right | fresh6 | metadata |  |
| 2614 | 2610.38336 | 2026-10 | Statutory Article Retrieval from Arabic Judicial Narratives: Family Law and Law of Evidence in Saudi Arabia | fresh6 | metadata |  |
| 2615 | 2610.38357 | 2026-10 | CSO: Refining Robotic Policies via Skill Distribution Alignment and Skill-Grained Optimization | fresh6 | metadata |  |
| 2616 | 2610.38508 | 2026-10 | SaiVLA-JEPA: Evaluating Future Latent Prediction in JEPA-Conditioned VLA Control | fresh6 | metadata |  |
| 2617 | 2610.38570 | 2026-10 | Do Audio LLMs HEAR Pain? Tracing Acoustic Evidence from Speech to Language Reasoning | fresh6 | metadata |  |
| 2618 | 2610.38788 | 2026-10 | Gold vs.~Translation: Are We Measuring Language, Knowledge, or Locality in Translated Benchmarks? | data | metadata |  |
| 2619 | 2610.38833 | 2026-10 | Discovering Jailbreaks via Curriculum of Models | data | metadata |  |
| 2620 | 2610.38855 | 2026-10 | Semantic-Assisted Joint Channel Estimation and Symbol Detection for MU-MIMO Systems | byte,fresh6 | metadata |  |
| 2621 | 2610.38968 | 2026-10 | TableTune: Measured, Self-Correcting Draft-Length Tables for Dynamic Speculative Decoding | fresh6 | metadata |  |
| 2622 | 2610.38981 | 2026-10 | Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models | fresh6 | metadata |  |
| 2623 | 2610.39056 | 2026-10 | When Does Closed-Loop Curriculum Adaptation Help GRPO? An Analysis on Countdown | data | metadata |  |
| 2624 | 2610.39117 | 2026-10 | Uncertainty-Guided Cross-Modal Alignment for Diffusion-Based IoT Intrusion Detection | fresh6 | metadata |  |
| 2625 | 2610.39214 | 2026-10 | Fast rigid rotational alignment of voxelized 3-D density maps in sliced Wasserstein distance | fresh6 | metadata |  |
| 2626 | 2610.39306 | 2026-10 | CAD-WAM: Anticipating Geometry for Text-to-CAD Generation | fresh6 | metadata |  |
| 2627 | 2610.39516 | 2026-10 | Robust LIDAR Sensor-to-Sensor Domain Generalization via Accumulated-Point Scene Completion | fresh6 | metadata |  |
| 2628 | 2610.39649 | 2026-10 | Look at Where You Think: Localization-Head Alignment for Fine-Grained Perception in Thinking VLMs | fresh6 | metadata |  |
| 2629 | 2610.39773 | 2026-10 | Quantum-Inspired Convolutional Networks for High-Resolution Pseudo-Label Generation from Multimodal Earth Obse | fresh6 | metadata |  |
| 2630 | 2610.39913 | 2026-10 | TokenRepel: Generating Diverse Image Sets Without Compromising Quality | fresh6 | metadata |  |
| 2631 | 2610.39948 | 2026-10 | UniRA: Unified Representation Alignment and Auto-Encoding for Efficient Diffusion Generation | fresh6 | metadata |  |
| 2632 | 2610.40051 | 2026-10 | Rethinking Pre-pretraining | data | metadata |  |
| 2633 | 2610.40250 | 2026-10 | Distributional Reward Calibration and Budget-Neutral Credit Assignment for Multimodal RLVR | fresh6 | metadata |  |
| 2634 | 2610.40325 | 2026-10 | How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference | fresh6 | metadata |  |
| 2635 | 2610.40394 | 2026-10 | Scaling Mathematical Proof Supervision from Structured Textbooks | data | metadata |  |
| 2636 | 2610.40613 | 2026-10 | TextSeal2: Distortion-Free LLM Watermarking with Copula Mixing and Memoryless Races | fresh6 | metadata |  |
| 2637 | 2610.40636 | 2026-10 | Probing Spatial State Representations in Visual Foundation Models | fresh6 | metadata |  |
| 2638 | 2610.40943 | 2026-10 | Kernel-based Interpolatory Methods for Context Compression of Attention Mechanisms | fresh6 | metadata |  |
| 2639 | 2610.40992 | 2026-10 | Can Personal Requirements Become Supervision for Planning? | fresh6 | metadata |  |
| 2640 | 2610.41074 | 2026-10 | Where, When, and How Many Bits? Scaling Laws for SGD with Stochastic Rounding | small | metadata |  |
| 2641 | 2610.41218 | 2026-10 | A Positional Realizability Theory of Length Generalization in Single-Head Attention | pos | metadata |  |
| 2642 | 2610.41253 | 2026-10 | POST-MIMO: Partition-Oriented Semantic Transmission for MIMO Point Cloud Delivery | fresh6 | metadata |  |
| 2643 | 2610.41296 | 2026-10 | Self-Improvement with Auxiliary Rewards: Learning from Verified Traces and Evaluating Transfer | fresh6 | metadata |  |
| 2644 | 2610.41425 | 2026-10 | How BERT-based Cross-Encoders Model Relevance in Information Retrieval? | fresh6 | metadata |  |
| 2645 | 2610.41511 | 2026-10 | Specification-Guided Generation for Large Language Models | fresh6 | metadata |  |
| 2646 | 2610.41512 | 2026-10 | Parameter-Efficient Fine-Tuning of Transformer Encoders for Audio-Image-Symbolic Music Retrieval | fresh6 | metadata |  |
| 2647 | 2610.41598 | 2026-10 | Scout-Refine-Correct: Teaching Flow Models to Refine Their Own Samples | fresh6 | metadata |  |
| 2648 | 2610.41698 | 2026-10 | Precision--Recall Trade-off on the Inference Level for LLMs in Grammatical Error Correction | fresh6 | metadata |  |
| 2649 | 2610.41751 | 2026-10 | Latent-Lens: Visual Perception in Small Language Models Through Latent Communication | fresh6 | metadata |  |
| 2650 | 2610.41785 | 2026-10 | Peeling the Matryoshka: Extracting Ontological Structure from Retrieval Embeddings | fresh6 | metadata |  |
| 2651 | 2610.41822 | 2026-10 | Trainable Vector Quantization for Large Language Models | distill | metadata |  |
| 2652 | 2610.41878 | 2026-10 | No More Import Errors: Constrained Decoding for Guaranteed Valid Imports in LLM-Generated Tests | fresh6 | metadata |  |
| 2653 | 2610.42149 | 2026-10 | Latent Reasoning in Continuous Space for Unified Multimodal Models | data | metadata |  |
| 2654 | 2611.00024 | 2026-10 | Covariance-aware Scoring: A Geometric Correction for Vision-Language Test-Time Adaptation | fresh6 | metadata |  |
| 2655 | 2611.00092 | 2026-10 | OCRia-1 Technical Report | fresh6 | metadata |  |
| 2656 | 2611.00264 | 2026-10 | KINDER: Kernel-based Independence for Fair Representation Learning via Prototype-space Erasure | fresh6 | metadata |  |
| 2657 | 2611.00464 | 2026-10 | Compression Technique Interactions in Small Language Models: A Factorial Ablation Study | fresh6 | metadata |  |
| 2658 | 2611.00573 | 2026-10 | Scaling Laws for Parameter Setting in Digitized Counterdiabatic QAOA | small | metadata |  |
| 2659 | 2611.00590 | 2026-10 | State-Aware Activation Recomputation with Replay Contracts and Selective Preservation | byte | metadata |  |
| 2660 | 2611.00737 | 2026-10 | Can Jev Improve Demonstration Retrieval for In-Context Learning? | distill | metadata |  |
| 2661 | 2611.00802 | 2026-10 | EduExplain: A Benchmark for Explanation-Set Retrieval and Storyboard Construction in Educational Explanation | fresh6 | metadata |  |
| 2662 | 2611.00877 | 2026-10 | What Breaks and What Comes Back: Capability Damage and Recovery in Depth-Pruned Small Language Models | s2cited:2612.27951 | metadata |  |
| 2663 | 2611.00892 | 2026-10 | Learning to Group and Order: Cross-Instance Self-Supervised RL for Vision-Centric MLLMs | data | metadata |  |
| 2664 | 2611.00929 | 2026-10 | Deformed Q-learning for High-Dimensional Dynamic Treatment Regimes | fresh6 | metadata |  |
| 2665 | 2611.01001 | 2026-10 | GURU: A Hierarchical Neuro-Symbolic Multi-Agent System for Verification-Aware Automation of Mission-Critical D | fresh6 | metadata |  |
| 2666 | 2611.01059 | 2026-10 | Temperature, Not Knowledge: What Recursive Self-Training and Its Remedies Do to a Language Model's Confidence | fresh6 | metadata |  |
| 2667 | 2611.01191 | 2026-10 | ArSciKids: Arabic Curriculum-Aligned Datasets for Scientific Experiment and Multiple-Choice Question Generatio | data | metadata |  |
| 2668 | 2611.01230 | 2026-10 | Reproducing INP-Former: Reconstructing Intrinsic Normal Prototypes for Industrial Anomaly Detection | fresh6 | metadata |  |
| 2669 | 2611.01283 | 2026-10 | DriftingPlanner: Drifting Generative Models for One-Step Trajectory Planning in End-to-End Autonomous Driving | fresh6 | metadata |  |
| 2670 | 2611.09957 | 2026-10 | HALMES: Knowing When to Intervene in LVLM Hallucination Mitigation | fresh6 | metadata |  |
| 2671 | 2611.12901 | 2026-10 | Rethinking in Spikes: Mitigating Hallucinations in MDLMs with Step-Aware Decoding | fresh6 | metadata |  |
| 2672 | 2611.14545 | 2026-10 | metalSPARSE: A 2:4 Semi-Structured Sparse GEMV Kernel for Apple Silicon GPUs | fresh6 | metadata |  |
| 2673 | 2611.18670 | 2026-10 | Evidence-Calibrated Selective Decoding for Reliable Visual Question Answering | fresh6 | metadata |  |
| 2674 | 2611.31256 | 2026-10 | Directly Maximizing On-policy Expected Accepted Length for Speculative Decoding | fresh6 | metadata |  |
| 2675 | 2611.31260 | 2026-10 | Capability and Interpretability of Transformers on Multi-task Recurrence | fresh6 | metadata |  |
| 2676 | 2611.34986 | 2026-10 | How to track your tangent space: the geometry of the linear representation hypothesis | fresh6 | metadata |  |
| 2677 | 2612.11744 | 2026-10 | Where Decisions End and Generation Begins: Discriminative Decision Primitives for Medical Agents | fresh6 | metadata |  |
| 2678 | 2612.19079 | 2026-10 | 1STAR: Narrative Story Structuring for Operator-Centric Interactive Video Event Retrieval System | fresh6 | metadata |  |
| 2679 | 2612.23041 | 2026-10 | Fast Decisions Like Jev: Dissecting System One Modeling for Multimodal Medical Reasoning | fresh6 | metadata |  |
| 2680 | 2612.27271 | 2026-10 | AEGIS: Adaptive, Evidence-Grounded Interactive Search for Video Moment Retrieval | fresh6 | metadata |  |
| 2681 | 2611.01491 | 2026-11 | Spectral-Convolutional Factorized Transformer for Joint Multipath Parameter Estimation: Applications to mmWave | fresh6 | metadata |  |
| 2682 | 2611.01529 | 2026-11 | AR-RRG: Anatomy-Guided Retrieval-Driven Radiology Report Generation | fresh6 | metadata |  |
| 2683 | 2611.01617 | 2026-11 | Seeing What Matters, Verifying What Pays: Load-Adaptive Speculative Decoding for Vision-Language Models | fresh6 | metadata |  |
| 2684 | 2611.01909 | 2026-11 | Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models | s2cited:2612.28608 | metadata |  |
| 2685 | 2611.01977 | 2026-11 | EvoRec: A Unified Self-Evolving Agentic Recommender with Dynamic Reflection Trees | fresh6 | metadata |  |
| 2686 | 2611.02011 | 2026-11 | MedPsy: State-of-the-Art Small Medical Language Models for Efficient Edge Deployment | data | metadata |  |
| 2687 | 2611.02041 | 2026-11 | ECGJev: Question-Conditioned Option Scoring for 12-Lead ECG Interpretation | fresh6 | metadata |  |
| 2688 | 2611.02270 | 2026-11 | Hinted Scaling Laws | small | metadata |  |
| 2689 | 2611.02278 | 2026-11 | Concise-9B: Removing the Slack from a Reasoning Model's Thinking | fresh6 | metadata |  |
| 2690 | 2611.02297 | 2026-11 | FactorSpec: Serving Exact Relational Constraints as Speculative Drafts | fresh6 | metadata |  |
| 2691 | 2611.02330 | 2026-11 | Spatial Transfusion: From Structured Spatial Scene Understanding to Generation and Editing | data | metadata |  |
| 2692 | 2611.02373 | 2026-11 | Mixed-Type Relational Database Synthesis with Graph-Prompted Language Model | fresh6 | metadata |  |
| 2693 | 2611.02457 | 2026-11 | Multi-Teacher Reasoning Distillation for LLM Recommendation with Self-Exploration | distill | metadata |  |
| 2694 | 2611.02501 | 2026-11 | SpecPilot: Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding | fresh6 | metadata |  |
| 2695 | 2611.02550 | 2026-11 | Re$^3$Rank: Listwise Reranking with Reasoning-Conditioned Retrieval Heads | fresh6 | metadata |  |
| 2696 | 2611.02651 | 2026-11 | Probe-Guided Gradient Balancing for Multimodal Learning | fresh6 | metadata |  |
| 2697 | 2611.02666 | 2026-11 | Train the Sampler You Run: Few-Step Masked Diffusion Language Models via Mixture-Likelihood Fine-Tuning | fresh6 | metadata |  |
| 2698 | 2611.02780 | 2026-11 | Breaking Temporal Evidence Myopia: Lookahead Prediction-Guided Adaptive Visual Refocusing for Interleaved Mult | fresh6 | metadata |  |
| 2699 | 2611.02810 | 2026-11 | TRIO: Task Refinement with Individual Optimization for Retrieval-Augmented Generation | data | metadata |  |
| 2700 | 2611.02817 | 2026-11 | In-context learning of solution to simple linear regression task using transformer with masked linear self-att | mech | metadata |  |
| 2701 | 2611.02926 | 2026-11 | Dispatch Control for Priority-Based, Multi-Tenant Workflows under Multi-Resource External Rate Limits | fresh6 | metadata |  |
| 2702 | 2611.03051 | 2026-11 | Unlocking Criminal Court Decisions: Flexible Information Extraction for Empirical Legal Research | fresh6 | metadata |  |
| 2703 | 2611.03119 | 2026-11 | SPATEX: Array-Flexible Multichannel-to-Multichannel Target Speech Extraction using Direction Clue | fresh6 | metadata |  |
| 2704 | 2611.03125 | 2026-11 | SurgPace: Complexity-Aware Progressive Distillation for Surgical Multimodal Large Language Models | distill,data | metadata |  |
| 2705 | 2611.03273 | 2026-11 | Pod-wise Multimodal Federated Learning for Heterogeneous IoT | fresh6 | metadata |  |
| 2706 | 2611.03298 | 2026-11 | SQLoom: Set-Contrastive Learning of Syntactic, Semantic, and Logical Dependencies for Text-to-SQL | fresh6 | metadata |  |
| 2707 | 2611.03319 | 2026-11 | TrafficInstruct: A Multi-Task Network Traffic Dataset and Benchmark for Instruction Tuning | fresh6 | metadata |  |
| 2708 | 2611.03438 | 2026-11 | Align Once to Explain: Feature Alignment for Scalable B-cosification of Foundational Vision Transformers | fresh6 | metadata |  |
| 2709 | 2611.03622 | 2026-11 | D&A: Decoupling Description and Assessment Enables VLMs as Zero-Shot Robotic Reward Models | fresh6 | metadata |  |
| 2710 | 2611.03646 | 2026-11 | EgoActionBench: Benchmarking Dense Action Captioning for Egocentric Human Videos | fresh6 | metadata |  |
| 2711 | 2611.03756 | 2026-11 | Language Models Can Benefit from Domain-Specific Inductive Biases | fresh6 | metadata |  |
| 2712 | 2611.04006 | 2026-11 | Controlling Action-Head Co-Adaptation to VLM Representation Anisotropy | fresh6 | metadata |  |
| 2713 | 2611.04042 | 2026-11 | Testing Processor Contracts in Speculative Decoding Engines | fresh6 | metadata |  |
| 2714 | 2611.04055 | 2026-11 | HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models | fresh6 | metadata |  |
| 2715 | 2611.04081 | 2026-11 | RAPID: Increasing Efficiency of Internal Distillation via Randomized Methods | fresh6 | metadata |  |
| 2716 | 2611.04152 | 2026-11 | PACT: Certifying What Is Written in Parallel Decoding of Diffusion Language Models | fresh6 | metadata |  |
| 2717 | 2611.04215 | 2026-11 | Tokenizer Myths and Where To Find Them | fresh6 | metadata |  |
| 2718 | 2611.04279 | 2026-11 | Bidirectional Centered Score Matching for Discrete Diffusion Distillation | fresh6 | metadata |  |
| 2719 | 2611.04489 | 2026-11 | Bridging CLIP with DINO: Cross-Modal Information Maximization for Online Test-Time Adaptation | fresh6 | metadata |  |
| 2720 | 2611.04671 | 2026-11 | LeanSparse: Memory-Efficient Serving for Native Sparse-Attention LLMs | s2cited:2612.15197 | metadata |  |
| 2721 | 2611.04902 | 2026-11 | Attending to Memory Writes Reduces Seed Variability in Recurrent Length Generalization | pos | metadata |  |
| 2722 | 2611.05150 | 2026-11 | What Sets the Serving Speed of Looped Language Models? Measurements and Optimizations Graded by Exactness | fresh6 | metadata |  |
| 2723 | 2611.05255 | 2026-11 | Going Deeper With Memories | byte,fresh6 | metadata |  |
| 2724 | 2611.05345 | 2026-11 | Adversarial Speculative Reasoning Improves Long Horizon Agents | fresh6 | metadata |  |
| 2725 | 2611.05565 | 2026-11 | Discarded or Unreachable? Diagnosing and Repairing Spatial Relation Failure in Vision--Language Similarity | fresh6 | metadata |  |
| 2726 | 2611.05611 | 2026-11 | Hybrid Spark: Adaptive Speculative Decoding That Lets the Content Choose the Drafter | ngram,fresh6 | metadata |  |
| 2727 | 2611.05643 | 2026-11 | Data-Efficient Scaling-Law Discovery for Recommendation Systems via Coupled Hyperparameter Scaling | small | metadata |  |
| 2728 | 2611.05652 | 2026-11 | Quantifying Trait-State Hierarchy in EEG Foundation Model and Signal Processing Embeddings | fresh6 | metadata |  |
| 2729 | 2611.05678 | 2026-11 | CLRM: Cross-Layer Relation Modeling for Audio Deepfake Detection | fresh6 | metadata |  |
| 2730 | 2611.05724 | 2026-11 | Give the Drafter a Second Chance to Guess: Parallel Reconsideration for Speculative Decoding | fresh6 | metadata |  |
| 2731 | 2611.05766 | 2026-11 | ME^2FDiff: Multiscale Expert Enhancing Feature Diffusion in Residual Network for Brain Tumor Segmentation | fresh6 | metadata |  |
| 2732 | 2611.05803 | 2026-11 | Phonological Knowledge of Chinese Characters in Language Models | fresh6 | metadata |  |
| 2733 | 2611.05871 | 2026-11 | The Invocation Bottleneck in LLM-Based Lossless Compression: What Can Be Removed and What Must Be Traded | fresh6 | metadata |  |
| 2734 | 2611.05926 | 2026-11 | Split-KV: Efficient Context Parallelism for Training Diffusion Drafters | fresh6 | metadata |  |
| 2735 | 2611.06006 | 2026-11 | Familiar letters, not related languages, let unseen languages into a shared space of meaning | byte | metadata |  |
| 2736 | 2611.06084 | 2026-11 | Shallow Encoding Emits Deep Memories | s2cited:2612.28608 | metadata |  |
| 2737 | 2611.06170 | 2026-11 | AssameseLM-E2B: An Open-Weight Assamese Language Model for Efficient Consumer-Grade Deployment | byte,fresh6 | metadata |  |
| 2738 | 2611.06270 | 2026-11 | NextGAN: Towards Simple and Scalable GAN Training for Image and Video Generation | fresh6 | metadata |  |
| 2739 | 2611.06371 | 2026-11 | Training-Free Character-Length Control in Summarization with Diffusion Language Models | fresh6 | metadata |  |
| 2740 | 2611.06377 | 2026-11 | NanoKV: High-Ratio KV Cache Compression for Autoregressive Video Generation | fresh6 | metadata |  |
| 2741 | 2611.06422 | 2026-11 | Unaligned Image Guided Denoising via Cross-modal Conditional Flow Matching | fresh6 | metadata |  |
| 2742 | 2611.06651 | 2026-11 | Efficient quantum ultraspherical transform and a well-conditioned quantum spectral method | fresh6 | metadata |  |
| 2743 | 2611.06918 | 2026-11 | From Pixels to Actions--Towards Native Vision-Language-Action Policies | fresh6 | metadata |  |
| 2744 | 2611.07069 | 2026-11 | Finite-Time Convergence and Regret Guarantees for Neural Reinforcement Learning in POMDPs | fresh6 | metadata |  |
| 2745 | 2611.07149 | 2026-11 | FastAFD: When Does Attention-FFN Disaggregation Pay on Rack-Scale NVLink? | fresh6 | metadata |  |
| 2746 | 2611.07176 | 2026-11 | VINO: Revisiting 3D Representation Learning with Volume Transformers | fresh6 | metadata |  |
| 2747 | 2611.07398 | 2026-11 | FreePath: Neural Mean Free Path for Image Dehazing | fresh6 | metadata |  |
| 2748 | 2611.07452 | 2026-11 | Understanding Self-Supervised Representation Learning for Encrypted Traffic | byte | metadata |  |
| 2749 | 2611.07542 | 2026-11 | FlashOffloading: Low-Latency KV Cache Offloading for Long-Context LLM Serving | fresh6 | metadata |  |
| 2750 | 2611.07543 | 2026-11 | OptIMerge: Optimization-Based Merging of Diffusion Models | fresh6 | metadata |  |
| 2751 | 2611.07558 | 2026-11 | SKIM: Pruning Large Language Model Agents via Selective Knowledge Informed Masking | fresh6 | metadata |  |
| 2752 | 2611.07720 | 2026-11 | Evaluating Language Model Features for Zero-Shot Time-Series Anomaly Detection Under Isolation Assumption | fresh6 | metadata |  |
| 2753 | 2611.07805 | 2026-11 | Decodability Is Not Validity: Evaluating Nuisance Sensitivity in Language Model Concept Probes | fresh6 | metadata |  |
| 2754 | 2611.07853 | 2026-11 | CANMentor: A Large-Small Model Collaboration Framework for CAN Bus Intrusion Detection | distill | metadata |  |
| 2755 | 2611.07883 | 2026-11 | InnerLogic-Surg: An Open Surgical Foundation Model via Continual Pretraining | fresh6 | metadata |  |
| 2756 | 2611.07940 | 2026-11 | CardioLM: A multilingual suite of small language models for the cardiology domain | fresh6 | metadata |  |
| 2757 | 2611.07988 | 2026-11 | Compression Through a Context Lens: Evaluating Adaptation, Quantization, and Distillation in Arabic Legal LLMs | distill | metadata |  |
| 2758 | 2611.08092 | 2026-11 | Gabor Gabor: E-Gaborformer, a Strictly Causal Speech Recognizer with Gabor-Dictionary Convolutions and Delta-R | fresh6 | metadata |  |
| 2759 | 2611.08307 | 2026-11 | Measured Coupling for Parallel Decoding in Diffusion Language Models | fresh6 | metadata |  |
| 2760 | 2611.08362 | 2026-11 | SpecCTMC: Exact Speculative Simulation of Diffusion Language Model Continuous-Time Markov Chains | fresh6 | metadata |  |
| 2761 | 2611.08403 | 2026-11 | StepBack: Step-Level Error-Localized Resampling for Efficient Test-Time Reasoning | fresh6 | metadata |  |
| 2762 | 2611.08439 | 2026-11 | Label-Wording Augmentation in a Typed-Decision Encoder: Gains on Unfamiliar Words, Not on Abbreviations or Cod | fresh6 | metadata |  |
| 2763 | 2611.08483 | 2026-11 | SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization | fresh6 | metadata |  |
| 2764 | 2611.08707 | 2026-11 | Measuring Bounded Autonomy for an LLM Decomposition Planner on a Live 5G-Core Testbed | fresh6 | metadata |  |
| 2765 | 2611.08713 | 2026-11 | ResServe: Accurate and Efficient FP4 LLM Inference with Residue Compensation | fresh6 | metadata |  |
| 2766 | 2611.08752 | 2026-11 | AttentionSwitch: Jailbreak Defense for LLMs via Joint Learning of Sparse Attention-Head Selection and Scaling | fresh6 | metadata |  |
| 2767 | 2611.08804 | 2026-11 | Generative Search and Recommendation at Shopify | fresh6 | metadata |  |
| 2768 | 2611.08879 | 2026-11 | GeoJeV: Unified Spatial Probability for Training-Free Efficient Evidence Acquisition in Ultra-High-Resolution  | fresh6 | metadata |  |
| 2769 | 2611.08892 | 2026-11 | Richness Is Not Evenness: Ordered Renyi Crossings under Self-Training | fresh6 | metadata |  |
| 2770 | 2611.09046 | 2026-11 | When Can You Trust Neural Critics? Auditing Mutual Information Estimates of Higher-Order Epistasis in Protein  | fresh6 | metadata |  |
| 2771 | 2611.09222 | 2026-11 | Khmer PFGen-Bench: Building a Judge-Free Benchmark for Open-Ended Generation in a Low-Resource Language | ngram | metadata |  |
| 2772 | 2611.09233 | 2026-11 | Cross-Layer TopK: Dynamically Allocating Sparsity Across Layers in Transcoders | fresh6 | metadata |  |
| 2773 | 2611.09239 | 2026-11 | DUET: Dual-Sparse Inference for Block Diffusion Language Models | fresh6 | metadata |  |
| 2774 | 2611.09252 | 2026-11 | Rethinking MoE Load Balancing as Feedback Control | data,fresh6 | metadata |  |
| 2775 | 2611.09466 | 2026-11 | Symmetry Breaking over Multiway Channels | fresh6 | metadata |  |
| 2776 | 2611.09491 | 2026-11 | An Effective Spoken Language Understanding Approach Leveraging Query-Adaptive Intent Detection | fresh6 | metadata |  |
| 2777 | 2611.09554 | 2026-11 | Query-Guided RoPE Modulation for Lost-in-the-Middle Mitigation in Long-Context LLMs | pos | metadata |  |
| 2778 | 2611.09560 | 2026-11 | Solver-Free Decision-Focused Learning via Neural Optimization Layers for Edge Selection | fresh6 | metadata |  |
| 2779 | 2611.09655 | 2026-11 | Decoupled Mode Connectivity for Base-to-Novel Generalization in Vision-Language Models | fresh6 | metadata |  |
| 2780 | 2611.09818 | 2026-11 | Generative Latent Priors for Interpreting and Steering Protein Language Models | fresh6 | metadata |  |
| 2781 | 2611.09987 | 2026-11 | Stochastic Deep Supervision for Gallery-Consistent Early-Exit Face Recognition | fresh6 | metadata |  |
| 2782 | 2611.10096 | 2026-11 | Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems | byte | metadata |  |
| 2783 | 2611.10162 | 2026-11 | M5-TTS: A Mini-Scale Multilingual and Multi-Dialect Text-to-Speech Language Model with Multi-Token Prediction | fresh6 | metadata |  |
| 2784 | 2611.10175 | 2026-11 | ASCENT: Scale-Complementary External State for Frozen Long-Context Language Models | fresh6 | metadata |  |
| 2785 | 2611.10192 | 2026-11 | Lightweight Neural Prediction for MDCT-Based Perceptual Audio Coding | fresh6 | metadata |  |
| 2786 | 2611.10209 | 2026-11 | Compact Greek Language Models from Scratch: Pretraining 500M- and 1B-Parameter Decoder-Only Transformers | byte,fresh6 | metadata |  |
| 2787 | 2611.10258 | 2026-11 | Beyond the Prompt: Leveraging Pre-Decoding States for Jailbreak Detection in dLLMs | fresh6 | metadata |  |
| 2788 | 2611.10285 | 2026-11 | FAIDER: Fairness-Aware Item-Level Decoding for Large Language Model Recommenders | fresh6 | metadata |  |
| 2789 | 2611.10357 | 2026-11 | LEGIT: Live Eligibility Gating over Identifier Tries for Constrained Decoding of Heterogeneous Pages | fresh6 | metadata |  |
| 2790 | 2611.10369 | 2026-11 | FEROM: Frontier Endogenous Reveal-Order Marginal Policy Optimization for Masked Diffusion LMs | fresh6 | metadata |  |
| 2791 | 2611.10453 | 2026-11 | BunshinRL: Whole-Workspace Forking for Agentic Reinforcement Learning Rollouts | fresh6 | metadata |  |
| 2792 | 2611.10632 | 2026-11 | Latent-WAM++: Shaping World and Action Representations for End-to-End Autonomous Driving | fresh6 | metadata |  |
| 2793 | 2611.10646 | 2026-11 | On the Geometric Bottlenecks of Cross-Lingual Knowledge Editing | fresh6 | metadata |  |
| 2794 | 2611.10835 | 2026-11 | Status of Accelerator Automation in the Community: Classification, Survey Results, and the Role of AI and Mach | fresh6 | metadata |  |
| 2795 | 2611.10873 | 2026-11 | BRAT: Bounded Residual-Aligned Training for Stable Multi-Pass LLM Post-Training | fresh6 | metadata |  |
| 2796 | 2611.10908 | 2026-11 | Beyond Real or Fake: A Dual-Channel Authenticity and Reasoning Protocol for Photographic Assessment | fresh6 | metadata |  |
| 2797 | 2611.10949 | 2026-11 | Explicitly capturing demonstrator multi-modality for distillation into diffusion policies | fresh6 | metadata |  |
| 2798 | 2611.11010 | 2026-11 | Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion | fresh6 | metadata |  |
| 2799 | 2611.11024 | 2026-11 | Phase-Conditioned Reward Shaping for Token-Efficient LLM Reasoning | fresh6 | metadata |  |
| 2800 | 2611.11031 | 2026-11 | Hybrid Product Search Without the Copy: Lexical, Semantic and Filtered Retrieval Served Directly from a Data L | fresh6 | metadata |  |
| 2801 | 2611.11108 | 2026-11 | Evaluating generative samplers for lattice field theory by scale | fresh6 | metadata |  |
| 2802 | 2611.11232 | 2026-11 | TLRS-DPO: Token-Level Risk Scoring for Better Direct Preference Optimization | data | metadata |  |
| 2803 | 2611.11320 | 2026-11 | Beyond Similarity Entropy: A Rank-Guided Data-Free Quantization Framework for Vision Transformers | fresh6 | metadata |  |
| 2804 | 2611.11399 | 2026-11 | RoCoMark: Robust Code Watermarking Against LLM-Based Functionality-Preserving Rewriting Attacks | distill | metadata |  |
| 2805 | 2611.11480 | 2026-11 | Beyond Ranking: Are Decision Models Calibrated Relevance Scorers? | fresh6 | metadata |  |
| 2806 | 2611.11525 | 2026-11 | Boundary Mass in Feature Space as a Label-Budget Diagnostic for Representations | fresh6 | metadata |  |
| 2807 | 2611.11531 | 2026-11 | Probing Transformer Representations Layer by Layer, Module by Module | fresh6 | metadata |  |
| 2808 | 2611.11551 | 2026-11 | When Should Diffusion Language Models Reconsider Their Commitments? | fresh6 | metadata |  |
| 2809 | 2611.11598 | 2026-11 | Perturbing Inputs Improves Pretraining Distillation | distill | metadata |  |
| 2810 | 2611.11644 | 2026-11 | MICE: Multi-animal Interaction Context Encoder - A Hierarchical Foundation Model for Mouse Behavior | fresh6 | metadata |  |
| 2811 | 2611.11820 | 2026-11 | Exploiting Native Hardware Heterogeneity: Custom GPSIMD Operators for Accelerating Emerging LLM Memory on AWS  | ngram | metadata |  |
| 2812 | 2611.11838 | 2026-11 | Improving Confidence Estimation in Language Models with Linear Representations of Ambiguity | fresh6 | metadata |  |
| 2813 | 2611.11856 | 2026-11 | DeltaForge: A Post-hoc Mixture-of-Experts VLA for Multi-Domain Autonomous Driving | fresh6 | metadata |  |
| 2814 | 2611.12296 | 2026-11 | RecoGEM: A Serving System for Production-Scale Generative Recommendation | fresh6 | metadata |  |
| 2815 | 2611.12356 | 2026-11 | DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees | ngram,fresh6 | metadata |  |
| 2816 | 2611.12538 | 2026-11 | Language Defaults Before Content: A Causal Layer Map of Multilingual Generation | fresh6 | metadata |  |
| 2817 | 2611.12663 | 2026-11 | Multi-objective Markov Decision Process: Set-valued Bellman's principle and fixed point perspective | fresh6 | metadata |  |
| 2818 | 2611.12731 | 2026-11 | NIFT-SQL: Customer-Supervised Table Scoring for Enterprise Text-to-SQL Retrieval | fresh6 | metadata |  |
| 2819 | 2611.12869 | 2026-11 | Where Does Alignment Emerge and What Does It Mean? A Closer Look at the Platonic Representation Hypothesis | fresh6 | metadata |  |
| 2820 | 2611.12998 | 2026-11 | Linear Probes to Bayesian Manifolds: Geometry of Arithmetic in Large Language Models | fresh6 | metadata |  |
| 2821 | 2611.13004 | 2026-11 | G-STAR: Group-Scaled Token Capacity for Deeply Compressed Autoregressive Generation | fresh6 | metadata |  |
| 2822 | 2611.13006 | 2026-11 | Medical vision-language models keep reporting lesions that have been erased from the image | fresh6 | metadata |  |
| 2823 | 2611.13057 | 2026-11 | Continuous-Time Set-Transformers for Asynchronous WiFi-IMU Indoor Localization | fresh6 | metadata |  |
| 2824 | 2611.13059 | 2026-11 | A Multi-Word Tokenizer for 204 Languages That Needs Fewer Tokens Than GPT-4o's, Including on English | byte | metadata |  |
| 2825 | 2611.13127 | 2026-11 | Activation-Guided Graph Retrieval for Cognitive Memory Reconstruction in Language Model Systems | fresh6 | metadata |  |
| 2826 | 2611.13137 | 2026-11 | Byzantine-Robust Muon: Resilient Momentum Orthogonalization for Distributed Learning | byte,fresh6 | metadata |  |
| 2827 | 2611.13188 | 2026-11 | One-Sided Expert-Parallel All-to-All for Mixture-of-Experts Inference over NVLink | fresh6 | metadata |  |
| 2828 | 2611.13334 | 2026-11 | Disentangling Multimodal Rotary Positional Embedding in Vision-Language Models | pos | metadata |  |
| 2829 | 2611.13378 | 2026-11 | Looping Deeper Without Growing the KV Cache: Recurrent Depth for Causal Encoder-Decoders | fresh6 | metadata |  |
| 2830 | 2611.13413 | 2026-11 | Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines | ngram | metadata |  |
| 2831 | 2611.13442 | 2026-11 | ForeSpark: Joint Draft and Verification Budget Scheduling for Parallel Speculative Decoding | fresh6 | metadata |  |
| 2832 | 2611.13523 | 2026-11 | Parallel Broyden Methods for Efficiently Evaluating Nonlinear State Space Models | fresh6 | metadata |  |
| 2833 | 2611.13536 | 2026-11 | Adaptive catalyst discovery emerges from composable scientific intelligence | fresh6 | metadata |  |
| 2834 | 2611.13539 | 2026-11 | Exploiting Feature-invariant Scaling Laws for Efficient A/B Experimentation in Recommendation Systems | small | metadata |  |
| 2835 | 2611.13609 | 2026-11 | Post-OCR Correction of Mixed-Script Uzbek Text: Byte-Level ByT5 with an Empirical Homoglyph Noise Matrix | byte | metadata |  |
| 2836 | 2611.13627 | 2026-11 | Curriculum proof repair with learned counterexamples | data | metadata |  |
| 2837 | 2611.13675 | 2026-11 | OpticalRAG: Pixel-Space Compression for Token-Efficient Retrieval-Augmented Generation | fresh6 | metadata |  |
| 2838 | 2611.13689 | 2026-11 | Walrus Technical Report | data | metadata |  |
| 2839 | 2611.13744 | 2026-11 | Do Language Models Feel the Sentiment? Investigating Emotion Vectors | fresh6 | metadata |  |
| 2840 | 2611.13955 | 2026-11 | RB-LDC: Redundancy-Balanced Latent Coding for Noise-Robust Diffusion Latents | fresh6 | metadata |  |
| 2841 | 2611.13990 | 2026-11 | On the information rate of phones, syllables and words | ngram | metadata |  |
| 2842 | 2611.14083 | 2026-11 | Sable: A Small-Field Sumcheck Argument for Bit-Exact Inference of Large Language Models | fresh6 | metadata |  |
| 2843 | 2611.14100 | 2026-11 | Sckwoky at SHROOM-Visions: Character-Level Hallucination-Span Detection in Image-Conditioned VLMs via Dual-Pro | fresh6 | metadata |  |
| 2844 | 2611.14246 | 2026-11 | SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving | s2cited:2612.28608 | metadata |  |
| 2845 | 2611.14255 | 2026-11 | Simulation-Based Inference on EMRI Frequency Tracks: Harmonic Identification and Parameter Constraints from Se | fresh6 | metadata |  |
| 2846 | 2611.14387 | 2026-11 | Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models | fresh6 | metadata |  |
| 2847 | 2611.14459 | 2026-11 | When does text encoding matter for language modeling? | byte,fresh6 | metadata |  |
| 2848 | 2611.14774 | 2026-11 | An LLM Is All You Need: Data-Efficient Adaptation to Full-Duplex, Word-Level Spoken Dialogue | data,fresh6 | metadata |  |
| 2849 | 2611.14869 | 2026-11 | Talagrand's Convolution Bound for Tensor Powers of Finite-State Markov Semigroups | fresh6 | metadata |  |
| 2850 | 2611.15029 | 2026-11 | Mask-Pattern Position Augmentation: Training-Free Long-Context Extrapolation for Diffusion LLMs | fresh6 | metadata |  |
| 2851 | 2611.15046 | 2026-11 | Prototypes of the Mind: A Unified Framework for Probing the Visual Brain | fresh6 | metadata |  |
| 2852 | 2611.15118 | 2026-11 | Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents | s2cited:2612.04520 | metadata |  |
| 2853 | 2611.15234 | 2026-11 | Schedule-Calibrated Commitment Order in Blockwise Masked Diffusion Language Models | fresh6 | metadata |  |
| 2854 | 2611.15238 | 2026-11 | Towards Robust Vision-Language Reasoning: A Multi-Stage Optimization Pipeline with Masked Diffusion Model | fresh6 | metadata |  |
| 2855 | 2611.15250 | 2026-11 | Multi-head Quantum Neural Networks: Replacing Transformer Blocks with NISQ Modules inside a 30-Billion-Paramet | fresh6 | metadata |  |
| 2856 | 2611.15271 | 2026-11 | MoE Pretraining:Parallelism Layout Changes the Model, Not Quality | fresh6 | metadata |  |
| 2857 | 2611.15362 | 2026-11 | JEV-VAD: Efficient Semantic Endpointing via Task-First Conditioning and Decoder-Prefix Pruning | fresh6 | metadata |  |
| 2858 | 2611.15587 | 2026-11 | VWEN: A Curated Small Language Model for Vietnamese Paraphrasing | fresh6 | metadata |  |
| 2859 | 2611.15764 | 2026-11 | AIFR: Adaptive Identity Feature Recovery for Diffusion-Based Makeup and Anime Portraits | fresh6 | metadata |  |
| 2860 | 2611.15778 | 2026-11 | From Link Prediction to Linear Community Detection: A Finite-Sample Guarantee for Graph Pretraining | fresh6 | metadata |  |
| 2861 | 2611.15968 | 2026-11 | DuoJEPA: Cross-Modal Translation Between Unaligned Self-Supervised Embedding Spaces | fresh6 | metadata |  |
| 2862 | 2611.16265 | 2026-11 | Rectified Looped Transformer | fresh6 | metadata |  |
| 2863 | 2611.16414 | 2026-11 | Small Language Models for Inference-Capability Routing: Effects of Model Capacity and Prompt Optimization on D | fresh6 | metadata |  |
| 2864 | 2611.16488 | 2026-11 | Active Learning of Approximate LLM Ranking for Energy-Efficient Retrieval of Long Queries | fresh6 | metadata |  |
| 2865 | 2611.16714 | 2026-11 | Towards Green Text Generation: Memory-Based Speculative Decoding | fresh6 | metadata |  |
| 2866 | 2611.16736 | 2026-11 | On the Difficulty of Sequence-Level Supervised Learning for Autoregressive Language Models | fresh6 | metadata |  |
| 2867 | 2611.16843 | 2026-11 | Shortcuts or Memorisation? Revisiting Data Corruption in Natural Language Understanding with Large Language Mo | ngram,fresh6 | metadata |  |
| 2868 | 2611.16956 | 2026-11 | Lara Mini Base: Language Diversity as a Resource, Not a Trade-off | fresh6 | metadata |  |
| 2869 | 2611.17184 | 2026-11 | Omakase: Execution Congestion Control through Conflict-Graph Integration in Multi-Proposer Blockchain | fresh6 | metadata |  |
| 2870 | 2611.17235 | 2026-11 | Al-Ghasali: A Computational Framework for Simulating Islamic Jurisprudential Rulings via Finite State Automata | fresh6 | metadata |  |
| 2871 | 2611.17324 | 2026-11 | K2V: Generative Keyframing For Physically Plausible Video Generation | fresh6 | metadata |  |
| 2872 | 2611.17336 | 2026-11 | Back to Pixels: Lifting Latent Video Diffusion into Pixel Space | fresh6 | metadata |  |
| 2873 | 2611.17438 | 2026-11 | Real-Time Diffusion Relighting as a Neural Sensor: Closing the Low-Light Domain Gap for Robotic Perception | fresh6 | metadata |  |
| 2874 | 2611.17564 | 2026-11 | AI-Voyager: A Public-Interest System for Human-AI Civic Reasoning to Contest and Shape the Rules That Govern A | fresh6 | metadata |  |
| 2875 | 2611.17754 | 2026-11 | See Every Block Once: Variance-Reduced Post-Training for Masked Diffusion Language Models | fresh6 | metadata |  |
| 2876 | 2611.17772 | 2026-11 | Antidistillation is Cheap: Lightweight Distillation-Resistance via Stylistic Corruption | distill | metadata |  |
| 2877 | 2611.17814 | 2026-11 | G-CAST: Governed Continual Self-Training for E-Commerce Agents under Evolving Demands | fresh6 | metadata |  |
| 2878 | 2611.17831 | 2026-11 | V-JEPA-LM: Video-Language Models That Read Dynamics Beyond Static, Text-Aligned Representations | fresh6 | metadata |  |
| 2879 | 2611.17862 | 2026-11 | FlexCast: Flexible Context Learning for Time Series Foundation Models | fresh6 | metadata |  |
| 2880 | 2611.17867 | 2026-11 | UltraBERT-JEV: Encoder models for System One Applications | fresh6 | metadata |  |
| 2881 | 2611.17886 | 2026-11 | Quantum Graph Neural Networks: Architectures, Trainability, and Applications | fresh6 | metadata |  |
| 2882 | 2611.18026 | 2026-11 | A Generalizable Approach to Safety-Aware Robotic Behavior Planning with an Explicit Constraint Space | fresh6 | metadata |  |
| 2883 | 2611.18113 | 2026-11 | Folding Language Models into Themselves | distill | metadata |  |
| 2884 | 2611.18319 | 2026-11 | Learning Word-Level Explanations of Text Reuse in Latin Literature with Little Annotation | fresh6 | metadata |  |
| 2885 | 2611.18482 | 2026-11 | MMFlash: Faster Speculative Decoding for Vision-Language Models | fresh6 | metadata |  |
| 2886 | 2611.18846 | 2026-11 | Multi-Assay Antibody Developability Prediction with Shared Structure-Language Representations | fresh6 | metadata |  |
| 2887 | 2611.18924 | 2026-11 | Dependable Voice Command for Multi-UAV Swarms Using Small Language Models | fresh6 | metadata |  |
| 2888 | 2611.18933 | 2026-11 | Geometrically Disentangling Concept Learning from the Language Modeling Loss | fresh6 | metadata |  |
| 2889 | 2611.18963 | 2026-11 | SpecRelay: Amortize or Avoid the Round Trip in Edge-Cloud Speculative Decoding | fresh6 | metadata |  |
| 2890 | 2611.19032 | 2026-11 | A Multigrid Finite State Projection Algorithm For The Solution Of The Reaction-Diffusion Master Equation | fresh6 | metadata |  |
| 2891 | 2611.19085 | 2026-11 | DynaDFlash: Dynamic Feature Projection for Block Diffusion Speculators | fresh6 | metadata |  |
| 2892 | 2611.19127 | 2026-11 | Empowering Masked Diffusion Models to Self-Correct with Leave-One-Out Transformers | fresh6 | metadata |  |
| 2893 | 2611.19292 | 2026-11 | Zero-Shot Weight-Space Programming for Prediction and Classification of Target Variables in Structured Dataset | fresh6 | metadata |  |
| 2894 | 2611.19345 | 2026-11 | Information Limits of Replay-Free Recurrent State Migration | fresh6 | metadata |  |
| 2895 | 2611.19418 | 2026-11 | Real-World End-to-End Product Entity Resolution | fresh6 | metadata |  |
| 2896 | 2611.19455 | 2026-11 | Text Speeding Itself Up: Recency and Restraint in Session-Local Drafting | fresh6 | metadata |  |
| 2897 | 2611.19609 | 2026-11 | Before the Word: Name Information in Description-Derived States of Small Language Models, With and Without Nam | fresh6 | metadata |  |
| 2898 | 2611.19649 | 2026-11 | LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers | s2cited:2612.11533 | metadata |  |
| 2899 | 2611.19663 | 2026-11 | When AI Agents Should Repair, Replan, or Abandon: A Threshold Theory of Plan Commitment | fresh6 | metadata |  |
| 2900 | 2611.19742 | 2026-11 | Exploration of Reinforcement Learning in Generative Recommendation Models | fresh6 | metadata |  |
| 2901 | 2611.19769 | 2026-11 | Moderate deviations for semilinear stochastic evolution equations in fast Markovian environments | fresh6 | metadata |  |
| 2902 | 2611.19786 | 2026-11 | Fine-Grained RLAIF for Visual Safety: Learning to Zoom into Hazards for Multimodal Safety Alignment | fresh6 | metadata |  |
| 2903 | 2611.19800 | 2026-11 | Multi-Branch Transformer | fresh6 | metadata |  |
| 2904 | 2611.19827 | 2026-11 | When Does Reusing Layers Help Multimodal Embeddings? | fresh6 | metadata |  |
| 2905 | 2611.19862 | 2026-11 | Bioformer-RetroMAE: retrieval-oriented pretraining of a compact biomedical language model for literature searc | fresh6 | metadata |  |
| 2906 | 2611.20145 | 2026-11 | Rank, Don't Regress: A 279M Text Ranker Beats 2B and 7B VLMs on Referential Urdu GUI Grounding | fresh6 | metadata |  |
| 2907 | 2611.20254 | 2026-11 | VoxMel TTS Technical Report | byte,fresh6 | metadata |  |
| 2908 | 2611.20351 | 2026-11 | BlockAlign: Preference Optimization for Trajectory-Distilled Video Generation | fresh6 | metadata |  |
| 2909 | 2611.20371 | 2026-11 | Pretty Linear Liars: Unregularized Probes Favor Intervention-Unfaithful Features | fresh6 | metadata |  |
| 2910 | 2611.20409 | 2026-11 | Integrated GPU Core for Mamba-3 | long | metadata |  |
| 2911 | 2611.20415 | 2026-11 | Augmenting Pretrained Language Models with N-gram Embeddings through Incremental Training | ngram | metadata |  |
| 2912 | 2611.20458 | 2026-11 | VISTA: A Framework for Vision-Informed Semantic Traffic Awareness | fresh6 | metadata |  |
| 2913 | 2611.20524 | 2026-11 | GaugeRoPE: RoPE-Compatible Executable Latent Attention | pos | metadata |  |
| 2914 | 2611.20564 | 2026-11 | Strict Capabilities with a PNVI Escape Hatch | byte | metadata |  |
| 2915 | 2611.20565 | 2026-11 | Memory-Efficient Speculative Decoding with Quantized Draft KV Cache | fresh6 | metadata |  |
| 2916 | 2611.20608 | 2026-11 | Same Papers, Different Verdicts: Tracing Version Drift in LLM Peer Review | fresh6 | metadata |  |
| 2917 | 2611.20612 | 2026-11 | Learning Design Taste through Verifiable Synthetic Environments and Agentic Reinforcement Learning | data | metadata |  |
| 2918 | 2611.20630 | 2026-11 | Progressive Layer-wise Supervision: Deep-to-Shallow Supervision Annealing for Efficient and Robust Speech Deep | fresh6 | metadata |  |
| 2919 | 2611.20705 | 2026-11 | Colours and Flavours: ropes and colour reconnection as string multiplets | pos | metadata |  |
| 2920 | 2611.20726 | 2026-11 | PEETS: Preference-aware Embeddings with Explicit Tree Structure for Auxiliary Product Bundling | fresh6 | metadata |  |
| 2921 | 2611.20736 | 2026-11 | GainCtrl: Predicting Remaining Gains for Efficient LLM Agent Execution | fresh6 | metadata |  |
| 2922 | 2611.20787 | 2026-11 | PhaseCLIP: Phase-Aware Frequency-Domain Adaptation of Vision-Language Models for Few-Shot Remote-Sensing Class | fresh6 | metadata |  |
| 2923 | 2611.20893 | 2026-11 | Disaggregated LLM Inference in Space: A Communication Feasibility Study | fresh6 | metadata |  |
| 2924 | 2611.20897 | 2026-11 | Certified, Not Explained: Exact Token Erasure in Gated Vision State Space Models | fresh6 | metadata |  |
| 2925 | 2611.20969 | 2026-11 | AutoDiDact: Input Reduction over Inferred Structure | byte | metadata |  |
| 2926 | 2611.21003 | 2026-11 | K2-Horizon: A Frontier Fleet of Open Source Language Models | fresh6 | metadata |  |
| 2927 | 2611.21179 | 2026-11 | Learning to Clear Peer-to-Peer Energy Markets | fresh6 | metadata |  |
| 2928 | 2611.21208 | 2026-11 | Validating LLM-Based Essay Scorers: A Comparative Analysis in Critical Online Reasoning in Medical Education | fresh6 | metadata |  |
| 2929 | 2611.21486 | 2026-11 | Differentiable Exact Learning | fresh6 | metadata |  |
| 2930 | 2611.21563 | 2026-11 | Wildfire-SSR: Geolocation-Aware Multimodal Fusion for Structure-Level Wildfire Risk Assessment | fresh6 | metadata |  |
| 2931 | 2611.21775 | 2026-11 | Rule-based curation and validation in batch fermentation of a genome-scale metabolic model of the mycoprotein  | fresh6 | metadata |  |
| 2932 | 2611.21839 | 2026-11 | VisHead-Spec: Head-Routed Visual Attention for Multimodal Speculative Decoding | fresh6 | metadata |  |
| 2933 | 2611.21852 | 2026-11 | The Hidden Cost of MoE Diffusion Decoding: Profiling and Fixing the Sampler | fresh6 | metadata |  |
| 2934 | 2611.21923 | 2026-11 | Wrong Input, Wrong Threshold: Re-evaluating Adversarial Facial Privacy | fresh6 | metadata |  |
| 2935 | 2611.21925 | 2026-11 | DNeo: Your Parallel Draft Model Needs Better Target Feature Encoding | fresh6 | metadata |  |
| 2936 | 2611.21955 | 2026-11 | SCAN: Site-Aware Collaborative Privacy-Preserving Adaptation of Vision-Language Models for Neurological Diseas | fresh6 | metadata |  |
| 2937 | 2611.21979 | 2026-11 | Laplacian Eigenvectors of Generically Weighted Graphs Have Pairwise Distinct Coordinates | fresh6 | metadata |  |
| 2938 | 2611.22039 | 2026-11 | RLDE: A Reinforcement Learning Framework for Interpretable Iterative Document Editing | fresh6 | metadata |  |
| 2939 | 2611.22076 | 2026-11 | Segmentation-Guided Direct Capacity Estimation of Rooftop Photovoltaics from Aerial Imagery | fresh6 | metadata |  |
| 2940 | 2611.22077 | 2026-11 | ReLAP: Latent Action Pretraining through Recurrent Video Prediction in JEPA Space | fresh6 | metadata |  |
| 2941 | 2611.22098 | 2026-11 | Every Measurement, Every Direction, All at Once: Multimodal Flow Matching for Molecules and Spectra | fresh6 | metadata |  |
| 2942 | 2611.22115 | 2026-11 | TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks | fresh6 | metadata |  |
| 2943 | 2611.22117 | 2026-11 | RetiDual-Select: Reliability-Aware Specialist-Generalist Routing for Retinal OCT under Image-Quality Shift | fresh6 | metadata |  |
| 2944 | 2611.22140 | 2026-11 | Synthetic Crystal Data Generation for Diffusion Pretraining in Material Property Prediction | fresh6 | metadata |  |
| 2945 | 2611.22191 | 2026-11 | RISA: Recoverable Sparse Attention for Block-Diffusion Language Models | fresh6 | metadata |  |
| 2946 | 2611.22234 | 2026-11 | The Fragility of Reasoning-Importance Attribution for Pruning Language Models | fresh6 | metadata |  |
| 2947 | 2611.22280 | 2026-11 | XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools | long | metadata |  |
| 2948 | 2611.22287 | 2026-11 | Decoding Without a Decoder: Direct Pixel Prediction from Diffusion Transformers | fresh6 | metadata |  |
| 2949 | 2611.22310 | 2026-11 | EviDARL: Evidence-Centric Dual-Agent Reasoning via Alternating Reinforcement Learning for Multi-Table Question | long | metadata |  |
| 2950 | 2611.22392 | 2026-11 | Deal With It: On Better Schedules for Listwise Reranking | fresh6 | metadata |  |
| 2951 | 2611.22425 | 2026-11 | LMMR: Learned Multigranular Memory Retrieval for Small Language Model Agents | fresh6 | metadata |  |
| 2952 | 2611.22446 | 2026-11 | As Student Rollouts Continue, Visual Backdoors Keep Growing | distill | metadata |  |
| 2953 | 2611.22541 | 2026-11 | From Perception to Simulation: Unveiling and Empowering Mental Spatial Dynamics in MLLMs | data | metadata |  |
| 2954 | 2611.22556 | 2026-11 | Strong Fused Performance Can Mask Branch Collapse in a Dual-View Heart-Sound Classifier: A Three-Part Diagnost | fresh6 | metadata |  |
| 2955 | 2611.22564 | 2026-11 | Lost in Read-out: Locating the Image Quality Gap in Vision-Language Models with a Closed-Form Edit | fresh6 | metadata |  |
| 2956 | 2611.22576 | 2026-11 | ReMaRL: Learning to Unmask and Remask in Frozen Diffusion Language Models | fresh6 | metadata |  |
| 2957 | 2611.22591 | 2026-11 | PACT: Plan-Action Consistency Training by Preserving Correct Plans and Repairing Actions in GUI Agents | fresh6 | metadata |  |
| 2958 | 2611.22666 | 2026-11 | VSpark: Speculative Decoding for Autoregressive Vision-Language-Action Models | fresh6 | metadata |  |
| 2959 | 2611.22715 | 2026-11 | TRAIL-IRL: Crossed Reward-Temperature Mixtures for Unlabeled Trajectory Clustering | fresh6 | metadata |  |
| 2960 | 2611.22746 | 2026-11 | LaFlash: Capacity-Driven Acceleration for Coding Agent Workflows via QLC-HBF | long | metadata |  |
| 2961 | 2611.22842 | 2026-11 | SilverSpoon-KD: A General-Purpose Toolkit for Knowledge Distillation | distill | metadata |  |
| 2962 | 2611.22896 | 2026-11 | Impact of Pretraining Length, Model Size, and Annotation Budget on Downstream Clinical Tasks of Foundation Mod | fresh6 | metadata |  |
| 2963 | 2611.23074 | 2026-11 | Runtime Verification of Multiple Natural Language Criteria for Agent Governance | fresh6 | metadata |  |
| 2964 | 2611.23093 | 2026-11 | What's in a Tree ? Hierarchical $n$-gram models as controlled approximators of language | ngram | metadata |  |
| 2965 | 2611.23229 | 2026-11 | Ambient LLMs: Data-Efficient Supervised Fine-tuning via Temperature Matching | distill | metadata |  |
| 2966 | 2611.23339 | 2026-11 | Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference | fresh6 | metadata |  |
| 2967 | 2611.23359 | 2026-11 | Prioritize, Don't Decide: What We Learned Auditing a Deployed Human-in-the-Loop CV Sorter | fresh6 | metadata |  |
| 2968 | 2611.23386 | 2026-11 | Chorus: Shared N-gram Embeddings with Layer-wise Adaptation | ngram,fresh6 | metadata |  |
| 2969 | 2611.23463 | 2026-11 | FACT: Fixed-Budget Allocation and Cross-Step Training for Speculative Decoding | fresh6 | metadata |  |
| 2970 | 2611.23633 | 2026-11 | Option-GRPO: Hierarchical RL Against AI Slop in Code Generation for Unseen SDKs | data | metadata |  |
| 2971 | 2611.23674 | 2026-11 | Learning What to Degrade: A Recoverability-Aware Curriculum for Reliable Smart-Glasses Super-Resolution | data | metadata |  |
| 2972 | 2611.23684 | 2026-11 | Variable Length Diffuse Everything: Arbitrary Length Generative Modeling on Arbitrary State Spaces | pos | metadata |  |
| 2973 | 2611.23725 | 2026-11 | XANES-Guided Molecular Structure Generation via Conditional Diffusion and Forward Spectral Prediction | fresh6 | metadata |  |
| 2974 | 2611.23832 | 2026-11 | A System 1 Decision Model for Medical Multiple-Choice Questions Built on Frozen Language Models | fresh6 | metadata |  |
| 2975 | 2611.23835 | 2026-11 | NarrowSpec: Draft Hidden Width Need Not Match the Target in Speculative Decoding | fresh6 | metadata |  |
| 2976 | 2611.23910 | 2026-11 | MLE Agents: Autonomous ML Engineering in Large-scale Recommendation Systems | fresh6 | metadata |  |
| 2977 | 2611.24059 | 2026-11 | Replay, Don't Resample: Off-Policy Consolidation of Long-Horizon RL Experts | data | metadata |  |
| 2978 | 2611.24240 | 2026-11 | ViLFlow: Parallel Vision-Language Generation with Continuous Latent Flows | fresh6 | metadata |  |
| 2979 | 2611.24301 | 2026-11 | LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers | long,fresh6 | metadata |  |
| 2980 | 2611.24323 | 2026-11 | RespCCT and FreqCCT: Compact, Explainable and Cost-Aware Convolutional Transformers for Multi-Class Respirator | fresh6 | metadata |  |
| 2981 | 2611.24353 | 2026-11 | When Figures Disagree with Text: Evaluating Autonomous Visual Evidence Verification in Scientific Papers | fresh6 | metadata |  |
| 2982 | 2611.24445 | 2026-11 | Retroactive Concept Bottleneck Models for Exemplar-Free Class-Incremental Learning | fresh6 | metadata |  |
| 2983 | 2611.24518 | 2026-11 | Towards Online Adaptive LLM-based Semantic Filtering | fresh6 | metadata |  |
| 2984 | 2611.24540 | 2026-11 | Do Frontier Model Ingredients Add Up? A Replicated Factorial Study of Small Language Models | fresh6 | metadata |  |
| 2985 | 2611.24576 | 2026-11 | Late Entry in Looped Language Models | fresh6 | metadata |  |
| 2986 | 2611.24636 | 2026-11 | Clover-35B-A3B-Preview Technical Report | fresh6 | metadata |  |
| 2987 | 2611.24697 | 2026-11 | Depth Before Breadth: Reverse-to-Forward Curriculum with Advantage Decomposition for LLM Agent | data | metadata |  |
| 2988 | 2611.24721 | 2026-11 | Induction Head Origins of SLAM-ASR Speech Recognition Models | mech | metadata |  |
| 2989 | 2611.24959 | 2026-11 | ICARE: cross-domain text classification with incremental class-aware representation and distillation learning | distill | metadata |  |
| 2990 | 2611.25106 | 2026-11 | Agentic MLIR-to-QIR Translation with Dual-Backend Testing: A Hybrid Deterministic and LLM Approach | fresh6 | metadata |  |
| 2991 | 2611.25147 | 2026-11 | Accelerating Diffusion Maps on a Quantum Computer: Spectral Filtering and Galerkin PDE Solvers | fresh6 | metadata |  |
| 2992 | 2611.25151 | 2026-11 | Rate-distortion Assessment for Hierarchical Content Summarization | long | metadata |  |
| 2993 | 2611.25236 | 2026-11 | A Neurosymbolic Multimodal Framework for 30-Day Diabetic Readmission Prediction: Integrating Structured EHR Da | fresh6 | metadata |  |
| 2994 | 2611.25247 | 2026-11 | Retrieving Patristic References and Modelling Topics in Bullinger's Reformation Correspondence | fresh6 | metadata |  |
| 2995 | 2611.25335 | 2026-11 | Breaking Noise Shortcuts in Self-Supervised Learning Via Noise-Aligned View Generation | fresh6 | metadata |  |
| 2996 | 2611.25413 | 2026-11 | WAMotor: Accelerating World Action Models via Speculative Inference under Dual Nonuniform Denoising Dynamics | fresh6 | metadata |  |
| 2997 | 2611.25436 | 2026-11 | Raptor: Rejection-aware Adaptive Tree based on Speculative Decoding | fresh6 | metadata |  |
| 2998 | 2611.25524 | 2026-11 | Contrast Where It Matters: Visual Evidence-Guided Decoding for Mitigating Hallucinations in LVLMs | fresh6 | metadata |  |
| 2999 | 2611.25537 | 2026-11 | Query-Aware vs. Query-Agnostic Training-Free Video Token Pruning in Multimodal LLMs | long,fresh6 | metadata |  |
| 3000 | 2611.25548 | 2026-11 | LBW-NPS: A Local Band-Weighted Noise Power Spectrum Loss for Texture-Preserving Low-Dose CT Denoising | fresh6 | metadata |  |
| 3001 | 2611.25571 | 2026-11 | How zonal states beat-driven by Alfven eigenmodes stabilize micro-turbulence in tokamak plasmas | fresh6 | metadata |  |
| 3002 | 2611.25607 | 2026-11 | PSTO: A PDE-structured transport operator with shared implicit updates for multiscale CDR systems | fresh6 | metadata |  |
| 3003 | 2611.25628 | 2026-11 | RelGeo: Pair-Conditioned Relational Calibration for Frozen Diffusion Correspondence | fresh6 | metadata |  |
| 3004 | 2611.25639 | 2026-11 | LG-FiLM: Local-Global Mixture-of-Experts Modulation for RAW-to-RGB Reconstruction | fresh6 | metadata |  |
| 3005 | 2611.25643 | 2026-11 | TRAC: Efficient Diffusion Language Models for Machine Translation via Length-Aware Decoding | fresh6 | metadata |  |
| 3006 | 2611.25672 | 2026-11 | SEAF: Selective Semantic Enrichment and Visual Evidence Fusion for Multimodal Sarcasm Detection | fresh6 | metadata |  |
| 3007 | 2611.25703 | 2026-11 | From Geographic Memory to Spatial Generalization in Large Language Models | fresh6 | metadata |  |
| 3008 | 2611.25752 | 2026-11 | Beyond Error Mitigation: Using Boosting for Noisy Quantum Machine Learning | fresh6 | metadata |  |
| 3009 | 2611.25763 | 2026-11 | Closing Performance Gap for Diffusion Language Models under Low Inference Budgets | fresh6 | metadata |  |
| 3010 | 2611.25784 | 2026-11 | Quantitative approximations for finite-state mean-field configuration models | fresh6 | metadata |  |
| 3011 | 2611.25810 | 2026-11 | Hard X-ray flux rope anchor points in the October 2024 X9 flare | pos | metadata |  |
| 3012 | 2611.25813 | 2026-11 | Efficient and Robust Drafting with Multi-Token Prediction | fresh6 | metadata |  |
| 3013 | 2611.25905 | 2026-11 | Validation-driven Deployment of LLM Inference Platforms for Agentic Workloads | fresh6 | metadata |  |
| 3014 | 2611.25938 | 2026-11 | DTS: Delta-Based Tile Scoring for Efficient Long-Context Sparse Attention | long | metadata |  |
| 3015 | 2611.25989 | 2026-11 | Policy Improvement-Guided Replay for Continual Reinforcement Learning | fresh6 | metadata |  |
| 3016 | 2611.26030 | 2026-11 | The Delayed Societal Cost of Unfairness | fresh6 | metadata |  |
| 3017 | 2611.26081 | 2026-11 | Learning to Compare Neural Representations from Parameterized Computation Graphs | fresh6 | metadata |  |
| 3018 | 2611.26106 | 2026-11 | AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling | long | metadata |  |
| 3019 | 2611.26117 | 2026-11 | ChronoPatch: Black-Box Energy-Latency Attacks on Vision-Language Models | ngram | metadata |  |
| 3020 | 2611.26268 | 2026-11 | Accelerating Mixture of Block Attention via Dynamic Routing, KV-Centric Execution and Runtime Pipelining | long | metadata |  |
| 3021 | 2611.26275 | 2026-11 | dLoop: Looped Diffusion Language Models via Recurrent Latent Refinement | fresh6 | metadata |  |
| 3022 | 2611.26358 | 2026-11 | Beam Model Technical Report | fresh6 | metadata |  |
| 3023 | 2611.26363 | 2026-11 | HiSA: Sparsifying the Hidden Dimension of RoPE Attention in LLMs | pos | metadata |  |
| 3024 | 2611.26390 | 2026-11 | SpecFlow: Flow Matching in the Acceleration Spectrum for Multi-Agent Trajectory Forecasting | fresh6 | metadata |  |
| 3025 | 2611.26391 | 2026-11 | Simulation-pretrained autoencoders versus PCA for compressing multimode fibre transmission matrices | fresh6 | metadata |  |
| 3026 | 2611.26450 | 2026-11 | A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights | s2cited:2612.04520,fresh6 | metadata |  |
| 3027 | 2611.26584 | 2026-11 | Represented but misread: Post-training changes how language models read out what they represent | ngram | metadata |  |
| 3028 | 2611.26590 | 2026-11 | Probing the "Conscious" Mind: Selective Access and Global Workspace in Vision-Language Models | fresh6 | metadata |  |
| 3029 | 2611.26783 | 2026-11 | CADENCE:Temporally Coherent Whole-Body Human Mesh Recovery that Preserves Expressive Hand Motion | fresh6 | metadata |  |
| 3030 | 2611.26874 | 2026-11 | How Language Models Compress and Compare: Understanding Selection with Token Covariance Maps | fresh6 | metadata |  |
| 3031 | 2611.26881 | 2026-11 | Your Judge Inherits Your Prompt: In-Context Label Bias in an LLM-as-Judge Is Directional, Not Symmetric | fresh6 | metadata |  |
| 3032 | 2611.26954 | 2026-11 | Learning Video Foresight Reasoning from Unlabeled Videos via On-Policy Self-Distillation | fresh6 | metadata |  |
| 3033 | 2611.27064 | 2026-11 | Dynamic Token Merging for Efficient Vision-Language Models | byte,fresh6 | metadata |  |
| 3034 | 2611.27087 | 2026-11 | ORION: Exact Canonical-State Supervision for Systematic Generalization in Transformers | fresh6 | metadata |  |
| 3035 | 2611.27128 | 2026-11 | Analyzing Multi-Layer Visual Representations of Large Vision-Language Models for Anomaly Detection | fresh6 | metadata |  |
| 3036 | 2611.27208 | 2026-11 | Parameter-Efficient Adaptation of Qwen3-VL for Handwritten Mathematical Expression Recognition | fresh6 | metadata |  |
| 3037 | 2611.27217 | 2026-11 | CoPyro: Feeding Copy Proposals to Parallel Drafters | fresh6 | metadata |  |
| 3038 | 2611.27233 | 2026-11 | LongCat Recall Sparse Attention: Co-Designing Key Organization and Retrieval for Long-Context Inference | long | metadata |  |
| 3039 | 2611.27353 | 2026-11 | WaXup: Weight Averaging of Experts as Data Augmentation for Robust Introspection | fresh6 | metadata |  |
| 3040 | 2611.27369 | 2026-11 | AMARIS: Merging Generalist and Specialist LLMs via Adaptive Subspace Inheritance | fresh6 | metadata |  |
| 3041 | 2611.27506 | 2026-11 | How Many Bytes Has a BPE Model Seen? Estimating Byte-Token Exposure in Pretraining from Corpus Statistics and  | byte | metadata |  |
| 3042 | 2611.27554 | 2026-11 | Vega-Fafnir: Is Greedy Decoding the Same Decoding? Where Rounding Noise in Speculative Verification Comes From | fresh6 | metadata |  |
| 3043 | 2611.27578 | 2026-11 | PRISM: Validation-Free Online Batch Selection for LLM Fine-Tuning via Preconditioned Conic Ghost Matching | fresh6 | metadata |  |
| 3044 | 2611.27620 | 2026-11 | Sketch2TikZ: Multi-Reward Reinforcement Learning for Converting Hand-Drawn Sketches to Executable TikZ | data | metadata |  |
| 3045 | 2611.27667 | 2026-11 | GeoScaffold: From Latent to Realized Geometry in Collaborative Detection | fresh6 | metadata |  |
| 3046 | 2611.27701 | 2026-11 | FOREST: Coordinating Tree-based HBF, RRAM, and HBM for Efficient Speculative LLM Inference | long,fresh6 | metadata |  |
| 3047 | 2611.27738 | 2026-11 | Average-Depth Variable Execution via Request-Local Token Routing | fresh6 | metadata |  |
| 3048 | 2611.27764 | 2026-11 | Enhancing Attention with Higher-Order Attention | fresh6 | metadata |  |
| 3049 | 2611.27808 | 2026-11 | $\mathtt{DistP}$: Scaling Local-Update Training with Zero-Shot Hyperparameter Transfer | fresh6 | metadata |  |
| 3050 | 2611.27891 | 2026-11 | Speculative Decoding Is Less Speculative Than You Think | fresh6 | metadata |  |
| 3051 | 2611.27899 | 2026-11 | The Dual-Tier Sentiment Framework: Scalable Multimodal UX Attribution in Web Search | fresh6 | metadata |  |
| 3052 | 2611.27920 | 2026-11 | Autonomous Parameter Surgery: How LLMs Implant Selective Backdoors into Language Models | s2cited:2612.04520 | metadata |  |
| 3053 | 2611.27951 | 2026-11 | Topology Hub Optimal Transport: Eliminating Long Context Dilution at Flash Speed | fresh6 | metadata |  |
| 3054 | 2611.27973 | 2026-11 | MemOnce: A Scalable Memory Architecture for Large Language Models | fresh6 | metadata |  |
| 3055 | 2611.28081 | 2026-11 | TaskVICL: Task-Conditioned Decoder States for Visual In-Context Learning | fresh6 | metadata |  |
| 3056 | 2611.28093 | 2026-11 | VTree: Question-Driven Growth of Hierarchical Memory for Agentic Long-Video Understanding | fresh6 | metadata |  |
| 3057 | 2611.28097 | 2026-11 | ORDO: Fine-Grained Motion Understanding in Video LLMs via Order-Dependent Supervision | data | metadata |  |
| 3058 | 2611.28175 | 2026-11 | A world model for longitudinal health-trajectory prediction in older adults across multinational cohorts | fresh6 | metadata |  |
| 3059 | 2611.28227 | 2026-11 | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers | fresh6 | metadata |  |
| 3060 | 2611.28233 | 2026-11 | DM-Lab at TREC 2026 RAG: Multi-Query Retrieval, Ensemble Judging, and Claim-Pack Generation | fresh6 | metadata |  |
| 3061 | 2611.28349 | 2026-11 | Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs | fresh6 | metadata |  |
| 3062 | 2611.28379 | 2026-11 | Beyond Relevance: An Empirical Study of Multimodal LLMs for Diversity-Aware Recommendation Reranking | fresh6 | metadata |  |
| 3063 | 2611.28427 | 2026-11 | Froq: Safe Speculative Execution on Live Quantum States for FTQC | fresh6 | metadata |  |
| 3064 | 2611.28502 | 2026-11 | Shoonya: Zero-Socket In-Process Small Language Models for Graph Databases with Schema-Epoch KV Caching, Live C | distill | metadata |  |
| 3065 | 2611.28507 | 2026-11 | A generative framework for unified representations bridging electrophysiological and haemodynamic brain activi | fresh6 | metadata |  |
| 3066 | 2611.28522 | 2026-11 | DisSparse: Pipelined Top-$p$ Sparse Attention for Long-Context LLM Serving | fresh6 | metadata |  |
| 3067 | 2611.28543 | 2026-11 | Weight-Space Backdoors in Open-Weight LLMs: Cross-Architecture Attacks and Blind Model Forensics | s2cited:2612.04520 | metadata |  |
| 3068 | 2611.28550 | 2026-11 | CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE | fresh6 | metadata |  |
| 3069 | 2611.28589 | 2026-11 | CLOSE: A Calibrated Label-free Online Self-Evaluating Verifier for Object Hallucination in Vision-Language Mod | fresh6 | metadata |  |
| 3070 | 2611.28603 | 2026-11 | Bridging Teacher-Student Capability Gaps with Recurrent Computation | distill | metadata |  |
| 3071 | 2611.28612 | 2026-11 | Reducing Permutation Sensitivity in Multimodal Large Language Models via Shared Positions and Attention-Only D | fresh6 | metadata |  |
| 3072 | 2611.28613 | 2026-11 | Internalized Experience: How Training Data Shapes Memory Formation in LLMs | fresh6 | metadata |  |
| 3073 | 2611.28640 | 2026-11 | Mitigating Backdoors in Masked Diffusion Language Models | fresh6 | metadata |  |
| 3074 | 2611.28701 | 2026-11 | Peel, Don't Whack: Partial Coverage, Imperfect Validators, and Intervention Based Shortcut Mitigation | fresh6 | metadata |  |
| 3075 | 2611.28775 | 2026-11 | AdapToC: A Unified Framework for Multi-Task Visual Token Communication | fresh6 | metadata |  |
| 3076 | 2611.28823 | 2026-11 | When Being Wrong Is Right: Reverse-Capability Audio CAPTCHAs through Psychoacoustic Design | fresh6 | metadata |  |
| 3077 | 2611.28858 | 2026-11 | Interaction Retention and Output-Likelihood Training in Parallel Sampling | fresh6 | metadata |  |
| 3078 | 2611.29062 | 2026-11 | HyperHarness: Learning to Generate Personalized Agent Harnesses from User Histories | long | metadata |  |
| 3079 | 2611.29107 | 2026-11 | Beyond Evidence Coverage: Encoding-Time Access in Multi-Agent Systems | fresh6 | metadata |  |
| 3080 | 2611.29152 | 2026-11 | ATLAS: Autoregressive Trajectories for Longitudinal Analysis of Survival | fresh6 | metadata |  |
| 3081 | 2611.29155 | 2026-11 | ContextFact: Remembering Facts in Context for Long-Term Conversational Agents | fresh6 | metadata |  |
| 3082 | 2611.29213 | 2026-11 | PartPO: Part-Level Policy Optimization for Shape-to-Program Generation | fresh6 | metadata |  |
| 3083 | 2611.29226 | 2026-11 | Tenlai-TTS 2.0: Continuous-Representation LLM-Based TTS System with End-to-End Training | fresh6 | metadata |  |
| 3084 | 2611.29253 | 2026-11 | OAT3D: A Generative Model for 3D Shape- and Resolution-Free Structural Topology Optimization | fresh6 | metadata |  |
| 3085 | 2611.29293 | 2026-11 | GALILEO: Geometric RoPE with Galilean Key Transport for Dynamic Scenes | pos | metadata |  |
| 3086 | 2611.29400 | 2026-11 | HGDNA: Overlapping k-mer Tokenization for Efficient Autoregressive Genomic Language Models | long,fresh6 | metadata |  |
| 3087 | 2611.29439 | 2026-11 | NRSnooper: Enabling Real-Time Bidirectional Traffic Decoding in Commercial 5G NR Networks | fresh6 | metadata |  |
| 3088 | 2611.29455 | 2026-11 | PAWP-TTS: Phoneme-Aware Weight Programming for Compact Bilingual English-Nepali Speech Synthesis | fresh6 | metadata |  |
| 3089 | 2611.29460 | 2026-11 | Fill in the Blanks: Non-Autoregressive Schema-Parallel Key Information Extraction with CTC Decoding | fresh6 | metadata |  |
| 3090 | 2611.29539 | 2026-11 | AmorphGen: A Python package for amorphous structure generation with machine-learning and classical interatomic | fresh6 | metadata |  |
| 3091 | 2611.29566 | 2026-11 | Think Before You Forecast: Scaling Test-Time Compute for Time Series Forecasting | fresh6 | metadata |  |
| 3092 | 2611.29578 | 2026-11 | Single-Coordinate Activation Steering for Controllable Social Stance in Language Models | fresh6 | metadata |  |
| 3093 | 2611.29690 | 2026-11 | MedTimeQ: Query-guided fusion of time-series foundation models and LLMs for multi-lead ECG classification | distill,fresh6 | metadata |  |
| 3094 | 2611.29715 | 2026-11 | From States to Dynamics: Detecting Rule Violations in OthelloGPT | fresh6 | metadata |  |
| 3095 | 2611.29721 | 2026-11 | LAF-ECG: Multi-Resolution Lead-Aware Fusion of Time-Series and Language Foundation Models for ECG Classificati | fresh6 | metadata |  |
| 3096 | 2611.29775 | 2026-11 | ComplexIF: A Challenging Multi-Turn, Multi-Constraint Instruction-Following Benchmark | fresh6 | metadata |  |
| 3097 | 2611.29874 | 2026-11 | Escriba-OCR: A 1B Vision-Language Model for Error-Preserving Transcription of Handwritten Portuguese Essays | fresh6 | metadata |  |
| 3098 | 2611.29877 | 2026-11 | Towards Agentic Video Corpus Moment Retrieval | fresh6 | metadata |  |
| 3099 | 2611.29884 | 2026-11 | Particle Belief Representations for Reinforcement Learning under Partial Observability | fresh6 | metadata |  |
| 3100 | 2611.29932 | 2026-11 | LODESTONE: Linking System Events to Threat Intelligence for Evidence-Grounded Cyber Attack Investigation | fresh6 | metadata |  |
| 3101 | 2611.29988 | 2026-11 | SHAKTI: Evidence-Grounded Conversational AI for Nutrition and Health | fresh6 | metadata |  |
| 3102 | 2611.30119 | 2026-11 | Could This BE Any More Wrong? Teaching VLMs to Know What They Don't Know in Document Extraction | data | metadata |  |
| 3103 | 2611.30164 | 2026-11 | WaDiS: Boundary-Preserving Diffusion Segmentation via Multi-Scale Wavelet Conditioning and Frequency-Aware Gat | fresh6 | metadata |  |
| 3104 | 2611.30178 | 2026-11 | Quantizing in the Loop: Drift-Aware Ultra-Low-Bit Vision-Language-Action Models | fresh6 | metadata |  |
| 3105 | 2611.30218 | 2026-11 | Ontology-Compiled Clinical State Fields: Bidirectional Diffusion Encoding for Retraining-Free Medical Coding A | fresh6 | metadata |  |
| 3106 | 2611.30287 | 2026-11 | MMMem: Self-Improving Agents with Task-Aware Multimodal Experience Consolidation | fresh6 | metadata |  |
| 3107 | 2611.30298 | 2026-11 | HEART: Hierarchical Expert Adaptive Refinement Transformer for ECG Representation Learning | fresh6 | metadata |  |
| 3108 | 2611.30326 | 2026-11 | TAED: Trajectory-Aligned Encoder--Decoder Distillation for Detection Transformers | fresh6 | metadata |  |
| 3109 | 2611.30328 | 2026-11 | Draft Forcing: Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation | fresh6 | metadata |  |
| 3110 | 2611.30406 | 2026-11 | TAP: Policy Interfaces for Diffusion Language Models | fresh6 | metadata |  |
| 3111 | 2611.30422 | 2026-11 | HWRE-Bench: Can LLM Agents Understand Hardware They Did Not Design? | fresh6 | metadata |  |
| 3112 | 2611.30455 | 2026-11 | CGSpec: Consistency-Guided Speculative Decoding with Overlap-Aware Verification Scheduling for Edge-Cloud Infe | fresh6 | metadata |  |
| 3113 | 2611.30460 | 2026-11 | CONCOR: Benchmarking Contrastive Decoding for Visual Hallucination Mitigation Beyond Final-Output Performance | fresh6 | metadata |  |
| 3114 | 2611.30472 | 2026-11 | Target-Part Preference Optimization for Part-Aware 3D Generation | fresh6 | metadata |  |
| 3115 | 2611.30483 | 2026-11 | When an AI agent makes a mistake in a database, what decides the damage? | fresh6 | metadata |  |
| 3116 | 2611.30587 | 2026-11 | Quantizing Diffusion LLMs under Parallel Decoding: Commitment Risk and the Parallelism Tax | fresh6 | metadata |  |
| 3117 | 2611.30690 | 2026-11 | Learn the Effects, Not the Examples: Implicit ICL via Attention Patching | fresh6 | metadata |  |
| 3118 | 2611.30704 | 2026-11 | Speculate in the Right Order: Efficient Self-Speculative Decoding for Autoregressive Image Generation | fresh6 | metadata |  |
| 3119 | 2611.30714 | 2026-11 | LiveAudio: From Bidirectional to Autoregressive Diffusion for Real-Time Streaming Video-to-Audio Generation | fresh6 | metadata |  |
| 3120 | 2611.30825 | 2026-11 | Doc-to-LoRA Analysis: Query Conditioning, Wrong Facts, and Distractor Interference | fresh6 | metadata |  |
| 3121 | 2611.30881 | 2026-11 | AnchorCredit: Output-Anchored Credit Assignment for Structured Generation with Multiple Verifiable Rewards | fresh6 | metadata |  |
| 3122 | 2611.31001 | 2026-11 | Congestion-Aware Adaptive Routing for LLM Classification | fresh6 | metadata |  |
| 3123 | 2611.31015 | 2026-11 | Can Latent Reasoning Drive LLM Outputs Without a Trace? | fresh6 | metadata |  |
| 3124 | 2611.31056 | 2026-11 | DKnown-Jev-2: Article-Level Answer-Evidence Classification and Efficient Inference with a Pre-trained Language | fresh6 | metadata |  |
| 3125 | 2611.31118 | 2026-11 | TideSand: Performance-Accurate Sandbox Multiplexing for LLM Agents | fresh6 | metadata |  |
| 3126 | 2611.31132 | 2026-11 | Genome-to-Image Translation: Reconstructing Escherichia coli Morphology from Genomic Sequences | fresh6 | metadata |  |
| 3127 | 2611.31174 | 2026-11 | Reducing Order Sensitivity in Decision Models | fresh6 | metadata |  |
| 3128 | 2611.31237 | 2026-11 | Let Vision-Language Models Generate Images through Their Representations | fresh6 | metadata |  |
| 3129 | 2611.31320 | 2026-11 | Layer-Readout Interfaces in EEG Foundation Models: Predictive Accessibility and Cross-Dataset Transfer | fresh6 | metadata |  |
| 3130 | 2611.31439 | 2026-11 | Transformers with Signatures: Towards Universal In-Context Learning in Path Space | mech | metadata |  |
| 3131 | 2611.31506 | 2026-11 | HyMTS: A Multiscale Tensor Factorization-Based Network for Hyperspectral Image Restoration | fresh6 | metadata |  |
| 3132 | 2611.31575 | 2026-11 | Latent Channel Completion for Forecasting in Sensor Networks with Failed Detectors | fresh6 | metadata |  |
| 3133 | 2611.31790 | 2026-11 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters | byte,fresh6 | metadata |  |
| 3134 | 2611.31966 | 2026-11 | On the Information Loss of Multi-Token Prediction: Origin and Solution | fresh6 | metadata |  |
| 3135 | 2611.31990 | 2026-11 | How Much Dependency Can a Marginal Rule See? Total Correlation in Diffusion LM Parallel Decoding | fresh6 | metadata |  |
| 3136 | 2611.32032 | 2026-11 | Provenance-Isolated Epistemic Quorums: Execution-Bound Evidence Certification and Plausible-World Safety Gatin | fresh6 | metadata |  |
| 3137 | 2611.32039 | 2026-11 | FlashQLA: Efficient Context Parallelism for Gated DeltaNet | long | metadata |  |
| 3138 | 2611.32063 | 2026-11 | Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration | long | metadata |  |
| 3139 | 2611.32113 | 2026-11 | PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Rad | fresh6 | metadata |  |
| 3140 | 2611.32125 | 2026-11 | LARF: Learning-aligned Reasoning Framework for Search Relevance | fresh6 | metadata |  |
| 3141 | 2611.32151 | 2026-11 | Let The Pixels Through: Rethinking Long Skip Connections for Scalable Pixel Diffusion | fresh6 | metadata |  |
| 3142 | 2611.32171 | 2026-11 | Mind the Band: The Hidden Frequency Variable in Geometric RoPE | pos | metadata |  |
| 3143 | 2611.32175 | 2026-11 | LoopFit: Retrofitting Pretrained Diffusion Transformers with Recurrent Refinement | fresh6 | metadata |  |
| 3144 | 2611.32203 | 2026-11 | OmniEVIE: Evidence-Vector-Informed Embedding for Multi-modal Retrieval | fresh6 | metadata |  |
| 3145 | 2611.32273 | 2026-11 | Periodic and quasiperiodic structures produced by microphase separation in one-component simple liquids with c | fresh6 | metadata |  |
| 3146 | 2611.32347 | 2026-11 | Beyond Hard Tokens: Predictive Memory for Multimodal Protein Generation | fresh6 | metadata |  |
| 3147 | 2611.32416 | 2026-11 | On the Importance of Hidden-State Refinement in Masked Diffusion Language Models | fresh6 | metadata |  |
| 3148 | 2611.32423 | 2026-11 | Factorized Context Attention: From Emulated to Native Grid Probing | long | metadata |  |
| 3149 | 2611.32457 | 2026-11 | Do Layer Rankings Survive Silence Trimming? The Silence Shortcut in Frozen WavLM Representations for Audio Dee | fresh6 | metadata |  |
| 3150 | 2611.32504 | 2026-11 | InducedTFMs: A Family of Sub-Quadratic Tabular Foundation Models Using Induced Attention | fresh6 | metadata |  |
| 3151 | 2611.32572 | 2026-11 | Breaking Routing And Inter-device Dependencies in Mixture-of-Experts | fresh6 | metadata |  |
| 3152 | 2611.32600 | 2026-11 | Gated Concept Adapters: Layer-Wise Concept Bottlenecks for Auditable Text Understanding | fresh6 | metadata |  |
| 3153 | 2611.32617 | 2026-11 | VenusOCR2.0: Towards Efficient and Effective Document Parsing | fresh6 | metadata |  |
| 3154 | 2611.32654 | 2026-11 | DexWAC: A Unified World-Actor-Critic Model for Dexterous Robot Manipulation | fresh6 | metadata |  |
| 3155 | 2611.32672 | 2026-11 | Text Is Just Another Shot in Vision-Language Models: Simple Probes on Frozen Encoders Do It | fresh6 | metadata |  |
| 3156 | 2611.32745 | 2026-11 | MemAnchorWorld: A Sparse World Model with Horizon-Conditioned Memory Retrieval for Autonomous Driving | fresh6 | metadata |  |
| 3157 | 2611.32802 | 2026-11 | Sample-Efficient In-Context Adaptation via Sleep | long | metadata |  |
| 3158 | 2611.32807 | 2026-11 | From Grammar Deltas to Token Masks: Incremental Constrained Decoding under Runtime Grammar Evolution | fresh6 | metadata |  |
| 3159 | 2611.32855 | 2026-11 | Speculative Decoding for Semantic-ID-Based Generative Recommendations | fresh6 | metadata |  |
| 3160 | 2611.32864 | 2026-11 | Fresh Keys, Stale Secrets: Numeric Leakage across Linked LLM Prompts | fresh6 | metadata |  |
| 3161 | 2611.33004 | 2026-11 | LEGOSpec: A Composable and Efficient Framework for Speculative Draft Design and Training | long,fresh6 | metadata |  |
| 3162 | 2611.33078 | 2026-11 | FOL-Proof: Verifying LLM Text-to-Logic Translations via Deterministic Semantics | fresh6 | metadata |  |
| 3163 | 2611.33111 | 2026-11 | Draft Calibration for Speculative Decoding: Accelerating LLM Serving by Matching Draft and Target Distribution | fresh6 | metadata |  |
| 3164 | 2611.33135 | 2026-11 | BriConstrain: Geometrically Constrained Decoding for Autoregressive Brick Assembly Generation | fresh6 | metadata |  |
| 3165 | 2611.33227 | 2026-11 | Real Package, Wrong Controller: Static Auditing of Vendor--Protocol Mismatches in LLM-Generated PLC Code | ngram | metadata |  |
| 3166 | 2611.33335 | 2026-11 | FlowersBench: A FluidFlower-Inspired Dataset for Benchmarking Carbon Storage Surrogates Across Geological Stru | fresh6 | metadata |  |
| 3167 | 2611.33428 | 2026-11 | When the Knowledge Runs Out: A Part-Level Pilot Evaluation of How Language Models Handle Partially Covered Que | fresh6 | metadata |  |
| 3168 | 2611.33533 | 2026-11 | Improving the efficiency of the ratio-of-uniforms method | fresh6 | metadata |  |
| 3169 | 2611.33580 | 2026-11 | LLMVC: Large Language Model-Guided Generative Video Compression | fresh6 | metadata |  |
| 3170 | 2611.33640 | 2026-11 | Sparse-to-Sparse Feature Learning for Cross-Layer Analysis and Steering | fresh6 | metadata |  |
| 3171 | 2611.33653 | 2026-11 | OneQuery: Unified Sequence-to-Structure Generation for Multilingual E-commerce Query Understanding | fresh6 | metadata |  |
| 3172 | 2611.33670 | 2026-11 | Rethinking Knowledge Distillation for Diffusion Language Models | distill | metadata |  |
| 3173 | 2611.33710 | 2026-11 | $\mathrm{M}^{2}$-WAM: Efficient Hierarchical Memory Across Modalities and Timescales for World-Action Models | fresh6 | metadata |  |
| 3174 | 2611.33721 | 2026-11 | A general-purpose safe manipulator planning framework for diverse environments without retraining | fresh6 | metadata |  |
| 3175 | 2611.33823 | 2026-11 | Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models | fresh6 | metadata |  |
| 3176 | 2611.33841 | 2026-11 | The Missing Root: Geometric Imagination Without Images in Large Language Models | fresh6 | metadata |  |
| 3177 | 2611.33844 | 2026-11 | When Rerankers Work Together: Better and Faster Reranking without Joint Training | fresh6 | metadata |  |
| 3178 | 2611.33890 | 2026-11 | Privacy-Aware Adaptive Client Selection for Federated Retrieval-Augmented Generation | fresh6 | metadata |  |
| 3179 | 2611.33896 | 2026-11 | Looped Models are Fast Multi-Token Predictors | fresh6 | metadata |  |
| 3180 | 2611.33919 | 2026-11 | DiCALM: Converting Autoregressive Convolution-Attention Language Models into Discrete Diffusion Language Model | fresh6 | metadata |  |
| 3181 | 2611.33951 | 2026-11 | BReD: Block Replay Dithering for Stable Low-Bit EMA Optimizer States | fresh6 | metadata |  |
| 3182 | 2611.33962 | 2026-11 | DLaR: Dynamic Stochasticity Control for Latent Reasoning in Large Language Models | data | metadata |  |
| 3183 | 2611.33983 | 2026-11 | Quaternion-Tucker ZigZag Networks: Halving Transformer Backbone Parameters and Enabling Exact 2D Zero-Loss Con | fresh6 | metadata |  |
| 3184 | 2611.34009 | 2026-11 | Non-perturbative charm production from color ropes in relativistic heavy ion collisions | pos | metadata |  |
| 3185 | 2611.34010 | 2026-11 | Asymmetric Speculative Decoding: Unlocking In-Context Learning in Draft Models | fresh6 | metadata |  |
| 3186 | 2611.34051 | 2026-11 | KDA+: Understanding and Mitigating Recurrent State Instability | long | metadata |  |
| 3187 | 2611.34078 | 2026-11 | Projector Subspace Optimization for Multimodal Continual Instruction Tuning | fresh6 | metadata |  |
| 3188 | 2611.34092 | 2026-11 | Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach | fresh6 | metadata |  |
| 3189 | 2611.34142 | 2026-11 | Reproducer Synthesis for AI-Reported Bugs in the Linux Kernel | fresh6 | metadata |  |
| 3190 | 2611.34156 | 2026-11 | Foundation interatomic potentials capture structural disorder in metallic glasses | fresh6 | metadata |  |
| 3191 | 2611.34162 | 2026-11 | Modality-Shift Contrastive Decoding for Temporally Grounded Audio-Visual Understanding | fresh6 | metadata |  |
| 3192 | 2611.34175 | 2026-11 | Semantic Tanner-Graph Decoding for LDPC Codes | fresh6 | metadata |  |
| 3193 | 2611.34207 | 2026-11 | Beyond Logits: Coherent Hallucination Mitigation via Attention Contrastive Decoding | fresh6 | metadata |  |
| 3194 | 2611.34217 | 2026-11 | Geometry, masking and selection in Differential Evolution and SOMA on quantum state manifolds | fresh6 | metadata |  |
| 3195 | 2611.34241 | 2026-11 | TigerTTS: Draft-Guided Multi-Frame Parallel Speech-Token Language Model for Fast and Robust Text-to-Speech | fresh6 | metadata |  |
| 3196 | 2611.34252 | 2026-11 | Detector Operating Behavior Inference via Data-Space Sampling | fresh6 | metadata |  |
| 3197 | 2611.34330 | 2026-11 | RecField: Embedding Recommendations into Spatial Movie Organization as Affordances for Serendipitous Encounter | fresh6 | metadata |  |
| 3198 | 2611.34366 | 2026-11 | ConTra: A Training Framework for Effective Contextual Retrieval via Prefix Generation | fresh6 | metadata |  |
| 3199 | 2611.34426 | 2026-11 | A Head-Level Investigative Study of Self-Supervised Backbones for Synthetic Speech Detection | fresh6 | metadata |  |
| 3200 | 2611.34515 | 2026-11 | Decoder-as-a-Probe: Verbalizing and Steering Visual Representations in LVLMs | fresh6 | metadata |  |
| 3201 | 2611.34529 | 2026-11 | AliceAI-Foundation-80B-A3B-Base | fresh6 | metadata |  |
| 3202 | 2611.34573 | 2026-11 | Investigating the efficacy of vortex beam speckle patterns for the recognition of atmospheric turbulence and f | fresh6 | metadata |  |
| 3203 | 2611.34575 | 2026-11 | Sage-Med: Scaling Medical Multimodal Intelligence | data | metadata |  |
| 3204 | 2611.34615 | 2026-11 | PipeAxes: Decoupling Compute and Communication Granularities for Pipeline-Parallel LLM Serving | fresh6 | metadata |  |
| 3205 | 2611.34655 | 2026-11 | Nav4Manip: From Navigation to Dexterous Mobile Manipulation through Co-Evolution | fresh6 | metadata |  |
| 3206 | 2611.34657 | 2026-11 | Counting Beyond Frames: Codec Motion Tells Frozen Diffusion VLMs How Many | fresh6 | metadata |  |
| 3207 | 2611.34719 | 2026-11 | Reading, Not Adapting: Unlocking Frozen Visual Knowledge for AI-Generated Image Detection | fresh6 | metadata |  |
| 3208 | 2611.34776 | 2026-11 | DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity | fresh6 | metadata |  |
| 3209 | 2611.34823 | 2026-11 | The Linguistic Knowledge Benchmark: Do Language Models Know the Foundations of Early-Grade Literacy? | data | metadata |  |
| 3210 | 2611.34831 | 2026-11 | Repairing the Trustworthiness of Distilled Language Models | distill | metadata |  |
| 3211 | 2611.34877 | 2026-11 | Towards Closing the Performance Gap in Cross-Modal Place Recognition | fresh6 | metadata |  |
| 3212 | 2611.34907 | 2026-11 | Agentic LongLive: Asynchronous Agentic Memory for Long Video Generation | fresh6 | metadata |  |
| 3213 | 2611.35007 | 2026-11 | The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps | fresh6 | metadata |  |
| 3214 | 2611.35016 | 2026-11 | Arctic E2E: An End-to-End Framework for Forecasting Arctic Sea Ice and Upper-Ocean States from Heterogeneous O | fresh6 | metadata |  |
| 3215 | 2611.35024 | 2026-11 | Finite-time geometric focusing and current-sheet precursors in helical magnetic flux ropes | pos | metadata |  |
| 3216 | 2611.35119 | 2026-11 | Metric 4D Modeling for Embodied Perception | pos | metadata |  |
| 3217 | 2611.35165 | 2026-11 | J3PA: A Predictive Approach to Self-Supervised 3D Representation Learning on Point Clouds | fresh6 | metadata |  |
| 3218 | 2611.35294 | 2026-11 | Minimal Absent Words Ten Years Later: Old Computers, New Algorithms, and a Frontier Large Language Model | fresh6 | metadata |  |
| 3219 | 2611.35339 | 2026-11 | TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model | data | metadata |  |
| 3220 | 2611.35414 | 2026-11 | SHREK: Scoring Hop-chains for Retrieval of Evidence over Knowledge Graphs | fresh6 | metadata |  |
| 3221 | 2611.35421 | 2026-11 | Explaining Deep EEG Emotion Classifiers with Central Counterfactuals | fresh6 | metadata |  |
| 3222 | 2611.35423 | 2026-11 | Beyond Reconstruction: Probing Visual Semantics in fMRI through Editing | fresh6 | metadata |  |
| 3223 | 2611.35508 | 2026-11 | From Visual Similarity to Exact Match: Joint Mining of Product and User Interactions for VLM Ranking in E-comm | fresh6 | metadata |  |
| 3224 | 2611.35534 | 2026-11 | SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches | fresh6 | metadata |  |
| 3225 | 2611.35584 | 2026-11 | Large Learning Rates Impair Length Generalization | pos | metadata |  |
| 3226 | 2611.35587 | 2026-11 | Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU | fresh6 | metadata |  |
| 3227 | 2611.35619 | 2026-11 | MARO: Multi-Agent Retrieval-Augmented Question Answering over Korean Policy Reports and Its Protocol-Sensitive | fresh6 | metadata |  |
| 3228 | 2611.35666 | 2026-11 | How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost | fresh6 | metadata |  |
| 3229 | 2611.35679 | 2026-11 | On Applications of Natural Language Processing and Artificial Intelligence in Intelligent Tutoring Systems | fresh6 | metadata |  |
| 3230 | 2611.35686 | 2026-11 | Neural strategy of cognitive map representation informs position encoding in visual transformer | pos | metadata |  |
| 3231 | 2611.35867 | 2026-11 | GeoAlign: Distilling Geometric Priors for Real-Time Robot Manipulation | fresh6 | metadata |  |
| 3232 | 2611.36027 | 2026-11 | Fisher-Rao Geodesic Attention: Spherical and Hyperbolic Attention from Information Geometry | pos | metadata |  |
| 3233 | 2611.36106 | 2026-11 | InfiniSearch: Retrieval from LLM-Scale Corpora Beyond Lexical Matching | ngram,fresh6 | metadata |  |
| 3234 | 2611.36185 | 2026-11 | Effects of Structural Reward Shaping on Biophysical Properties in RL-Trained Plasmid Generators | fresh6 | metadata |  |
| 3235 | 2611.36226 | 2026-11 | Sparsity-Adaptive Mixture-of-Depth for Efficient Vision-Language Models | long,fresh6 | metadata |  |
| 3236 | 2611.36239 | 2026-11 | Expressive Logics For Heterogeneous Quantitative Conformances | fresh6 | metadata |  |
| 3237 | 2611.36265 | 2026-11 | Dimension Reduction in Nonlinear Filtering of Multiscale Stochastic Volatility from Block Realized Measures | fresh6 | metadata |  |
| 3238 | 2611.36290 | 2026-11 | SpecGUI: Co-Designing Phase-Specialised Speculative Decoding and Visual Token Pruning for Efficient GUI Agents | fresh6 | metadata |  |
| 3239 | 2611.36334 | 2026-11 | BoschDreams-7V: Controllable Surround-View Video World Model for Long-Horizon Autonomous Driving | pos,fresh6 | metadata |  |
| 3240 | 2611.36342 | 2026-11 | Charge-transfer state formation in Y6 (BTP-4F) dimers from TD-DFTB surface hopping | fresh6 | metadata |  |
| 3241 | 2611.36361 | 2026-11 | SAVE-WAM: Speculative Action Verification with Environment Feedback for Asynchronous World-Action Models | fresh6 | metadata |  |
| 3242 | 2611.36390 | 2026-11 | Representational Inertia: Activation Stitching Reverses Fine-Tuned Behavior in Large Language Models | fresh6 | metadata |  |
| 3243 | 2611.36435 | 2026-11 | Complete Certificates for Long-Run Average Costs | fresh6 | metadata |  |
| 3244 | 2611.36479 | 2026-11 | A Minimal Masked Diffusion Language Model as an Associative Memory | fresh6 | metadata |  |
| 3245 | 2611.36539 | 2026-11 | Backtracking with Linear-in-Depth Search-Space Growth: Width-Limited Tree Search for Large Language Models | fresh6 | metadata |  |
| 3246 | 2611.36615 | 2026-11 | Towards Experimentally Realizable Superconductors with Disorder-Aware Guided Diffusion | fresh6 | metadata |  |
| 3247 | 2611.36621 | 2026-11 | How Well Do Clinical Foundation Models Leverage Structured Health Data and Waveforms? | fresh6 | metadata |  |
| 3248 | 2611.36632 | 2026-11 | Anticipating Errors Before Generation: Probing Evidence of Misconception Representations in Frozen LLMs | fresh6 | metadata |  |
| 3249 | 2611.36649 | 2026-11 | EviCastKV: Query-Conditioned Multimodal KV Cache Compression | fresh6 | metadata |  |
| 3250 | 2611.36664 | 2026-11 | Tournament on Path: Global Relation Abstraction and Pair-wise Ranking for Knowledge Graph Reasoning | fresh6 | metadata |  |
| 3251 | 2611.36678 | 2026-11 | Assessing LLM Program Reasoning through Equivalence Proofs | fresh6 | metadata |  |
| 3252 | 2611.36726 | 2026-11 | Same-Expert Iteration Improves a Translation MoE Where Expert Communication Does Not | fresh6 | metadata |  |
| 3253 | 2611.36774 | 2026-11 | CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework | fresh6 | metadata |  |
| 3254 | 2611.36827 | 2026-11 | From Matching to Generation: Learning Hierarchical Semantic Motion IDs for Generative Text-to-Motion Retrieval | fresh6 | metadata |  |
| 3255 | 2611.36868 | 2026-11 | Gated Recursive Self-Improvement for Robot Policies: From Self-Practice to Program Adaptation | fresh6 | metadata |  |
| 3256 | 2611.36892 | 2026-11 | A Repeating Analog Finite-Element Circuit Block for 3D Continuous and Discontinuous Galerkin Methods | fresh6 | metadata |  |
| 3257 | 2611.36893 | 2026-11 | WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs | long | metadata |  |
| 3258 | 2611.36917 | 2026-11 | Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation | fresh6 | metadata |  |
| 3259 | 2611.36924 | 2026-11 | Direction-Adaptive Haar Framelets on Graphs | fresh6 | metadata |  |
| 3260 | 2611.36936 | 2026-11 | Context-Triggered Associative Retrieval through Lexical Conditioning | fresh6 | metadata |  |
| 3261 | 2611.36943 | 2026-11 | Pick, Don't Push: Emotion-Preserving Face Augmentation via Pre-Generation Noise Selection | fresh6 | metadata |  |
| 3262 | 2611.36967 | 2026-11 | Which Link Should I Look At First?: Automated Link Ranking in Code Reviews | fresh6 | metadata |  |
| 3263 | 2611.37104 | 2026-11 | CAUSE: Context-Anchored State Editing for Modality-Consistent Multimodal Unlearning | fresh6 | metadata |  |
| 3264 | 2611.37111 | 2026-11 | Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts | fresh6 | metadata |  |
| 3265 | 2611.37125 | 2026-11 | EvidenceAgentBench: rubric-scored evaluation of LLM agents on clinical evidence synthesis | fresh6 | metadata |  |
| 3266 | 2611.37133 | 2026-11 | UniMap-Verify: One-Class Map-Image Consistency Verification with MLLM-Guided Semantic Hard Negatives | data | metadata |  |
| 3267 | 2611.37192 | 2026-11 | GNN-Based Joint Split Processing and Fronthaul Bit Allocation for Cell-Free Massive MIMO | fresh6 | metadata |  |
| 3268 | 2611.37193 | 2026-11 | Hierarchical Permutation Consistency Learning for Self-Conditioned End-to-End Speaker Diarization | fresh6 | metadata |  |
| 3269 | 2611.37213 | 2026-11 | GNN-Aided Joint Uplink-Downlink Fronthaul Bit Allocation for Cell-Free Massive MIMO | fresh6 | metadata |  |
| 3270 | 2611.37217 | 2026-11 | CH-Cache: Horizon-Aware Chebyshev-Hermite Feature Fusion for Training-Free Diffusion Acceleration | fresh6 | metadata |  |
| 3271 | 2611.37244 | 2026-11 | Self-Train, Then Buy: Budgeted Adaptation of Hate-Speech Classifiers under Cross-Dataset Shift | fresh6 | metadata |  |
| 3272 | 2611.37257 | 2026-11 | Linguistic Features of Local Geometry in Language Models | fresh6 | metadata |  |
| 3273 | 2611.37322 | 2026-11 | DR2-MPPI: Distributionally Robust Risk-Aware Model Predictive Path Integral Control | fresh6 | metadata |  |
| 3274 | 2611.37351 | 2026-11 | Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information | fresh6 | metadata |  |
| 3275 | 2611.37375 | 2026-11 | LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model | fresh6 | metadata |  |
| 3276 | 2611.37385 | 2026-11 | Reconciling Conflicting Signals in LLM Post-Training | fresh6 | metadata |  |
| 3277 | 2611.37407 | 2026-11 | An Information Theoretic View of Overlapped Arithmetic Code | fresh6 | metadata |  |
| 3278 | 2611.37408 | 2026-11 | Subspace-Focused Search for Optimal Coalition Structure Generation | fresh6 | metadata |  |
| 3279 | 2611.37442 | 2026-11 | MemTab: An Efficient Memory Chunking and Indexing Method Based on Position-Space Combinatorial Optimization | fresh6 | metadata |  |
| 3280 | 2611.37471 | 2026-11 | Scaling Laws for LLM Memory Sparsity | small,fresh6 | metadata |  |
| 3281 | 2611.37483 | 2026-11 | MuQ-LC: Long-Context Music Representation Adaptation for Guzheng Playing Technique Detection | fresh6 | metadata |  |
| 3282 | 2611.37561 | 2026-11 | DMTP: A Better First Token for Block Drafting via MTP | fresh6 | metadata |  |
| 3283 | 2611.37568 | 2026-11 | Temporal shortcuts confound non-invasive auditory language decoding and motivate shortcut-free evaluation | pos | metadata |  |
| 3284 | 2611.37664 | 2026-11 | A Comparative Reproducibility Study of Jev and Leading Reranking Models | fresh6 | metadata |  |
| 3285 | 2611.37727 | 2026-11 | Granite Docling V2: Technical Report | data | metadata |  |
| 3286 | 2611.37746 | 2026-11 | HistXLS: Cross-Lingual Text Summarization of Historical Documents | fresh6 | metadata |  |
| 3287 | 2611.37751 | 2026-11 | RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architecture | fresh6 | metadata |  |
| 3288 | 2611.37762 | 2026-11 | Universality of certifiably 1-Lipschitz ReLU networks | fresh6 | metadata |  |
| 3289 | 2611.37867 | 2026-11 | Markov Metrical Task Systems | fresh6 | metadata |  |
| 3290 | 2611.37898 | 2026-11 | AnyStitch: Generative Large Parallax Image Stitching | pos | metadata |  |
| 3291 | 2611.37952 | 2026-11 | Native Position Reindexing for Sparse Attention | pos,long | metadata |  |
| 3292 | 2611.38003 | 2026-11 | Taomate-F1: Trajectory-Aware Streaming Audio-Visual Generation from First and Last Frames | fresh6 | metadata |  |
| 3293 | 2611.38025 | 2026-11 | PlayRender: Streaming Neural Rendering for Interactive Worlds | fresh6 | metadata |  |
| 3294 | 2611.38050 | 2026-11 | NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature | fresh6 | metadata |  |
| 3295 | 2611.38102 | 2026-11 | TRITRANS: Spatial-Depth Transformer for 3D Computational Pathology | pos | metadata |  |
| 3296 | 2611.38128 | 2026-11 | Jolia 2: Reconciling Vision-Language Alignment and Dense Visual Learning for 3D CT Foundation Models | fresh6 | metadata |  |
| 3297 | 2611.38151 | 2026-11 | VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation | fresh6 | metadata |  |
| 3298 | 2611.38224 | 2026-11 | Multiplier-less Neural Network Inference for Low-Power Embedded LSTMs | pos | metadata |  |
| 3299 | 2611.38228 | 2026-11 | Does Representation Matching Make Refusal Harder to Ablate? A Controlled Study of Iterated Linear Attacks | distill | metadata |  |
| 3300 | 2611.38311 | 2026-11 | Two Views, Two Strengths: Factorized Contrastive Decoding for Context-Faithful Large Language Models | fresh6 | metadata |  |
| 3301 | 2611.38325 | 2026-11 | Drafting for the Players: Player-Aware Values and Proposals for MOBA Draft Search | fresh6 | metadata |  |
| 3302 | 2611.38342 | 2026-11 | EEG-Video-R1: Do Spatio-Temporal Grounding and Reasoning in Video-LLMs Transfer to Brain Signals? | fresh6 | metadata |  |
| 3303 | 2611.38446 | 2026-11 | Ratio-Free Policy Optimization: A Bias-Variance View of On-Policy Fine-Tuning | fresh6 | metadata |  |
| 3304 | 2611.38447 | 2026-11 | CaDiS: Causal Diffusion Transformer for Streaming Speech Generation | pos,fresh6 | metadata |  |
| 3305 | 2611.38479 | 2026-11 | FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Met | fresh6 | metadata |  |
| 3306 | 2611.38496 | 2026-11 | BFA-WAM: Bridging Future Motion and Robot Action Generation | fresh6 | metadata |  |
| 3307 | 2611.38504 | 2026-11 | Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place | fresh6 | metadata |  |
| 3308 | 2611.38514 | 2026-11 | Machine-Checked Grammar-Constrained Decoding | fresh6 | metadata |  |
| 3309 | 2611.38535 | 2026-11 | Transformer Connectomics: Structural and Functional Connectivity as a Network-Level Lens on Attention Heads | fresh6 | metadata |  |
| 3310 | 2611.38571 | 2026-11 | SLAI T-Rex-V2: Full-Stack Post-Training, RL Infrastructure, and Agentic Modeling for Operations Research on As | fresh6 | metadata |  |
| 3311 | 2611.38572 | 2026-11 | AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding | fresh6 | metadata |  |
| 3312 | 2611.38641 | 2026-11 | FedGEM: Federated Gradient-Energy Guided Multi-metric Aggregation for Federated Few-Shot Learning | fresh6 | metadata |  |
| 3313 | 2611.38688 | 2026-11 | StreamDLM: Streaming Video Understanding with Diffusion Large Language Model | fresh6 | metadata |  |
| 3314 | 2611.38708 | 2026-11 | Projective Steering of In Situ-Identified Attention Heads Improves Directional Relation Prediction in Vision-L | fresh6 | metadata |  |
| 3315 | 2611.38834 | 2026-11 | Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion | fresh6 | metadata |  |
| 3316 | 2611.38895 | 2026-11 | Preserving Short Visual Events for Video Question Answering Under Byte and Token Budgets | byte | metadata |  |
| 3317 | 2611.38935 | 2026-11 | PhyScale: Physically Grounded Object Size Correction in Text-to-Image Generation | pos | metadata |  |
| 3318 | 2611.38980 | 2026-11 | BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Con | fresh6 | metadata |  |
| 3319 | 2611.38994 | 2026-11 | Tell Models Where to Deviate: Fine-Grained Dynamic Residual Steering for Mitigating Hallucinations in Large Vi | fresh6 | metadata |  |
| 3320 | 2611.39084 | 2026-11 | DescOver: Descriptor Overlap Leaks the Image | fresh6 | metadata |  |
| 3321 | 2611.39140 | 2026-11 | SpikeToken: Learning Subword Vocabularies and Tokenizing Bytes with Spiking Networks | byte | metadata |  |
| 3322 | 2611.39144 | 2026-11 | ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models | fresh6 | metadata |  |
| 3323 | 2611.39147 | 2026-11 | Average-Case Lower Bounds For Sparse-Attention LLMs (Or: Why Open-Source LLMs Are Falling Behind?) | long | metadata |  |
| 3324 | 2611.39168 | 2026-11 | TIDEmark: Joint Token Watermarking for Diffusion Language Models via Multi-Marginal Optimal Transport | fresh6 | metadata |  |
| 3325 | 2611.39203 | 2026-11 | Do Time-Series Foundation Models Generalize Across Load? A Leakage-Safe Current-Signature Benchmark for Broken | fresh6 | metadata |  |
| 3326 | 2611.39249 | 2026-11 | Unlocking Hidden Skills of Generalist Robot Policies by Steering Them in the Right Direction | fresh6 | metadata |  |
| 3327 | 2611.39287 | 2026-11 | VeloLoop: Mixture-of-Loops Observation Encoders for Flow-Matching Manipulation Policies | fresh6 | metadata |  |
| 3328 | 2611.39341 | 2026-11 | Cryptanalytic Extraction on a Single Full Transformer Block with Arbitrary Precision | pos | metadata |  |
| 3329 | 2611.39463 | 2026-11 | Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models | fresh6 | metadata |  |
| 3330 | 2611.39484 | 2026-11 | ACORN: AI CO-Scientist Reporting Norms | fresh6 | metadata |  |
| 3331 | 2611.39489 | 2026-11 | Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM | byte | metadata |  |
| 3332 | 2611.39517 | 2026-11 | Does an LLM Need the Citation Sentence? A Field-Ablation Study of Zero- and Few-Shot Citation Intent Classific | fresh6 | metadata |  |
| 3333 | 2611.39543 | 2026-11 | SplitVerify: CPU-GPU Speculative Verification for Exact Long-Context Decoding | long | metadata |  |
| 3334 | 2611.39588 | 2026-11 | Changing the Script Is Not Recovering the Answer: Donor-Content Controls for Multilingual OCR-VQA | fresh6 | metadata |  |
| 3335 | 2611.39687 | 2026-11 | ROTE: Routing-Timescale Framework for Balanced Expert Allocation in MoE-Based Continual Segmentation | fresh6 | metadata |  |
| 3336 | 2611.39694 | 2026-11 | Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents | fresh6 | metadata |  |
| 3337 | 2611.39813 | 2026-11 | PaSM: Parsimonious Certified Routing for Trustworthy Serving of Merged Language Models | fresh6 | metadata |  |
| 3338 | 2611.39820 | 2026-11 | MoP: Mixture of Predictors | fresh6 | metadata |  |
| 3339 | 2611.39834 | 2026-11 | Flow2Act: Learning to Act through Geometrically Grounded Motion Anticipation | fresh6 | metadata |  |
| 3340 | 2611.39838 | 2026-11 | Rethinking On-Policy Distillation in Diffusion Models: Phenomenology and Insights | fresh6 | metadata |  |
| 3341 | 2611.39860 | 2026-11 | Highly accurate population-scale hepato-pancreato-biliary cancer screening with self-evolving trustworthy AI | fresh6 | metadata |  |
| 3342 | 2611.39991 | 2026-11 | Language-Guided Hierarchical Locomotion for Small-Scale Bipedal Robots: From Reinforcement Learning to Voice-C | data | metadata |  |
| 3343 | 2611.39994 | 2026-11 | Glimpse: Exploiting Draft Attention for Bandwidth-Efficient Verification in Mobile Edge Speculative Decoding | fresh6 | metadata |  |
| 3344 | 2611.40008 | 2026-11 | Regional Complementarity and Learned Weighting for Occluded Face Verification | fresh6 | metadata |  |
| 3345 | 2611.40037 | 2026-11 | Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers | fresh6 | metadata |  |
| 3346 | 2611.40042 | 2026-11 | Wowool: High-Throughput Deterministic Symbolic NLP with Multi-Language C-ABI and Project Panama FFM Interopera | fresh6 | metadata |  |
| 3347 | 2611.40086 | 2026-11 | Learning Cultural Vectors for Cross-Cultural Generation | fresh6 | metadata |  |
| 3348 | 2611.40186 | 2026-11 | DUPLEX: A Dual-Plane Architecture for Monitored and Staged Repo-Level Code Repair | fresh6 | metadata |  |
| 3349 | 2611.40264 | 2026-11 | PrefixChain: Compact Prefix Caching for Hybrid LLMs | long | metadata |  |
| 3350 | 2611.40299 | 2026-11 | H-Mem+: Source-Augmented Hierarchical Memory for Budgeted Evidence Matching | fresh6 | metadata |  |
| 3351 | 2611.40301 | 2026-11 | ReCue: Hidden-State Recycling for Vision-Language Speculative Decoding | fresh6 | metadata |  |
| 3352 | 2611.40319 | 2026-11 | Pretraining Linear-Time Foundation Models on Information-Thin SAR Images | fresh6 | metadata |  |
| 3353 | 2611.40323 | 2026-11 | When Does Query Expansion Help Agent Memory? A Multi-Seed Study of Selective Expansion and Gate Reliability | fresh6 | metadata |  |
| 3354 | 2611.40349 | 2026-11 | Does Positional Encoding Matter for Semantic ID-based Generative Recommendation? | pos | metadata |  |
| 3355 | 2611.40386 | 2026-11 | SD-Track: Sparse-to-Dense Amodal Fusion for Question-Guided Tracking | fresh6 | metadata |  |
| 3356 | 2611.40433 | 2026-11 | Streaming Visual Memory for Generative World-Action Models | pos | metadata |  |
| 3357 | 2611.40440 | 2026-11 | CITE: Complementary and Irreplaceable Temporal Evidence for Keyframe Selection | fresh6 | metadata |  |
| 3358 | 2611.40521 | 2026-11 | HyperGPT: Toward Hyperspectral Image Understanding via Multimodal Large Language Models | pos | metadata |  |
| 3359 | 2611.40596 | 2026-11 | When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models | pos,fresh6 | metadata |  |
| 3360 | 2611.40648 | 2026-11 | Computing the Remoteness Function of Exact NIM(n,k) with $n \leq 3k$ | fresh6 | metadata |  |
| 3361 | 2611.40653 | 2026-11 | Answer or Abstain: The Sample Cost of a Confidence Threshold | fresh6 | metadata |  |
| 3362 | 2611.40665 | 2026-11 | An intact blood-wall interface as a transport readout of ejection fraction in echocardiography | fresh6 | metadata |  |
| 3363 | 2611.40667 | 2026-11 | Accelerating Inference in Diffusion and Flow-Matching Models: A Cross-Task Survey from Sampling to System Exec | fresh6 | metadata |  |
| 3364 | 2611.40702 | 2026-11 | Synchronous Verified Semantic Caching: An Empirical Study | fresh6 | metadata |  |
| 3365 | 2611.40727 | 2026-11 | Metropolis Adjusted Implicit Midpoint Langevin Algorithm: A fully implicit ergodic MCMC method | fresh6 | metadata |  |
| 3366 | 2611.40760 | 2026-11 | Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture | fresh6 | metadata |  |
| 3367 | 2611.40881 | 2026-11 | Time-Domain GNLSE Compact Modeling in SPICE for Electro-Optical Co-Simulation | fresh6 | metadata |  |
| 3368 | 2611.40926 | 2026-11 | Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory | ngram,fresh6 | metadata |  |
| 3369 | 2611.40967 | 2026-11 | CORA: Cognitive Representations for Recurrent Episodic Memory in Reinforcement Learning | fresh6 | metadata |  |
| 3370 | 2611.40970 | 2026-11 | Towards True Multispectral Vision-Language Models for Earth Observation | fresh6 | metadata |  |
| 3371 | 2611.41024 | 2026-11 | Predicting phase memory and slow relaxation in synchronized networks | fresh6 | metadata |  |
| 3372 | 2611.41116 | 2026-11 | Reranker Helps, but Not Enough: Towards Strong Poisoning Attacks Against Retrieval-Augmented Generation | fresh6 | metadata |  |
| 3373 | 2611.41127 | 2026-11 | IndexServe: Disaggregating the Indexer as a Service for Efficient Sparse-Attention LLM Serving | long | metadata |  |
| 3374 | 2611.41131 | 2026-11 | Nonuniform Near-Extremal Limits of High-Order Kerr Photon Rings: Critical Inclination, Scaling Laws, and Sourc | small | metadata |  |
| 3375 | 2611.41138 | 2026-11 | VidSum-R1: Optimizing Video-to-Video Summarization with GRPO | fresh6 | metadata |  |
| 3376 | 2611.41218 | 2026-11 | EviDet: Learning Decision-Relevant Evidence for AI-Generated Image Detection and Faithful Explanation | fresh6 | metadata |  |
| 3377 | 2611.41224 | 2026-11 | LiT: Towards Efficient Training for Continual Learning Intelligence | fresh6 | metadata |  |
| 3378 | 2611.41253 | 2026-11 | Small Models Think Better When They Reflect Polycontexturally | fresh6 | metadata |  |
| 3379 | 2611.41307 | 2026-11 | Trust Matters: Unbiased Interleaving for Ranker Selection Under User Trust Bias | fresh6 | metadata |  |
| 3380 | 2611.41367 | 2026-11 | Conflict-Aware Retrieval-Augmented Generation: Knowledge Conflict Detection, Reranking, and Adaptive Context S | fresh6 | metadata |  |
| 3381 | 2611.41371 | 2026-11 | Parametric Recognizability over the Integers | pos | metadata |  |
| 3382 | 2611.41373 | 2026-11 | The Hidden Structure of the Factor Zoo: When Asset Pricing Meets Kolmogorov-Arnold | fresh6 | metadata |  |
| 3383 | 2611.41443 | 2026-11 | Native View Attention: Training-Free Ultra-High-Resolution Image Generation in Linear Time | pos | metadata |  |
| 3384 | 2611.41490 | 2026-11 | RTLuminate: Illuminating RTL Code Generation with Assertion Feedback | fresh6 | metadata |  |
| 3385 | 2611.41492 | 2026-11 | Dynamical Packaging Systems: Evolution, Invariants, and Local-to-Global Realization | fresh6 | metadata |  |
| 3386 | 2611.41510 | 2026-11 | When Does Fine-Tuning Hurt? Cross-Domain Generalization in Low-Resource Cantonese ASR | fresh6 | metadata |  |
| 3387 | 2611.41554 | 2026-11 | What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence | fresh6 | metadata |  |
| 3388 | 2611.41588 | 2026-11 | Don't Forecast the Noise: Latent-Space Pretraining for Time-Series Foundation Models | fresh6 | metadata |  |
| 3389 | 2611.41631 | 2026-11 | What Comes Next? Teens Learning About and Designing Markov Chains Through Unplugged AI Activities | ngram | metadata |  |
| 3390 | 2611.41659 | 2026-11 | Time to Ground: Can GUI Grounding Match Human Efficiency? | fresh6 | metadata |  |
| 3391 | 2611.41742 | 2026-11 | Chiral relations for entanglement in quantum self-phase modulation | fresh6 | metadata |  |
| 3392 | 2611.41807 | 2026-11 | Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions? | fresh6 | metadata |  |
| 3393 | 2611.41870 | 2026-11 | Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer | fresh6 | metadata |  |
| 3394 | 2611.41874 | 2026-11 | Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context | long | metadata |  |
| 3395 | 2611.41903 | 2026-11 | LoopCA: Joint Embodied 4D World Modeling with Looped Computation and Aligned Camera-Action Control | fresh6 | metadata |  |
| 3396 | 2612.00074 | 2026-11 | Polaris-Mist: Fast Reversible Privacy Gateways for Enterprise Cloud LLM and Agent Workflows | fresh6 | metadata |  |
| 3397 | 2612.00091 | 2026-11 | Gradient-Aware Scheduling: Coupling Curriculum and Staleness for Async Reinforcement Learning | data | metadata |  |
| 3398 | 2612.00223 | 2026-11 | Revisiting Rotary Frequencies for Multi-View Attention | pos | metadata |  |
| 3399 | 2612.00256 | 2026-11 | Graph-Aware Token Coarsening for Efficient Transformer-Based Wireless Foundation Models | fresh6 | metadata |  |
| 3400 | 2612.00257 | 2026-11 | Intrinsic sharp and smooth augmented Lagrangian methods for constrained optimization on Riemannian manifolds | fresh6 | metadata |  |
| 3401 | 2612.00288 | 2026-11 | ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays | fresh6 | metadata |  |
| 3402 | 2612.00300 | 2026-11 | Cyber Threat Classification Under Non-Stationary Environments: An Adapt In-Context Learning (Adapt-ICL) Approa | fresh6 | metadata |  |
| 3403 | 2612.00339 | 2026-11 | Knowledge or Capability? Choosing the Model and Its Document as One Decision | fresh6 | metadata |  |
| 3404 | 2612.00364 | 2026-11 | Separating Base-Model and RL Contributions to Math Reasoning Gains | fresh6 | metadata |  |
| 3405 | 2612.00454 | 2026-11 | ChemSteer: Controllable Molecular Generation via Locally Linear Steering in Chemical Language Models | fresh6 | metadata |  |
| 3406 | 2612.00471 | 2026-11 | TERIM: Curriculum-Induced Compositional Specialists for Auditable Cooperative Multi-Agent Reinforcement Learni | data | metadata |  |
| 3407 | 2612.00480 | 2026-11 | Learning to Redirect and Stop: Self-Teaching Control for Reasoning Models | fresh6 | metadata |  |
| 3408 | 2612.00549 | 2026-11 | Recovering LoRA Adapter Weights from Log-Probabilities | fresh6 | metadata |  |
| 3409 | 2612.00553 | 2026-11 | Aria-Structure: Methods for Structural Reasoning in Music | fresh6 | metadata |  |
| 3410 | 2612.02295 | 2026-11 | SkillVec: Extracting Composable Skills via Weight-Space Editing | fresh6 | metadata |  |
| 3411 | 2612.02483 | 2026-11 | When LLMs Meet SBFL: Combining Semantics and Spectra for RTL Bug Localization | fresh6 | metadata |  |
| 3412 | 2612.02487 | 2026-11 | Write, Return, Reserve: KV Memory for Multi-User CPU LLM Servers under a Memory Budget | fresh6 | metadata |  |
| 3413 | 2612.04376 | 2026-11 | Verifier-Guided Repair of LLM-Generated TLA+ Specifications: A Skill-Mediated Agentic Loop for NASA DDMR-26 | fresh6 | metadata |  |
| 3414 | 2612.06332 | 2026-11 | CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding | fresh6 | metadata |  |
| 3415 | 2612.08121 | 2026-11 | BRAID: Band-Gate Routed Attention with Interleaved Detail for Affordable Video Diffusion Transformers | fresh6 | metadata |  |
| 3416 | 2612.11751 | 2026-11 | Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Le | fresh6 | metadata |  |
| 3417 | 2612.19103 | 2026-11 | RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persi | ngram | metadata |  |
| 3418 | 2612.27680 | 2026-11 | TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection | fresh6 | metadata |  |
| 3419 | 2612.28231 | 2026-11 | Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models | fresh6 | metadata |  |
| 3420 | 2612.00644 | 2026-12 | SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding | fresh6 | metadata |  |
| 3421 | 2612.00675 | 2026-12 | Convolutional Dynamic Rotary Positional Encoding | pos | metadata |  |
| 3422 | 2612.00684 | 2026-12 | Alignment Is Not Usefulness: Aspect-Centered Evidence Reasoning for Multimodal Aspect-Based Sentiment Analysis | fresh6 | metadata |  |
| 3423 | 2612.00739 | 2026-12 | Parity Replay: Recovering Unfiltered Rollouts from Filtered LLM Self-Training Logs | fresh6 | metadata |  |
| 3424 | 2612.00761 | 2026-12 | Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers | fresh6 | metadata |  |
| 3425 | 2612.00782 | 2026-12 | MolGPF: A Periodic-Table-Wide Generative Pre-trained Flow Model for 3D Molecules | fresh6 | metadata |  |
| 3426 | 2612.00790 | 2026-12 | Latent Tools and Latent Context: Grounding Generation in Deterministic Sources | byte,fresh6 | metadata |  |
| 3427 | 2612.00817 | 2026-12 | Equal Importance, Not Equal Area: Quantile Tokenization for Vision Backbones | pos | metadata |  |
| 3428 | 2612.00870 | 2026-12 | HybridSpec-CUA: Accelerating Long-Horizon Computer-Use Agents with Hybrid Interfaces via Irreversibility-Aware | fresh6 | metadata |  |
| 3429 | 2612.00952 | 2026-12 | AID-CIF: An AI-Enhanced Dynamic Curriculum Integration Framework for Agent-Mediated Education | data | metadata |  |
| 3430 | 2612.01042 | 2026-12 | Long-term dynamics of a class of stochastic two-strain epidemic models with two-stage vaccination | fresh6 | metadata |  |
| 3431 | 2612.01088 | 2026-12 | Fine-Tuning GridSFM Efficiently: Low-Rank Adaptation of Neural Surrogates for AC Optimal Power Flow | fresh6 | metadata |  |
| 3432 | 2612.01134 | 2026-12 | Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation | fresh6 | metadata |  |
| 3433 | 2612.01168 | 2026-12 | Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs | fresh6 | metadata |  |
| 3434 | 2612.01176 | 2026-12 | Human-like recursion difficulty without human-like memory constraints | fresh6 | metadata |  |
| 3435 | 2612.01206 | 2026-12 | Video-PiD: One-Step High Resolution Streaming Pixel Diffusion Renderer for Video World Models | fresh6 | metadata |  |
| 3436 | 2612.01226 | 2026-12 | Foundation models for predicting human responses: When are they useful, and how do they compare with conventio | fresh6 | metadata |  |
| 3437 | 2612.01267 | 2026-12 | How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models? | s2cited:2612.28608 | metadata |  |
| 3438 | 2612.01273 | 2026-12 | Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization | fresh6 | metadata |  |
| 3439 | 2612.01356 | 2026-12 | VeriScope: Measuring Verification-Ready Verilog Artifacts | fresh6 | metadata |  |
| 3440 | 2612.01443 | 2026-12 | Depth-Wise Reasoning Trajectory Alignment for Extending Large Language Models to Speech | fresh6 | metadata |  |
| 3441 | 2612.01474 | 2026-12 | KENT: Accessory-Based Identity Masking for Privacy-Preserving 3D Facial Avatars | fresh6 | metadata |  |
| 3442 | 2612.01526 | 2026-12 | ProLA: Proprioception-Aware Low-Rank Adaptation for Vision-Language-Action Models | fresh6 | metadata |  |
| 3443 | 2612.01575 | 2026-12 | Xing-Audio4.0-ASR Technical Report | fresh6 | metadata |  |
| 3444 | 2612.01597 | 2026-12 | CurbDrive: Curbing Residual Perturbation via Late-Stage Bounded Reliability Fusion for Safe End-to-End Driving | fresh6 | metadata |  |
| 3445 | 2612.01605 | 2026-12 | Prompt-Based Speculative Decoding for Grammatical Error Correction | fresh6 | metadata |  |
| 3446 | 2612.01682 | 2026-12 | A Hands-On Introduction to Modern Decoder-Only Transformers | byte,pos | metadata |  |
| 3447 | 2612.01701 | 2026-12 | On the Statistical Convergence of Discrete Diffusion Models | fresh6 | metadata |  |
| 3448 | 2612.01703 | 2026-12 | From Words to Hues: How LLM Representations Align with Human Colour-Naming Geometry | fresh6 | metadata |  |
| 3449 | 2612.01722 | 2026-12 | Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models | fresh6 | metadata |  |
| 3450 | 2612.01806 | 2026-12 | Trailblazer: Speculative Trajectory Decoding for Faster Autoregressive Driving VLAs | fresh6 | metadata |  |
| 3451 | 2612.01823 | 2026-12 | Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation | long | metadata |  |
| 3452 | 2612.01887 | 2026-12 | ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement | fresh6 | metadata |  |
| 3453 | 2612.01955 | 2026-12 | When to End, Which to Invoke Next: Transition-Aware Tokenized Procedural Memory for LLMs | fresh6 | metadata |  |
| 3454 | 2612.01956 | 2026-12 | Does Stronger CLIP Generalization Transfer to Zero-Shot Anomaly Detection? | fresh6 | metadata |  |
| 3455 | 2612.01990 | 2026-12 | RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding | fresh6 | metadata |  |
| 3456 | 2612.01998 | 2026-12 | GOCS: Gradient Backpropagation of One Chunk is All You Need for Streaming Video Generation | fresh6 | metadata |  |
| 3457 | 2612.02036 | 2026-12 | SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference | fresh6 | metadata |  |
| 3458 | 2612.02055 | 2026-12 | Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models | fresh6 | metadata |  |
| 3459 | 2612.02056 | 2026-12 | Beyond Pointwise: Learning Global Ranking Preferences for Efficient LLM Reranking | fresh6 | metadata |  |
| 3460 | 2612.02065 | 2026-12 | Not All Evidence Is Equal: Source-Sensitive Calibration in Large Language Models | fresh6 | metadata |  |
| 3461 | 2612.02199 | 2026-12 | STORK: STeps Or Reduced-precision Kernels? | fresh6 | metadata |  |
| 3462 | 2612.02203 | 2026-12 | Deep Learning Transfer and Multimodal Evidence for Sonar UXO Classification | fresh6 | metadata |  |
| 3463 | 2612.02208 | 2026-12 | GovernRAG: Governance of Retrieval and Response Generation | fresh6 | metadata |  |
| 3464 | 2612.02240 | 2026-12 | The Harm Audits Can't See: How Reward-Model Bias Reaches Users | fresh6 | metadata |  |
| 3465 | 2612.02243 | 2026-12 | What and Where: Side-Decoupled Language-Image Pre-Training | fresh6 | metadata |  |
| 3466 | 2612.02272 | 2026-12 | The geometry and topology of 3-periodic tangles: construction, enumeration and analysis | fresh6 | metadata |  |
| 3467 | 2612.02334 | 2026-12 | The Cross-Entropy Gap: Scaling Laws for Sign Descent and Gradient Descent | small | metadata |  |
| 3468 | 2612.02336 | 2026-12 | When do stateful traversals fuse? | fresh6 | metadata |  |
| 3469 | 2612.02551 | 2026-12 | Benchmarking Membership Privacy Risks in Preference-Based LLM Post-Training | fresh6 | metadata |  |
| 3470 | 2612.02679 | 2026-12 | Identifiability of LLaMA-style decoders | pos | metadata |  |
| 3471 | 2612.02712 | 2026-12 | Language as a First-Class Citizen in Multimodal Representation Learning | fresh6 | metadata |  |
| 3472 | 2612.02741 | 2026-12 | CogArch: An Empirical Study of Human-Inspired Components in a Self-Improving Language Model Team | fresh6 | metadata |  |
| 3473 | 2612.02791 | 2026-12 | TePIC: Text-Driven Prototypes for Image Classification | fresh6 | metadata |  |
| 3474 | 2612.02865 | 2026-12 | What Gets Lost in the Mix: Revisiting the Universal Refusal Direction under Multilingual Blending | fresh6 | metadata |  |
| 3475 | 2612.02985 | 2026-12 | LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language  | fresh6 | metadata |  |
| 3476 | 2612.02990 | 2026-12 | DLA: Decomposed Latent Attention for Looped Language Models | fresh6 | metadata |  |
| 3477 | 2612.03029 | 2026-12 | Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error | quant | metadata |  |
| 3478 | 2612.03042 | 2026-12 | Detection-Driven CSI-AoI Effective Capacity Maximization for ISAC Systems Using FBC | fresh6 | metadata |  |
| 3479 | 2612.03043 | 2026-12 | Axolotl: Generation of Area Forecast Discussions From AI Weather Models | fresh6 | metadata |  |
| 3480 | 2612.03052 | 2026-12 | Strassen-Winograd Matrix Multiplies and Apple Silicon: Two Fast Things That Go Fast Together | quant | metadata |  |
| 3481 | 2612.03084 | 2026-12 | Mixing Expertise with Confidence: A Mixture of Experts Framework for Robust Multi-Modal Continual Learning | fresh6 | metadata |  |
| 3482 | 2612.03091 | 2026-12 | Distilling Model-Inherent Reasoning Circuit for Large Language Models | distill | metadata |  |
| 3483 | 2612.03102 | 2026-12 | BiLoopFormer: Reusing a Shared Transformer Stack Forward and Backward for Vision | fresh6 | metadata |  |
| 3484 | 2612.03164 | 2026-12 | TrustGS: Trustworthy 3D Gaussian Splatting via Uncertainty-Modulated Rendering | fresh6 | metadata |  |
| 3485 | 2612.03202 | 2026-12 | Beyond Visual Hallucinations: Benchmarking Video Understanding via Knowledge Conflicts | fresh6 | metadata |  |
| 3486 | 2612.03216 | 2026-12 | Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model | fresh6 | metadata |  |
| 3487 | 2612.03254 | 2026-12 | WD-Mamba: A W-Mamba Diffusion Model for Enhancing Image Synthesis | fresh6 | metadata |  |
| 3488 | 2612.03258 | 2026-12 | Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs | fresh6 | metadata |  |
| 3489 | 2612.03282 | 2026-12 | Harnessing Intact Semantic Representation for Discrete Visual Generation | fresh6 | metadata |  |
| 3490 | 2612.03356 | 2026-12 | GeoDYN: 4D Geometry-Grounded Video Diffusion for Dynamic View Synthesis | fresh6 | metadata |  |
| 3491 | 2612.03368 | 2026-12 | Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level | byte,fresh6 | metadata |  |
| 3492 | 2612.03418 | 2026-12 | LoopD: Diffusion Drafting for Looped Language Models | fresh6 | metadata |  |
| 3493 | 2612.03469 | 2026-12 | Efficient Multi-View 3D Perception by Dynamic Layer Selection (DLS3D) | fresh6 | metadata |  |
| 3494 | 2612.03501 | 2026-12 | Joint Information Freshness and Energy Optimization in Energy-Harvesting Digital Twin Networks | fresh6 | metadata |  |
| 3495 | 2612.03548 | 2026-12 | From World Dynamics to Task Progress: Task-State World Models for Embodied Decision-Making | data | metadata |  |
| 3496 | 2612.03562 | 2026-12 | Diffusion on a Continuous Latent Space for Contextual Combinatorial Optimization | fresh6 | metadata |  |
| 3497 | 2612.03576 | 2026-12 | Far, Not Just Long: What Limits Long-Context Speculative Decoding | fresh6 | metadata |  |
| 3498 | 2612.03585 | 2026-12 | Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA)  | quant | metadata |  |
| 3499 | 2612.03595 | 2026-12 | Not Intruders, but Over-Amplified Directions: Rethinking Forgetting in LoRA and Full Fine-Tuning | fresh6 | metadata |  |
| 3500 | 2612.03596 | 2026-12 | ENCORE: Private Retrieval Beyond Vector Similarity | fresh6 | metadata |  |
| 3501 | 2612.03658 | 2026-12 | Adaptive Quantization in Generative Flow Networks for Probabilistic Sequential Prediction | fresh6 | metadata |  |
| 3502 | 2612.03683 | 2026-12 | Looked Up, Not Reconstructed: Vision-Language Models Retrieve Each Box Coordinate at Its Own Decoding Steps | pos | metadata |  |
| 3503 | 2612.03838 | 2026-12 | MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Sili | fresh6 | metadata |  |
| 3504 | 2612.03861 | 2026-12 | From Pre-Attentive Pop-Out to Diagnostic Meaning: How CNNs and Vision Transformers Use Color from Early to Dee | fresh6 | metadata |  |
| 3505 | 2612.03875 | 2026-12 | SP-ViSD: Student-Paced Visual Curriculum for Self-Distillation of Vision-Language Models | data | metadata |  |
| 3506 | 2612.03897 | 2026-12 | Beyond Static Policies: Deployment-Time Intelligence Across the Execution Timeline of Vision-Language-Action M | fresh6 | metadata |  |
| 3507 | 2612.03958 | 2026-12 | Beyond Pseudo-Labeling: Retrieval-Augmented Visual Tuning for Semi-Supervised Learning in the Wild | ngram | metadata |  |
| 3508 | 2612.04034 | 2026-12 | Sequential Stopping Rules for LLM Reasoning | long | metadata |  |
| 3509 | 2612.04051 | 2026-12 | PACE: Progress Actively-internalized Conditioning Execution for Long-horizon Manipulation | fresh6 | metadata |  |
| 3510 | 2612.04098 | 2026-12 | U-MVP: Encode Locally, Decode Globally for Feed-Forward 3D Gaussian Splatting | fresh6 | metadata |  |
| 3511 | 2612.04106 | 2026-12 | Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to R | fresh6 | metadata |  |
| 3512 | 2612.04126 | 2026-12 | Standing on the Shoulders of Giants: Bug-Aware Automated GUI Testing via Retrieval Augmentation | ngram | metadata |  |
| 3513 | 2612.04227 | 2026-12 | Additive write-time verification corrects early-committed visual errors | fresh6 | metadata |  |
| 3514 | 2612.04233 | 2026-12 | An Empirical Comparison of Pretraining Objectives for EEG Foundation Models | fresh6 | metadata |  |
| 3515 | 2612.04275 | 2026-12 | Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization | quant | metadata |  |
| 3516 | 2612.04294 | 2026-12 | Cadence: Regulating the Speculation Externality in LLM Serving | fresh6 | metadata |  |
| 3517 | 2612.04352 | 2026-12 | Praxis-1: From Video Pretraining to Robot Control | fresh6 | metadata |  |
| 3518 | 2612.04359 | 2026-12 | WAMderer: Spatially Grounded World-Action Model for Coherent Traversals | pos | metadata |  |
| 3519 | 2612.04363 | 2026-12 | Lightning Context Parallel | fresh6 | metadata |  |
| 3520 | 2612.04403 | 2026-12 | Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting | fresh6 | metadata |  |
| 3521 | 2612.04447 | 2026-12 | Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation | fresh6 | metadata |  |
| 3522 | 2612.04520 | 2026-12 | Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights | fresh6 | metadata |  |
| 3523 | 2612.04563 | 2026-12 | Global Design Flood Curves with Uncertainty from a Density Neural Network Trained on Flood Records | fresh6 | metadata |  |
| 3524 | 2612.04592 | 2026-12 | BeliefTAP: Point Tracking under Identity Ambiguity with a Tracker-Agnostic Learnable Belief Filter | fresh6 | metadata |  |
| 3525 | 2612.04632 | 2026-12 | Learning as an Anisotropic Fixed Point of Gradient-Induced Geometry: Depth Coarse-Graining, Weight-Activity Du | fresh6 | metadata |  |
| 3526 | 2612.04651 | 2026-12 | Isolation-Aware Migration from Legacy Relational Databases to Distributed SQL: Measuring and Containing Transa | fresh6 | metadata |  |
| 3527 | 2612.04814 | 2026-12 | DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR | fresh6 | metadata |  |
| 3528 | 2612.04850 | 2026-12 | CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization | quant,fresh6 | metadata |  |
| 3529 | 2612.04866 | 2026-12 | When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It:A Knowledge--Action Gap on Tabular and SQL  | fresh6 | metadata |  |
| 3530 | 2612.04869 | 2026-12 | The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding | fresh6 | metadata |  |
| 3531 | 2612.04873 | 2026-12 | Qure-VL: Long-Tail Automated Radiology Report Generation | data | metadata |  |
| 3532 | 2612.04932 | 2026-12 | PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos | fresh6 | metadata |  |
| 3533 | 2612.04961 | 2026-12 | Fast Exact Local-Quench Dynamics via Toeplitz Principal Minors | fresh6 | metadata |  |
| 3534 | 2612.04978 | 2026-12 | Agent Memory Scaling Laws for Verified Trainium Kernel Generation | data | metadata |  |
| 3535 | 2612.04985 | 2026-12 | A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application a | quant | metadata |  |
| 3536 | 2612.05038 | 2026-12 | OccReason-KITTI: A Benchmark for 3D Occlusion Reasoning | fresh6 | metadata |  |
| 3537 | 2612.05048 | 2026-12 | Native Draft Architectures for Speculative Decoding in the Coding Era | fresh6 | metadata |  |
| 3538 | 2612.05082 | 2026-12 | LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors | fresh6 | metadata |  |
| 3539 | 2612.05083 | 2026-12 | Turing Equivalence and Characterizing P with Chain of Continuous Thought Softmax Transformers | pos,fresh6 | metadata |  |
| 3540 | 2612.05085 | 2026-12 | WSDD11: A Comprehensive Benchmark Dataset and Baseline for Wheat Disease Recognition | pos | metadata |  |
| 3541 | 2612.05130 | 2026-12 | Normative Anatomical Modelling for Fair Glaucoma Diagnosis in Vision-Language Models | fresh6 | metadata |  |
| 3542 | 2612.05132 | 2026-12 | Training-Free Improvement with Translation-Instruction Soft-Token Injection for Indonesian Retrieval Augmented | ngram | metadata |  |
| 3543 | 2612.05140 | 2026-12 | Fixed-Point Smoothing for Group-Wise Quantization | fresh6 | metadata |  |
| 3544 | 2612.05195 | 2026-12 | DLL: Deep Latent Learning via Layer-Wise Latent Supervision | fresh6 | metadata |  |
| 3545 | 2612.05198 | 2026-12 | Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English | fresh6 | metadata |  |
| 3546 | 2612.05210 | 2026-12 | SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding | fresh6 | metadata |  |
| 3547 | 2612.05214 | 2026-12 | Global Patterns of English: Accent Variation and Language Relationships in Self-Supervised Speech Representati | fresh6 | metadata |  |
| 3548 | 2612.05231 | 2026-12 | When Does Fine-Tuning Overtake Prompting? An Accuracy and Cost Analysis of Small Language Models on Narrow Tas | fresh6 | metadata |  |
| 3549 | 2612.05239 | 2026-12 | Belay That Token: Free Spatial Priors for Semi-Supervised Hierarchical Multi-Label Classification | byte | metadata |  |
| 3550 | 2612.05245 | 2026-12 | Adaptive Synchronous Text Stream Refinement via Monotonic Latency-Aware Training | fresh6 | metadata |  |
| 3551 | 2612.05252 | 2026-12 | CurveK: Throughput-Curve Estimation for Batched Speculative Decoding | fresh6 | metadata |  |
| 3552 | 2612.05271 | 2026-12 | VeilPRBench: Can Code Review Agents Catch Vulnerabilities in Pull Requests That Resolve Real Issues? | fresh6 | metadata |  |
| 3553 | 2612.05412 | 2026-12 | When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agent | fresh6 | metadata |  |
| 3554 | 2612.05414 | 2026-12 | Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop | fresh6 | metadata |  |
| 3555 | 2612.05443 | 2026-12 | Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models | fresh6 | metadata |  |
| 3556 | 2612.05452 | 2026-12 | Photo2Pano: Calibration-Free Cross-Modal Camera Orientation and Field-of-View Estimation by Matching Photograp | fresh6 | metadata |  |
| 3557 | 2612.05460 | 2026-12 | Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling | fresh6 | metadata |  |
| 3558 | 2612.05484 | 2026-12 | Can LLM Agents Program Model Safety? Exploring Autonomous Safety Control in Weight Space | fresh6 | metadata |  |
| 3559 | 2612.05507 | 2026-12 | VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training | fresh6 | metadata |  |
| 3560 | 2612.05572 | 2026-12 | LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs | fresh6 | metadata |  |
| 3561 | 2612.05597 | 2026-12 | Effective Dimension of Natural Language Representations | fresh6 | metadata |  |
| 3562 | 2612.05650 | 2026-12 | When Does a Small VLA Pay Off? A Controlled Study of SmolVLA, Diffusion Policy and ACT on PushT and ALOHA | fresh6 | metadata |  |
| 3563 | 2612.05672 | 2026-12 | Beyond the Drafting Boundary: Bi-Grained Self-Speculative Decoding via Verifier-Aligned Draft Subnets | fresh6 | metadata |  |
| 3564 | 2612.05714 | 2026-12 | Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls | quant | metadata |  |
| 3565 | 2612.05757 | 2026-12 | CARAT: Contrast-Aware Token-Normalized Rollout Allocation for Efficient Group-Relative Policy Optimization | fresh6 | metadata |  |
| 3566 | 2612.05766 | 2026-12 | Multi-Camera for Multi-Illuminant White Balance | fresh6 | metadata |  |
| 3567 | 2612.05786 | 2026-12 | Detection-Aware Beam Scheduling for Multi-Target Tracking in Phased-Array Radar Using Whittle-Index-Initialize | fresh6 | metadata |  |
| 3568 | 2612.05871 | 2026-12 | GenesisPi: Bidirectional Attention and Multi-Teacher Distillation for Embodied Spatial Reasoning | fresh6 | metadata |  |
| 3569 | 2612.05921 | 2026-12 | XPool: A Zero-Redundancy, Near-Zero-Overhead Multi-Tier KV Pool for Sparse-Attention LLM Serving | attn | metadata |  |
| 3570 | 2612.05940 | 2026-12 | MosaicAttention: Dual-Pooled Sparse Attention for Accelerating Multi-View 3D Geometry Transformers | attn,fresh6 | metadata |  |
| 3571 | 2612.05958 | 2026-12 | Tracing Perceptual Transfer in Vision-Language Models via Model Merging | fresh6 | metadata |  |
| 3572 | 2612.06035 | 2026-12 | A Hybrid Vision Framework for Autonomous Driving in the FIRA Urban Challenge | fresh6 | metadata |  |
| 3573 | 2612.06109 | 2026-12 | RSPrune: Removal-Sensitivity-Guided Visual Token Pruning for Ultra-High-Resolution Remote Sensing MLLMs | fresh6 | metadata |  |
| 3574 | 2612.06124 | 2026-12 | PlanSimArt: Image-Grounded Structural Planning with a Multimodal Large Language Model for Simulation-Ready Art | fresh6 | metadata |  |
| 3575 | 2612.06162 | 2026-12 | E8Q: Near-Optimal Low-Bit Vector Quantization Leveraging E8 Lattice Geometry for Fast Vector Search | fresh6 | metadata |  |
| 3576 | 2612.06192 | 2026-12 | Fast Training, Faster Inference: Mask-Driven Multi-Token Prediction for Speech LLMs | fresh6 | metadata |  |
| 3577 | 2612.06203 | 2026-12 | Cost-Effective Maintenance of Requirements-Test Alignment via Quantized LLMs | quant | metadata |  |
| 3578 | 2612.06227 | 2026-12 | HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding | speed,fresh6 | metadata |  |
| 3579 | 2612.06276 | 2026-12 | Not Every Token Deserves Softmax | attn | metadata |  |
| 3580 | 2612.06303 | 2026-12 | What Extra Euler Steps Reveal About Residual Networks: Feature Dynamics in Weight-Tied and Untied Stages | fresh6 | metadata |  |
| 3581 | 2612.06316 | 2026-12 | LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers | fresh6 | metadata |  |
| 3582 | 2612.06382 | 2026-12 | An instance of size 7 with no weakly stable matching for three-sided matching with cyclic preferences | fresh6 | metadata |  |
| 3583 | 2612.06439 | 2026-12 | Flux Learns to Write | fresh6 | metadata |  |
| 3584 | 2612.06513 | 2026-12 | Small-Scale Magnetic Flux Ropes Near Earth with Hybrid Simulations: 2. Magnetospheric Impact | pos | metadata |  |
| 3585 | 2612.06553 | 2026-12 | Ranking Beyond Retrieval: Bounded Personalization, LLM Reranking and Exact-Name Resolution for Enterprise MCP  | fresh6 | metadata |  |
| 3586 | 2612.06572 | 2026-12 | Pair-Decoupled Rotary Position Embeddings: Resolving Cross-Image Phase Collisions and 2D Collapse in Vision-La | pos | metadata |  |
| 3587 | 2612.06578 | 2026-12 | Embedding Initialization from Pre-trained Language Models: Procrustes-Aligned Embeddings for Improved Training | fresh6 | metadata |  |
| 3588 | 2612.06652 | 2026-12 | E4EL: CRF-Based Efficient Zero-Shot End-to-End Framework for E-Commerce Entity Linking | fresh6 | metadata |  |
| 3589 | 2612.06673 | 2026-12 | Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization | quant,fresh6 | metadata |  |
| 3590 | 2612.06676 | 2026-12 | Learning to See Through Language: An Exploration of Language Modeling's Effect on Visual Representations | fresh6 | metadata |  |
| 3591 | 2612.06716 | 2026-12 | Beyond Signature Speed:Post-Quantum Attestation for Large-Scale PLC Deployments | fresh6 | metadata |  |
| 3592 | 2612.06719 | 2026-12 | KANRoute: Learned Adaptive Expert Routing for Energy-Efficient Mixture-of-Experts Language Models | fresh6 | metadata |  |
| 3593 | 2612.06721 | 2026-12 | Rethinking Text-First Pretraining for Audio Language Models | fresh6 | metadata |  |
| 3594 | 2612.06770 | 2026-12 | AffineUp: Rethinking Feature Upsampling through Supervision and Representation | pos | metadata |  |
| 3595 | 2612.06791 | 2026-12 | DeltaFlow: Extending Systolic Arrays from GEMM to Gated DeltaNet Attention | long | metadata |  |
| 3596 | 2612.06811 | 2026-12 | Cross-Model Circuit Discovery | fresh6 | metadata |  |
| 3597 | 2612.06892 | 2026-12 | Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking | fresh6 | metadata |  |
| 3598 | 2612.06913 | 2026-12 | Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention | attn | metadata |  |
| 3599 | 2612.06928 | 2026-12 | Fast and Slow Thinking in AI | fresh6 | metadata |  |
| 3600 | 2612.06960 | 2026-12 | Motion-Language Alignment Without Paired Motion-Text Supervision | fresh6 | metadata |  |
| 3601 | 2612.07005 | 2026-12 | CED-Loop: Depth Looping for Memory-Bound Decoder Inference | fresh6 | metadata |  |
| 3602 | 2612.07018 | 2026-12 | Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Th | fresh6 | metadata |  |
| 3603 | 2612.07061 | 2026-12 | Cost-Gated Semantic Query Plan Arbitration and Data-Model-Invariant Five-Mode MCP Decision Dispatch Across Rel | fresh6 | metadata |  |
| 3604 | 2612.07090 | 2026-12 | MaD-WAM: Unified Masked Discrete World-Action Modeling | fresh6 | metadata |  |
| 3605 | 2612.07162 | 2026-12 | Large DRT Model: Brute-Force Deconvolution of Impedance Spectra | fresh6 | metadata |  |
| 3606 | 2612.07185 | 2026-12 | Large and Moderate Deviations for the Hayashi--Yoshida Estimator and the Correlation Estimator under Even--Odd | fresh6 | metadata |  |
| 3607 | 2612.07197 | 2026-12 | Pandora's Box with Disappearing Boxes: An Unconditional Half and Its Limits | fresh6 | metadata |  |
| 3608 | 2612.07240 | 2026-12 | GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs | quant | metadata |  |
| 3609 | 2612.07299 | 2026-12 | Lightweight Language Models for Entity Resolution to Smart Data Models: Benchmarks across the Compute Continuu | fresh6 | metadata |  |
| 3610 | 2612.07324 | 2026-12 | From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation | ngram | metadata |  |
| 3611 | 2612.07352 | 2026-12 | Embedding Metagenomes via Parameter-Efficient Fine-Tuning | fresh6 | metadata |  |
| 3612 | 2612.07364 | 2026-12 | Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor | fresh6 | metadata |  |
| 3613 | 2612.07395 | 2026-12 | MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale | attn,long | metadata |  |
| 3614 | 2612.07397 | 2026-12 | DeltaSR: Spiking Video Upscaling with Online Alertness Tuning | fresh6 | metadata |  |
| 3615 | 2612.07467 | 2026-12 | Lean-Blockchain Agentic Coding: Certifying Existing Python in Lean 4 | data,fresh6 | metadata |  |
| 3616 | 2612.07486 | 2026-12 | Rate, class, and the missing conserved quantity in language models | fresh6 | metadata |  |
| 3617 | 2612.07564 | 2026-12 | Dual Encoder Vision Language Model for Transductive Zero-shot Land Usage Classification | fresh6 | metadata |  |
| 3618 | 2612.07568 | 2026-12 | Theory of Adaptation and Retention | fresh6 | metadata |  |
| 3619 | 2612.07578 | 2026-12 | Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech | fresh6 | metadata |  |
| 3620 | 2612.07603 | 2026-12 | Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving | attn,quant | metadata |  |
| 3621 | 2612.07618 | 2026-12 | Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text | pos | metadata |  |
| 3622 | 2612.07624 | 2026-12 | Jinx: Explainable Duplicate Warnings for Pull Requests from Coding Agents | fresh6 | metadata |  |
| 3623 | 2612.07680 | 2026-12 | Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models | fresh6 | metadata |  |
| 3624 | 2612.07701 | 2026-12 | STORM: Simplicial Topological Recurrent Models | fresh6 | metadata |  |
| 3625 | 2612.07723 | 2026-12 | Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models | fresh6 | metadata |  |
| 3626 | 2612.07762 | 2026-12 | Vision-Language Identity Reranking for Text-to-Image Person Retrieval | fresh6 | metadata |  |
| 3627 | 2612.07792 | 2026-12 | HaarSAE: A Concept Is a Neighbourhood, Not an Atom | fresh6 | metadata |  |
| 3628 | 2612.07885 | 2026-12 | No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents | attn | metadata |  |
| 3629 | 2612.07896 | 2026-12 | Sparse Autoencoder Features Causally Influence Active-Site Token Predictions | fresh6 | metadata |  |
| 3630 | 2612.07985 | 2026-12 | StereoViT: Stereo Vision Transformer for Robust Robot Manipulation | fresh6 | metadata |  |
| 3631 | 2612.08134 | 2026-12 | Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on  | s2cited:2612.28608 | metadata |  |
| 3632 | 2612.08149 | 2026-12 | The Shape of Speculation: Efficient Draft Topology for Speculative Jacobi Decoding in Autoregressive Image Gen | fresh6 | metadata |  |
| 3633 | 2612.08152 | 2026-12 | Closing Equivariance Shortcuts: Per-Channel Normalized Regularization, Cross-Architecture Symmetry Transfer, a | fresh6 | metadata |  |
| 3634 | 2612.08211 | 2026-12 | SPIRIT: Speed-Driven Online Adaptation for Self-Speculative Decoding | speed,fresh6 | metadata |  |
| 3635 | 2612.08258 | 2026-12 | Geometry and Causal Effects of Truth Directions During Roleplay | fresh6 | metadata |  |
| 3636 | 2612.08302 | 2026-12 | Towards Certified Robustness of Feature-Engineered Malware Detectors via Randomized Smoothing | byte | metadata |  |
| 3637 | 2612.08309 | 2026-12 | Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models | fresh6 | metadata |  |
| 3638 | 2612.08325 | 2026-12 | prompt2adapter: From a Task Description to a System 1.5 Adapter | fresh6 | metadata |  |
| 3639 | 2612.08326 | 2026-12 | Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs | fresh6 | metadata |  |
| 3640 | 2612.08384 | 2026-12 | Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It | fresh6 | metadata |  |
| 3641 | 2612.08388 | 2026-12 | Muon can fail silently on small blocks | attn | metadata |  |
| 3642 | 2612.08392 | 2026-12 | Count what repeats, spell what is rare: memories filled by counting mostly recall seen text | ngram,fresh6 | metadata |  |
| 3643 | 2612.08436 | 2026-12 | Online Penalty Parameter Adaptation for ADMM: From Convex Theory to Nonconvex AI Workloads | quant | metadata |  |
| 3644 | 2612.08456 | 2026-12 | Chatting with the Earth: Seismic Data Processing via Multimodal Time-Series Language Models | fresh6 | metadata |  |
| 3645 | 2612.08457 | 2026-12 | SPECTOR: Spectral Tree Operator Realization for Time-Series Priors | long | metadata |  |
| 3646 | 2612.08469 | 2026-12 | LongShot: Query-Aware Embedding Spaces for Long-Tailed Image Search in Multimodal Retrieval-Augmented Generati | ngram | metadata |  |
| 3647 | 2612.08478 | 2026-12 | SimpleFold2: Efficient Biomolecular Co-folding with Transformers | fresh6 | metadata |  |
| 3648 | 2612.08480 | 2026-12 | SN-Bridge: Stabilizing Off-Policy LLM Reinforcement Learning via Joint Self-Normalization | quant | metadata |  |
| 3649 | 2612.08618 | 2026-12 | A Two-Sided Market for Priority after a PropAMM Update on Ethereum: Empirical Evidence and Design | fresh6 | metadata |  |
| 3650 | 2612.08622 | 2026-12 | DAPC: Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference | long | metadata |  |
| 3651 | 2612.08653 | 2026-12 | Base-Preserving Boundary Calibration for LLM-Enhanced Sequential Recommendation | fresh6 | metadata |  |
| 3652 | 2612.08694 | 2026-12 | FRESH: Keeping Residual Caches Fresh to Track Full Attention in Sparse Diffusion Transformers | attn | metadata |  |
| 3653 | 2612.08724 | 2026-12 | Foundation Model Challenge for Ultrasound Image Analysis | fresh6 | metadata |  |
| 3654 | 2612.08728 | 2026-12 | Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention | attn | metadata |  |
| 3655 | 2612.08732 | 2026-12 | Q-REM: Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation | fresh6 | metadata |  |
| 3656 | 2612.08794 | 2026-12 | The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX | fresh6 | metadata |  |
| 3657 | 2612.08796 | 2026-12 | Balmer Degeneracies and Paschen Diagnostics in Little Red Dots | fresh6 | metadata |  |
| 3658 | 2612.08821 | 2026-12 | Scale, Timing, and Structure Outside the Experts: Auditing Expert Specialisation in a Financial Mixture-of-Exp | fresh6 | metadata |  |
| 3659 | 2612.08831 | 2026-12 | Experimental evaluation of quantum physically unclonable functions on cloud-accessible quantum processors | fresh6 | metadata |  |
| 3660 | 2612.08874 | 2026-12 | LoopTransX: Lossless Acceleration of Looped Transformer Decoding on Mobile NPUs | fresh6 | metadata |  |
| 3661 | 2612.08878 | 2026-12 | Event-driven state-adaptive spiking GNNs for sparse temporal graph forecasting | fresh6 | metadata |  |
| 3662 | 2612.08888 | 2026-12 | Constrained Trajectory Optimization for Inference-Time Logic Recovery in Small Language Models | fresh6 | metadata |  |
| 3663 | 2612.08905 | 2026-12 | SAMTeacher: Student-Conditioned Online Pseudo-Label Regeneration for Weakly Supervised Camouflaged Object Dete | fresh6 | metadata |  |
| 3664 | 2612.08924 | 2026-12 | A Coercive Reformulation and Trust-Region Newton Method for the Largest C-Eigenvalue of Piezoelectric-Type Ten | fresh6 | metadata |  |
| 3665 | 2612.08932 | 2026-12 | Where the Answer Takes Shape: Shape-Change Peaks Mark Computational Boundaries in LLMs | fresh6 | metadata |  |
| 3666 | 2612.08952 | 2026-12 | GlanceAttn: Glance-Compensated Sparse Attention for Video Diffusion | attn | metadata |  |
| 3667 | 2612.08990 | 2026-12 | NucEngram: Conditional n-gram Memory for DNA Language Models | ngram,data | metadata |  |
| 3668 | 2612.09011 | 2026-12 | Desi Agent: Code-Labelled Distillation Makes a 3B Model a Safer Multilingual Banking Agent than Its 14B Teache | fresh6 | metadata |  |
| 3669 | 2612.09014 | 2026-12 | SARA: Spatially-Aware Relation Alignment with Dynamic Scope Control for Retrieval-Augmented Medical Vision-Lan | ngram | metadata |  |
| 3670 | 2612.09015 | 2026-12 | JELLO: Learning to Loop Diffusion Transformers for Reward Alignment | fresh6 | metadata |  |
| 3671 | 2612.09039 | 2026-12 | A Training-Free LLM-based Agentic System for Natural-Language-Guided Customized Power Grid Model Generation | fresh6 | metadata |  |
| 3672 | 2612.09047 | 2026-12 | Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models | fresh6 | metadata |  |
| 3673 | 2612.09048 | 2026-12 | Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs | attn | metadata |  |
| 3674 | 2612.09075 | 2026-12 | Unveiling Compact Objects with Radial Velocity and Astrometry: I. A Sample from 35 Million Radial Velocities a | fresh6 | metadata |  |
| 3675 | 2612.09079 | 2026-12 | LLMGD: Compressing LLMs with Layerwise Geodesic Distances | quant | metadata |  |
| 3676 | 2612.09088 | 2026-12 | Fair Image Classifiers Under Unknown Distribution Shifts | distill | metadata |  |
| 3677 | 2612.09093 | 2026-12 | Long-Form Knowledge Graph-to-Text Generation | fresh6 | metadata |  |
| 3678 | 2612.09098 | 2026-12 | TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Mode | fresh6 | metadata |  |
| 3679 | 2612.09117 | 2026-12 | Locality and redundancy: attempts at learning without end-to-end back-propagation | fresh6 | metadata |  |
| 3680 | 2612.09140 | 2026-12 | Constraints on interacting viscous dark matter in $w_0w_a$CDM Universe using DESI DR2, Pantheon+, cosmic chron | fresh6 | metadata |  |
| 3681 | 2612.09221 | 2026-12 | TASC: Sparse Attention for Video Diffusion with User-Specified Speedup Targets | attn | metadata |  |
| 3682 | 2612.09241 | 2026-12 | Where Can a Modular Robot Change Shape? Joint Route, Morphology, and Site Selection under Transition Feasibili | fresh6 | metadata |  |
| 3683 | 2612.09280 | 2026-12 | Tastiera: A Hybrid Lexicon and Language-Model Approach to Diacritic Restoration, Spelling Correction and Word  | ngram,fresh6 | metadata |  |
| 3684 | 2612.09298 | 2026-12 | Once Generated, Many Times Served: Characterizing and Exploiting Content Recycling in Deep Research Agent Infe | speed,fresh6 | metadata |  |
| 3685 | 2612.09347 | 2026-12 | Fine-Tuned or Just Prompted? Pitfalls in Evaluating Reasoning Compression for Small Language Models | fresh6 | metadata |  |
| 3686 | 2612.09359 | 2026-12 | Localizing Hallucinations:Weakly Supervised Spatio-Temporal Uncertainty Quantification in LLM Activations | fresh6 | metadata |  |
| 3687 | 2612.09375 | 2026-12 | VCompactor: Learning Compact Vision Tokens for Frozen VLMs | fresh6 | metadata |  |
| 3688 | 2612.09388 | 2026-12 | Do LLM Agents Know When They Will Fail? Probing Trajectory-Level Outcome Signals in Interactive Decision-Makin | fresh6 | metadata |  |
| 3689 | 2612.09393 | 2026-12 | An elliptic-blending Reynolds-stress model with a regular wall-vanishing scale variable | fresh6 | metadata |  |
| 3690 | 2612.09421 | 2026-12 | Beyond Encoder Tokens: Learning Query Prefixes for Autoregressive Editing | fresh6 | metadata |  |
| 3691 | 2612.09422 | 2026-12 | EduRAG: A Retrieval-Augmented Chatbot for Open Educational Resource Discovery | ngram | metadata |  |
| 3692 | 2612.09434 | 2026-12 | RIPPLE: Exploiting Token Stability Propagation for Efficient Diffusion LLM Decoding | fresh6 | metadata |  |
| 3693 | 2612.09485 | 2026-12 | Marginalizing Temporal Answers for Training-Free Video Anomaly Detection | fresh6 | metadata |  |
| 3694 | 2612.09503 | 2026-12 | HarnessArch: An Agentic Framework for Requirement-driven Architecture Design and Exploration | fresh6 | metadata |  |
| 3695 | 2612.09510 | 2026-12 | Improving Survival Prediction with Heterogeneous Auxiliary Information: A Concordance-Based Transfer Approach | fresh6 | metadata |  |
| 3696 | 2612.09512 | 2026-12 | SPoC: Training-Free Selective Positional Control for High-Resolution Remote-Sensing Diffusion | pos | metadata |  |
| 3697 | 2612.09539 | 2026-12 | BRIM: Beyond Reference for Identity-Preserving Makeup Synthesis | data | metadata |  |
| 3698 | 2612.09566 | 2026-12 | EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding | speed,fresh6 | metadata |  |
| 3699 | 2612.09580 | 2026-12 | Logical Bell-State Verification with Limited Syndrome Information | fresh6 | metadata |  |
| 3700 | 2612.09588 | 2026-12 | MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving | attn,fresh6 | metadata |  |
| 3701 | 2612.09614 | 2026-12 | Permutation-equivariant String and Dilaton equations in quantum K-theory | fresh6 | metadata |  |
| 3702 | 2612.09634 | 2026-12 | Depth Hybrid Attention | long | metadata |  |
| 3703 | 2612.09637 | 2026-12 | GeoScaleSeg: Scale-Consistent Instruction-Driven Segmentation for Remote Sensing | fresh6 | metadata |  |
| 3704 | 2612.09642 | 2026-12 | Persona in the Window: Text and Stale KV Cache as Two Representational Stores | fresh6 | metadata |  |
| 3705 | 2612.09645 | 2026-12 | Explicit Strongly Polynomial Bounds for Mean-Payoff and Parity Games | fresh6 | metadata |  |
| 3706 | 2612.09666 | 2026-12 | Gradient Eligibility Is Not Learning Utility: Hidden Curricula in Vision-Language RL | data,fresh6 | metadata |  |
| 3707 | 2612.09748 | 2026-12 | ViPFixer: View-Aware Video Diffusion with Anchored Photographic Memory for Repairing 3D Gaussian Splatting Ren | pos | metadata |  |
| 3708 | 2612.09752 | 2026-12 | Sparse Scene Encoding with Foveated View Set Transformers | fresh6 | metadata |  |
| 3709 | 2612.09756 | 2026-12 | Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models | fresh6 | metadata |  |
| 3710 | 2612.09773 | 2026-12 | Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds | quant | metadata |  |
| 3711 | 2612.09790 | 2026-12 | FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration | fresh6 | metadata |  |
| 3712 | 2612.09835 | 2026-12 | Words as Coordinates: Replacing Sparse Autoencoders with Counterfactual Lexical Bases | fresh6 | metadata |  |
| 3713 | 2612.09934 | 2026-12 | MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment | attn,speed | metadata |  |
| 3714 | 2612.09976 | 2026-12 | Depth as a Unified Knob: Hidden-State Rotation Co-Governs Reasoning and Safety in Loop LMs | ssm,fresh6 | metadata |  |
| 3715 | 2612.09983 | 2026-12 | Averages Hide Needles: Tilted Chunk Summaries with Exact Outliers for Long-Context Attention | attn | metadata |  |
| 3716 | 2612.10011 | 2026-12 | Searching for planetary normal modes in the rings of Uranus | fresh6 | metadata |  |
| 3717 | 2612.10015 | 2026-12 | Structured and Causally Constrained Neural Dynamics for Target-Mediated Drug Disposition | fresh6 | metadata |  |
| 3718 | 2612.10040 | 2026-12 | MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays | data | metadata |  |
| 3719 | 2612.10057 | 2026-12 | IAR: Impact-Aware Recovery Scheduling for Resource-Constrained ML Feature Pipelines | fresh6 | metadata |  |
| 3720 | 2612.10062 | 2026-12 | Center-Based Predictive Information for Pruning and Explainability of Mamba-Based EEG Classifiers: A Case Stud | fresh6 | metadata |  |
| 3721 | 2612.10082 | 2026-12 | RePDepth: Redesigning Lightweight Monocular Depth Estimation Beyond Straightforward Scaling | speed | metadata |  |
| 3722 | 2612.10086 | 2026-12 | Sample-Efficient Self-Training and Self-Play for Large Language Models | data,fresh6 | metadata |  |
| 3723 | 2612.10092 | 2026-12 | Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling | attn | metadata |  |
| 3724 | 2612.10095 | 2026-12 | Catching and Repairing Parallax Blindness in Feed-Forward 3D Reconstruction | fresh6 | metadata |  |
| 3725 | 2612.10133 | 2026-12 | Global Time, Local Blocks: Generating Minute-Long Videos from Action Schedules | fresh6 | metadata |  |
| 3726 | 2612.10139 | 2026-12 | Which Tool Writes the Bytes? Measuring How AI Agents Produce PDF Documents | byte | metadata |  |
| 3727 | 2612.10177 | 2026-12 | SealWM: Structured Visual World Model for Reinforcement Learning | ssm | metadata |  |
| 3728 | 2612.10185 | 2026-12 | Compressed Yet More Agreeable? Evaluating and Understanding Impact of Quantization on Sycophancy in Large Lang | quant,fresh6 | metadata |  |
| 3729 | 2612.10204 | 2026-12 | A Scaling Law for Injected Knowledge over Occurrence Frequency, Model Size, and Token Budget | small | metadata |  |
| 3730 | 2612.10208 | 2026-12 | Wander, Don't Drift: Controlling Radial Excess in Latent Reasoning | fresh6 | metadata |  |
| 3731 | 2612.10249 | 2026-12 | HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning | fresh6 | metadata |  |
| 3732 | 2612.10261 | 2026-12 | Every Token Counts: Mass-Preserving Visual Token Compression for Video LLMs | quant | metadata |  |
| 3733 | 2612.10291 | 2026-12 | AI Token Economics: A Cross-Layer Cost Model for LLM Inference on GPU, Optical, and CXL Memory Infrastructure | quant | metadata |  |
| 3734 | 2612.10301 | 2026-12 | How Mixture-of-Experts (MoE) Workloads Shape Reconfiguration Timing in Optical Interconnects | fresh6 | metadata |  |
| 3735 | 2612.10360 | 2026-12 | A Memory You Can't Recall Is No Memory at All: MEMENTO for Query-Agnostic KV Cache Compression in Multi-Turn I | fresh6 | metadata |  |
| 3736 | 2612.10366 | 2026-12 | SemWM: Data-Efficient Streaming World Models with Semantic Action Priors | fresh6 | metadata |  |
| 3737 | 2612.10368 | 2026-12 | Post-Hoc Domain-Specific Subject Refinement for Generated Commercial Imagery | fresh6 | metadata |  |
| 3738 | 2612.10375 | 2026-12 | EvECam: Joint Frame Synthesis and Exposure Fusion with Events and Video Diffusion | pos | metadata |  |
| 3739 | 2612.10422 | 2026-12 | Distributed Natural Policy Gradient Primal-Dual Methods for Constrained Multi-Agent Reinforcement Learning | fresh6 | metadata |  |
| 3740 | 2612.10457 | 2026-12 | MXI-PhysICL: Adapting Robotic Manipulation to Unseen Physics from Routine Interactions | fresh6 | metadata |  |
| 3741 | 2612.10463 | 2026-12 | Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models | fresh6 | metadata |  |
| 3742 | 2612.10478 | 2026-12 | PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation | ngram | metadata |  |
| 3743 | 2612.10495 | 2026-12 | Fused Geospatial Embeddings for Compact Neural Representations: A Winning Solution to the Embed2Scale Challeng | fresh6 | metadata |  |
| 3744 | 2612.10498 | 2026-12 | Continual Multilingual Automatic Speech Recognition Expansion via Identity-Guided Acoustic Modulation | fresh6 | metadata |  |
| 3745 | 2612.10504 | 2026-12 | Revealing Object Localization Mechanisms via Implicit Coordinates and Scale in LVLMs | pos | metadata |  |
| 3746 | 2612.10513 | 2026-12 | LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models | speed,fresh6 | metadata |  |
| 3747 | 2612.10526 | 2026-12 | Preferential dynamic modeling with forward-backward smoothing | ssm | metadata |  |
| 3748 | 2612.10571 | 2026-12 | Factor Forcing: Distillation Beyond Teacher Matching for Streaming Talking Avatars | fresh6 | metadata |  |
| 3749 | 2612.10577 | 2026-12 | StructRecon: Robust Prior-Guided Neural Mapping under Trajectory-Constrained Degraded Geometry | fresh6 | metadata |  |
| 3750 | 2612.10623 | 2026-12 | HARLEY: Measuring single-turn misalignment under user pressure with matched controls | fresh6 | metadata |  |
| 3751 | 2612.10625 | 2026-12 | UniGen: Towards Unified Multimodal Generative Modeling for Simultaneous Language-Guided Speech and Image Synth | fresh6 | metadata |  |
| 3752 | 2612.10628 | 2026-12 | StudentProbe: What Survives Distillation in Training-Free Video Diffusion Acceleration | attn,fresh6 | metadata |  |
| 3753 | 2612.10638 | 2026-12 | Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning | ngram,distill | metadata |  |
| 3754 | 2612.10685 | 2026-12 | Extracting Parameters from Deep Transformers | pos | metadata |  |
| 3755 | 2612.10718 | 2026-12 | HyProt: A Long-Context Hybrid Attention-SSM Protein Language Model and a Matched Comparison with Transformers | ssm,long | metadata |  |
| 3756 | 2612.10750 | 2026-12 | P2Lane: Perspective-Guided Adaptive Polar Modeling for Monocular 3D Lane Detection | pos | metadata |  |
| 3757 | 2612.10817 | 2026-12 | Verifying and Repairing LLM Reasoning When Step Dependencies Are Uncertain | fresh6 | metadata |  |
| 3758 | 2612.10917 | 2026-12 | Quantum Spectral Adapter: Parameter-Efficient Fine-Tuning of Large Language Models via Spectral-Block Paramete | fresh6 | metadata |  |
| 3759 | 2612.10955 | 2026-12 | CrossReplay: Prefix Caching Across Hybrid Language Models | ssm | metadata |  |
| 3760 | 2612.10974 | 2026-12 | Evaluation of a Cross-Domain SSL-Pretrained Point-Cloud Encoder on Aerial LiDAR | fresh6 | metadata |  |
| 3761 | 2612.10981 | 2026-12 | Auditing and Extending Constant-Memory Hybrid Reasoning Models: Theory, Intervention-Based Diagnostics, and Tr | speed | metadata |  |
| 3762 | 2612.11071 | 2026-12 | LynnReal-Omni 2.0: Scaling Agentic Multimodal Video Models with a Director LLM for 1080p Film Production and W | fresh6 | metadata |  |
| 3763 | 2612.11086 | 2026-12 | Temperature Guidance For Robust Reward Conditioning In Diffusion Planning | fresh6 | metadata |  |
| 3764 | 2612.11217 | 2026-12 | Gradient descent algorithm for lower-level constrained bilevel optimisation | fresh6 | metadata |  |
| 3765 | 2612.11234 | 2026-12 | Multiplicative renormalization of the quark-sector Schwinger-Dyson equations | fresh6 | metadata |  |
| 3766 | 2612.11247 | 2026-12 | Complete Basis Canonicalization of Laplacian Eigenspaces with Moment n-Tuples | pos,fresh6 | metadata |  |
| 3767 | 2612.11251 | 2026-12 | Cross-Token Linear Adapter Modules for Efficient Text-to-Image Finetuning of Diffusion Transformers | attn | metadata |  |
| 3768 | 2612.11257 | 2026-12 | Support Vector Machines as Degenerate Fermi and Bose Systems: Exclusion, Residual Entropy and Condensation in  | fresh6 | metadata |  |
| 3769 | 2612.11291 | 2026-12 | Input-Output Identification of Rhythmic Hybrid Dynamical Systems via Discrete-Time Harmonic Transfer Functions | ssm | metadata |  |
| 3770 | 2612.11300 | 2026-12 | Saliency-Conditioned Nonlinear Representation Learning for Infrared Small Target Detection | fresh6 | metadata |  |
| 3771 | 2612.11315 | 2026-12 | Post-training LLMs could have parameter updates with power-law decayed spectra under Hadamard division | fresh6 | metadata |  |
| 3772 | 2612.11327 | 2026-12 | Pretrained Vision Transformers for Wood Microscopy via Masked Siamese Networks | fresh6 | metadata |  |
| 3773 | 2612.11345 | 2026-12 | Leveraging API Documentation for Constraint-Aware Fuzzing | fresh6 | metadata |  |
| 3774 | 2612.11346 | 2026-12 | cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Pa | fresh6 | metadata |  |
| 3775 | 2612.11389 | 2026-12 | Just Point Transformers | pos | metadata |  |
| 3776 | 2612.11484 | 2026-12 | MiniMax-M4: Scaling Model Intelligence Under Compute Constraints | attn,speed | metadata |  |
| 3777 | 2612.11526 | 2026-12 | Co-RAG: Cognitive-Distortion-Aware Retrieval-Augmented Generation for Emotional Support | ngram | metadata |  |
| 3778 | 2612.11532 | 2026-12 | Detection Is Not Protection: What Public Audits Certify After LLM Reranking | fresh6 | metadata |  |
| 3779 | 2612.11542 | 2026-12 | Learning from Relative Difficulty: Reducing the Sample-Noise Confound in Diffusion Models | fresh6 | metadata |  |
| 3780 | 2612.11552 | 2026-12 | TEMPURA: TEMPoral Understanding via Rerouting of Activations to Deeper Layers in Video MLLMs | fresh6 | metadata |  |
| 3781 | 2612.11555 | 2026-12 | It Speaks Like Me, but Can It Speak for Me? Curating Mimetic Agents for Delegated Workplace Communication | fresh6 | metadata |  |
| 3782 | 2612.11575 | 2026-12 | SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors | speed | metadata |  |
| 3783 | 2612.11602 | 2026-12 | MIRAGE: Unlocking Proactive Video Understanding from Image Streams | long | metadata |  |
| 3784 | 2612.11674 | 2026-12 | Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill | attn | metadata |  |
| 3785 | 2612.11688 | 2026-12 | Credit Without Context: Rethinking Execution Accuracy in Retrieval-Augmented Text-to-SQL | ngram | metadata |  |
| 3786 | 2612.11692 | 2026-12 | When Do Library Optimizations Speed Up Applications? A Historical Study with Retrobench | fresh6 | metadata |  |
| 3787 | 2612.11711 | 2026-12 | Action Decision Models for Computer Use | fresh6 | metadata |  |
| 3788 | 2612.11810 | 2026-12 | Coreference Signals in Pretrained Language Model Attention | fresh6 | metadata |  |
| 3789 | 2612.11811 | 2026-12 | On the Compression Signatures of Musical Audio | fresh6 | metadata |  |
| 3790 | 2612.11826 | 2026-12 | Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Pl | fresh6 | metadata |  |
| 3791 | 2612.11849 | 2026-12 | Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions | fresh6 | metadata |  |
| 3792 | 2612.11856 | 2026-12 | Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Opt | data,fresh6 | metadata |  |
| 3793 | 2612.11857 | 2026-12 | Copying Up to Coincidence: Sharp Prices of Novelty and Privacy in Generative Sampling | fresh6 | metadata |  |
| 3794 | 2612.11873 | 2026-12 | A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning | fresh6 | metadata |  |
| 3795 | 2612.11878 | 2026-12 | PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks | quant | metadata |  |
| 3796 | 2612.11880 | 2026-12 | EdenLive: Real-Time Generative Rendering from Any Visual Reference | fresh6 | metadata |  |
| 3797 | 2612.11902 | 2026-12 | A polynomial method for solving the Bethe Ansatz equations | fresh6 | metadata |  |
| 3798 | 2612.11923 | 2026-12 | Robust Tree Species Classification from Point Clouds with Multi-View Density Projections and a Vision Foundati | fresh6 | metadata |  |
| 3799 | 2612.11928 | 2026-12 | Tracing the cosmic web and impact of baryonic physics in CAMELS | fresh6 | metadata |  |
| 3800 | 2612.11983 | 2026-12 | Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLM | fresh6 | metadata |  |
| 3801 | 2612.12010 | 2026-12 | LAMP: Efficient Online Video Understanding via Read-While-Write KV Cache | fresh6 | metadata |  |
| 3802 | 2612.12042 | 2026-12 | Three Million Models Are Not Three Million Compilation Problems | fresh6 | metadata |  |
| 3803 | 2612.12067 | 2026-12 | DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs | fresh6 | metadata |  |
| 3804 | 2612.12129 | 2026-12 | SAM 3D-Video: Temporally Coherent Online Object Reconstruction | fresh6 | metadata |  |
| 3805 | 2612.12137 | 2026-12 | High-Capacity Multi-Copy Quantum Key Distribution via Hypercontractive Complexity Games | fresh6 | metadata |  |
| 3806 | 2612.12142 | 2026-12 | Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective | fresh6 | metadata |  |
| 3807 | 2612.12167 | 2026-12 | Bicameral: Memory-Efficient Transformer via Latent Tensor Rematerialization | quant,fresh6 | metadata |  |
| 3808 | 2612.12200 | 2026-12 | A Cross-Sample Consistency Test of Baryonic Feedback with Fast Radio Burst Dispersion Measures and the Kinemat | fresh6 | metadata |  |
| 3809 | 2612.12258 | 2026-12 | Gaze as Images: Evaluating Frozen Vision-Language Encoders for Distinguishing Autism Subgroups by IQ | fresh6 | metadata |  |
| 3810 | 2612.12326 | 2026-12 | Preserved Solar Flux-Rope Cores in Magnetic Clouds: Identification and Winding-Density Signatures | pos | metadata |  |
| 3811 | 2612.12334 | 2026-12 | Demand-Aware Visual-Token Transmission for Multi-User Wireless-Edge VLM Inference | fresh6 | metadata |  |
| 3812 | 2612.12344 | 2026-12 | StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation | attn | metadata |  |
| 3813 | 2612.12381 | 2026-12 | Stochastic Linear--Quadratic Control with Interval Constraints | fresh6 | metadata |  |
| 3814 | 2612.12385 | 2026-12 | LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models | ssm,distill,fresh6 | metadata |  |
| 3815 | 2612.12407 | 2026-12 | Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models | fresh6 | metadata |  |
| 3816 | 2612.12433 | 2026-12 | Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers | pos,fresh6 | metadata |  |
| 3817 | 2612.12434 | 2026-12 | RiboLoop: A parameter-efficient and interpretable RNA foundation Model | fresh6 | metadata |  |
| 3818 | 2612.12439 | 2026-12 | GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents | quant,fresh6 | metadata |  |
| 3819 | 2612.12464 | 2026-12 | A Fix Is a Specification: Synthesizing Vulnerability Detection Rules with Provable Alert Bounds | ssm | metadata |  |
| 3820 | 2612.12477 | 2026-12 | DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection | ssm | metadata |  |
| 3821 | 2612.12556 | 2026-12 | LUR Framework: Solving Nonconvex Inequality-Constrained Problems with Unconstrained Algorithms at Their Optima | fresh6 | metadata |  |
| 3822 | 2612.12642 | 2026-12 | S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning | fresh6 | metadata |  |
| 3823 | 2612.12664 | 2026-12 | Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese | ngram | metadata |  |
| 3824 | 2612.12678 | 2026-12 | Nothing to Attend To: Redundancy, Not Synergy, in Multimodal Molecular Property Prediction | fresh6 | metadata |  |
| 3825 | 2612.12682 | 2026-12 | Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness | fresh6 | metadata |  |
| 3826 | 2612.12686 | 2026-12 | Laplacian Moment Features for Graph Neural Networks with Applications to Telecommunications Fraud Detection | fresh6 | metadata |  |
| 3827 | 2612.12722 | 2026-12 | A Tile-Based Sparse Grouped-Query Attention Accelerator for Long-Context LLMs | attn,long,fresh6 | metadata |  |
| 3828 | 2612.12740 | 2026-12 | FineDent: Findings-Centric Dental Vision-Language Representations through Joint Understanding and Generation | data | metadata |  |
| 3829 | 2612.12749 | 2026-12 | EndoVLG: Region-to-Region Vision-Language Modeling for Endoscopy Report Generation | fresh6 | metadata |  |
| 3830 | 2612.12774 | 2026-12 | Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning | fresh6 | metadata |  |
| 3831 | 2612.12775 | 2026-12 | SDForcer: Cell-Local Surface-Distance Forcing for O-Voxel Shape Autoencoding | fresh6 | metadata |  |
| 3832 | 2612.12791 | 2026-12 | NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Diseas | ngram,fresh6 | metadata |  |
| 3833 | 2612.12846 | 2026-12 | TopoLearner: Topological Continual Learning for Large Language Models | fresh6 | metadata |  |
| 3834 | 2612.12852 | 2026-12 | Bigger Is Not Better: Inverse Scaling and Arbitration Failure in Counterfactual Visual Grounding | fresh6 | metadata |  |
| 3835 | 2612.12889 | 2026-12 | Depth Is Not Enough: Compositional Generalization in Looped Transformers | pos | metadata |  |
| 3836 | 2612.12912 | 2026-12 | VGGT-$Δ$: 3D Change Detection Made Easy | fresh6 | metadata |  |
| 3837 | 2612.12933 | 2026-12 | Poisson-Kernel Attention Initialization for Sparse MoE Pretraining | fresh6 | metadata |  |
| 3838 | 2612.12939 | 2026-12 | Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention | attn | metadata |  |
| 3839 | 2612.12944 | 2026-12 | ShenBao: Dynamic Discrete Lower Envelopes under Structured Function Updates | fresh6 | metadata |  |
| 3840 | 2612.12945 | 2026-12 | SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space | fresh6 | metadata |  |
| 3841 | 2612.12952 | 2026-12 | Explainable Hallucination Detection for Critical Token Identification Based on Log-probs | ssm | metadata |  |
| 3842 | 2612.12960 | 2026-12 | Architecture-aware Kimi Delta Attention Inference on AMX CPUs | attn | metadata |  |
| 3843 | 2612.12962 | 2026-12 | CAMEL: Capability-Aware Motif Self-Evolution for Video LLMs | fresh6 | metadata |  |
| 3844 | 2612.12987 | 2026-12 | ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching | fresh6 | metadata |  |
| 3845 | 2612.13092 | 2026-12 | Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M | pos | metadata |  |
| 3846 | 2612.13134 | 2026-12 | The SRG/eROSITA all-sky survey. Gas density profiles and universality in the eRASS1 galaxy cluster sample | fresh6 | metadata |  |
| 3847 | 2612.13135 | 2026-12 | Metallic quantum anomalous Hall effect in a topological crystalline insulator | fresh6 | metadata |  |
| 3848 | 2612.13219 | 2026-12 | EnMem: Experience as Intuitive Encoder Memory | fresh6 | metadata |  |
| 3849 | 2612.13226 | 2026-12 | Securing LLM-Based Resume Parsing Systems from Adversarial Document Threats | fresh6 | metadata |  |
| 3850 | 2612.13310 | 2026-12 | Chemical Knowledge Distilled from Language Models Improves Environmental Biodegradability Prediction of Small  | distill | metadata |  |
| 3851 | 2612.13358 | 2026-12 | Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3 | attn | metadata |  |
| 3852 | 2612.13362 | 2026-12 | Hyperbolic Embedding Layers for Language Modeling | fresh6 | metadata |  |
| 3853 | 2612.13364 | 2026-12 | Retrieval-Augmented Activation Steering for Fine-Grained Molecule Editing | ngram | metadata |  |
| 3854 | 2612.13385 | 2026-12 | Scaling Looped Language Models: Regularization and Efficiency in Depth | fresh6 | metadata |  |
| 3855 | 2612.13428 | 2026-12 | Improving Hybrid Attention for Efficient Autoregressive Video Generation | fresh6 | metadata |  |
| 3856 | 2612.13432 | 2026-12 | From theoretical to practical identifiability in autoregressive state-space models | ssm | metadata |  |
| 3857 | 2612.13444 | 2026-12 | DoZero: Tiny Portuguese Embedding Models Trained from Scratch | fresh6 | metadata |  |
| 3858 | 2612.13455 | 2026-12 | ALiBi-Bench: Activity-Linked Inter-location Benchmark for Compositional Geo-Temporal Grounding in Urban Scenes | pos | metadata |  |
| 3859 | 2612.13460 | 2026-12 | Vision-language models as zero-shot annotators for animal pose estimation | fresh6 | metadata |  |
| 3860 | 2612.13492 | 2026-12 | MobileMambaV2: Scaling Multi-Receptive Visual Mamba Networks | ssm | metadata |  |
| 3861 | 2612.13531 | 2026-12 | The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse | pos,fresh6 | metadata |  |
| 3862 | 2612.13541 | 2026-12 | dLLMSlice: Elastic SM Partitioning and Layer-Preemptible Refresh for Diffusion LLM Serving | fresh6 | metadata |  |
| 3863 | 2612.13543 | 2026-12 | Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models | fresh6 | metadata |  |
| 3864 | 2612.13583 | 2026-12 | Tight Round-Trip Loss Bounds for Metric and Asymmetric TSP with Heatmap Predictions | fresh6 | metadata |  |
| 3865 | 2612.13607 | 2026-12 | TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale | fresh6 | metadata |  |
| 3866 | 2612.13613 | 2026-12 | VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms | speed | metadata |  |
| 3867 | 2612.13625 | 2026-12 | FOVIS: FOveated VISion for Ultra-High-Resolution Remote Sensing Reasoning | speed | metadata |  |
| 3868 | 2612.13627 | 2026-12 | Blaze: Portable ML Compilation From Plain Loops for Humans and Agents | fresh6 | metadata |  |
| 3869 | 2612.13667 | 2026-12 | Are Correct Causal Answers Decodable Even When Model Behavior Is Weak? | fresh6 | metadata |  |
| 3870 | 2612.13790 | 2026-12 | BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores | long | metadata |  |
| 3871 | 2612.13803 | 2026-12 | Statistical Mechanics of One-Dimensional Long Range Quantum Systems: Complex Time Evolution and Transfer Opera | fresh6 | metadata |  |
| 3872 | 2612.13836 | 2026-12 | Anisotropy of dark matter profiles as a function of galaxy surface brightness: predictions from hydrodynamical | fresh6 | metadata |  |
| 3873 | 2612.13901 | 2026-12 | ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum | speed,fresh6 | metadata |  |
| 3874 | 2612.13933 | 2026-12 | Scalable Rollout Generation for Generative Driving Simulators | speed,fresh6 | metadata |  |
| 3875 | 2612.13965 | 2026-12 | Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-A | ngram | metadata |  |
| 3876 | 2612.13987 | 2026-12 | Learning to Route with Fuzzy Radial Sets for Text-Guided Segmentation | attn | metadata |  |
| 3877 | 2612.14014 | 2026-12 | BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts | fresh6 | metadata |  |
| 3878 | 2612.14018 | 2026-12 | Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and  | fresh6 | metadata |  |
| 3879 | 2612.14019 | 2026-12 | KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression | byte | metadata |  |
| 3880 | 2612.14073 | 2026-12 | Gaia Data Release 4: The parallax and 3D geometry of the Large Magellanic Cloud | fresh6 | metadata |  |
| 3881 | 2612.14117 | 2026-12 | NETSTOP: Network-Aware Test-Time Scaling for LLM Reasoning at the Edge | fresh6 | metadata |  |
| 3882 | 2612.14127 | 2026-12 | SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking | fresh6 | metadata |  |
| 3883 | 2612.14147 | 2026-12 | Layer-Wise Analysis of SAM 2.1 Hiera-B+ Visual Encoder Representations for Flow-Based Anomaly Localization | fresh6 | metadata |  |
| 3884 | 2612.14176 | 2026-12 | NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels | fresh6 | metadata |  |
| 3885 | 2612.14177 | 2026-12 | Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell | attn | metadata |  |
| 3886 | 2612.14184 | 2026-12 | PUG: Prior-Guided Anisotropy for Expressive 3D Gaussian Human Avatars | fresh6 | metadata |  |
| 3887 | 2612.14202 | 2026-12 | Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope | fresh6 | metadata |  |
| 3888 | 2612.14213 | 2026-12 | TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference | fresh6 | metadata |  |
| 3889 | 2612.14222 | 2026-12 | From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models | fresh6 | metadata |  |
| 3890 | 2612.14224 | 2026-12 | Is Bias-Free Architecture Really Free? | attn,pos,quant | metadata |  |
| 3891 | 2612.14231 | 2026-12 | QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation | attn | metadata |  |
| 3892 | 2612.14234 | 2026-12 | Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back | fresh6 | metadata |  |
| 3893 | 2612.14237 | 2026-12 | Rolling KV Caches for Efficient Streaming Inference of Time-Series Foundation Models | fresh6 | metadata |  |
| 3894 | 2612.14239 | 2026-12 | Knack: Sample-Efficient On-the-Job Learning for Fixed-Option and Ranking Tasks | fresh6 | metadata |  |
| 3895 | 2612.14268 | 2026-12 | Autoencoders with Learnable Activation Achieve Optimal Reconstruction on Nonlinear Manifolds | fresh6 | metadata |  |
| 3896 | 2612.14279 | 2026-12 | AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference | long,fresh6 | metadata |  |
| 3897 | 2612.14334 | 2026-12 | Perturbation-Prior Routing Regularization for Sparse Visual Expert Adapters | fresh6 | metadata |  |
| 3898 | 2612.14344 | 2026-12 | Tandem: Keeping Every Agent Program Fast with Program-Aware KV Reuse | fresh6 | metadata |  |
| 3899 | 2612.14345 | 2026-12 | Investigating the Impact of Robot Degree of Redundancy on Learning from Demonstration | fresh6 | metadata |  |
| 3900 | 2612.14382 | 2026-12 | GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Em | ngram | metadata |  |
| 3901 | 2612.14412 | 2026-12 | Annotation-Grounded Evaluation of Self-Generated Text Effects in Closed-Loop Streaming Video LLMs | fresh6 | metadata |  |
| 3902 | 2612.14415 | 2026-12 | ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA | fresh6 | metadata |  |
| 3903 | 2612.14418 | 2026-12 | RAM-i-DEQ: Physics-Informed Warm-Starting of Deep Equilibrium Models for Accelerated MRI Reconstruction | arch | metadata |  |
| 3904 | 2612.14420 | 2026-12 | HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV | speed,fresh6 | metadata |  |
| 3905 | 2612.14422 | 2026-12 | Rhapsody: Efficient LLM Decoding at Scale via GPU-CSD Orchestration | attn,long | metadata |  |
| 3906 | 2612.14464 | 2026-12 | REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models | fresh6 | metadata |  |
| 3907 | 2612.14493 | 2026-12 | Logical IQP circuits with in-place entangling gates on a neutral atom quantum processor | fresh6 | metadata |  |
| 3908 | 2612.14543 | 2026-12 | Jumpin' Jack Flash: Enabling Long-context Decoding at Scale with ASU | attn,long | metadata |  |
| 3909 | 2612.14568 | 2026-12 | Mono4D: Lifting Single-Image 3D Gaussian Reconstruction to Coherent 4D Scenes from Monocular Videos | speed | metadata |  |
| 3910 | 2612.14597 | 2026-12 | Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation | ngram | metadata |  |
| 3911 | 2612.14598 | 2026-12 | VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents | speed,pos,fresh6 | metadata |  |
| 3912 | 2612.14621 | 2026-12 | Patch-Sheaf Residual Matching for Local-to-Global Coherence in Latent Diffusion Models | fresh6 | metadata |  |
| 3913 | 2612.14631 | 2026-12 | Latent Motion Alignment for Video Diffusion | fresh6 | metadata |  |
| 3914 | 2612.14636 | 2026-12 | Scaling Trajectory Evolution for Long-Horizon Search Agents | fresh6 | metadata |  |
| 3915 | 2612.14657 | 2026-12 | VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models | fresh6 | metadata |  |
| 3916 | 2612.14682 | 2026-12 | Loss Goes Down, the Robot Picks the Wrong Bowl: Embodied Priors Make Coding Agents Lifelong Robot Learners | fresh6 | metadata |  |
| 3917 | 2612.14706 | 2026-12 | Data-Driven Predictive Control for Autonomous Driving | ssm | metadata |  |
| 3918 | 2612.14710 | 2026-12 | Vectaix C1: Bilingual and Multimodal Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Mo | fresh6 | metadata |  |
| 3919 | 2612.14712 | 2026-12 | Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model | ssm,fresh6 | metadata |  |
| 3920 | 2612.14742 | 2026-12 | GRIPS: Evidence-grounded RAG for Sustainable Public Procurement | fresh6 | metadata |  |
| 3921 | 2612.14777 | 2026-12 | Object Anchor:Scaling Instance-Centric Generative Video Rendering | pos | metadata |  |
| 3922 | 2612.14792 | 2026-12 | Trust-Region Guided Selective Representation Transfer for Prompt-Based Continual Learning | fresh6 | metadata |  |
| 3923 | 2612.14800 | 2026-12 | Multi-Timescale RAN Intelligent Control: Coordinating Network Slicing and Radio Unit Advanced Sleep Modes for  | fresh6 | metadata |  |
| 3924 | 2612.14809 | 2026-12 | Model Averaging for Density-Convoluted Support Vector Machines | fresh6 | metadata |  |
| 3925 | 2612.14817 | 2026-12 | SRNLJSCC: Adaptive Deep Joint Source-Channel Coding with Self-Referential Nested Learning | ssm | metadata |  |
| 3926 | 2612.14857 | 2026-12 | Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk  | ngram | metadata |  |
| 3927 | 2612.14885 | 2026-12 | Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading | fresh6 | metadata |  |
| 3928 | 2612.14893 | 2026-12 | Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving | fresh6 | metadata |  |
| 3929 | 2612.14895 | 2026-12 | BeamMamba: Multi-Scale State Space Modeling for Efficient Wi-Fi Beamforming Feedback Classification | ssm | metadata |  |
| 3930 | 2612.14905 | 2026-12 | Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes | fresh6 | metadata |  |
| 3931 | 2612.14922 | 2026-12 | CzurDoc: A Two-Stage Multitask Pipeline for Document Rectification and Mode-Conditioned Enhancement | fresh6 | metadata |  |
| 3932 | 2612.15002 | 2026-12 | Global View Transformer for Finger Kinematics Decoding from Short Temporal Windows with Sparse Electrode Sets  | fresh6 | metadata |  |
| 3933 | 2612.15005 | 2026-12 | LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models | ssm,speed | metadata |  |
| 3934 | 2612.15035 | 2026-12 | Fine-Grained Wind Turbine Reliability Analytics and a Quantitative FMEA Foundation Enabled by Corroborating Se | ssm | metadata |  |
| 3935 | 2612.15038 | 2026-12 | ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG | pos | metadata |  |
| 3936 | 2612.15066 | 2026-12 | SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment | fresh6 | metadata |  |
| 3937 | 2612.15153 | 2026-12 | RFspkSSM: Spiking State Space Models for Efficient Radar Target Recognition | ssm | metadata |  |
| 3938 | 2612.15158 | 2026-12 | RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing | pos | metadata |  |
| 3939 | 2612.15161 | 2026-12 | Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation | fresh6 | metadata |  |
| 3940 | 2612.15196 | 2026-12 | LLM-Powered Intrusion Detection Systems for Unmanned Aerial Vehicles | fresh6 | metadata |  |
| 3941 | 2612.15197 | 2026-12 | UnifiedSparse: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving | attn | metadata |  |
| 3942 | 2612.15222 | 2026-12 | When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation | fresh6 | metadata |  |
| 3943 | 2612.15249 | 2026-12 | HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses | fresh6 | metadata |  |
| 3944 | 2612.15284 | 2026-12 | Urgency-Aware Order Assignment for On-Demand Meal Delivery Platforms | fresh6 | metadata |  |
| 3945 | 2612.15290 | 2026-12 | ContextDepth: Boosting Metric Depth Estimation via Richer Context | fresh6 | metadata |  |
| 3946 | 2612.15303 | 2026-12 | Can a Language Model Lose Its Global Workspace Without Changing Its Behavior? | quant | metadata |  |
| 3947 | 2612.15310 | 2026-12 | Activation Steering and the Dynamics of Language Model Sampling | pos | metadata |  |
| 3948 | 2612.15311 | 2026-12 | Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for Recurrent Language Models | ssm | metadata |  |
| 3949 | 2612.15337 | 2026-12 | VolGauss: Learning Compact Gaussian Representations for Interactive Volume Visualization | fresh6 | metadata |  |
| 3950 | 2612.15338 | 2026-12 | C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis | data | metadata |  |
| 3951 | 2612.15355 | 2026-12 | GASS: Graph-Aware Sensor Scheduling for Heterogeneous Sensor Networks | fresh6 | metadata |  |
| 3952 | 2612.15364 | 2026-12 | DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation | ngram | metadata |  |
| 3953 | 2612.15379 | 2026-12 | FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs | quant | metadata |  |
| 3954 | 2612.15402 | 2026-12 | MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing | fresh6 | metadata |  |
| 3955 | 2612.15448 | 2026-12 | Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization | fresh6 | metadata |  |
| 3956 | 2612.15449 | 2026-12 | Time-Domain Similarity Search on a Reconfigurable CAM with Latch-Based Top-1 and Fixed-Radius Selection | fresh6 | metadata |  |
| 3957 | 2612.15467 | 2026-12 | MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design | ssm | metadata |  |
| 3958 | 2612.15486 | 2026-12 | CROSSBOW: Efficient Cross-gated 4D Representation Refinement Built On Frozen Weights for High-Resolution Recon | fresh6 | metadata |  |
| 3959 | 2612.15594 | 2026-12 | QUBO Formulations of Optimized Finite State Machine Sequences | fresh6 | metadata |  |
| 3960 | 2612.15602 | 2026-12 | Galactic rotation curves from non-Dirichlet General Relativity without dark matter | fresh6 | metadata |  |
| 3961 | 2612.15642 | 2026-12 | Phase-space relic density for a secluded dark sector with no large mass hierarchy | fresh6 | metadata |  |
| 3962 | 2612.15653 | 2026-12 | Multi-messenger probes of heavy dark matter in intermediate-mass black hole spikes | fresh6 | metadata |  |
| 3963 | 2612.15728 | 2026-12 | SparseHBF: Efficient KV Management for Native Sparse Attention on High-Bandwidth Flash | attn,long,fresh6 | metadata |  |
| 3964 | 2612.15731 | 2026-12 | HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference | attn,long | metadata |  |
| 3965 | 2612.15732 | 2026-12 | Task Adaptation Preferentially Improves Shared Regulatory-Effect Prediction in Genomic Language Models | fresh6 | metadata |  |
| 3966 | 2612.15734 | 2026-12 | HealDA v2: Scaling AI data assimilation until it outperforms its own training target | fresh6 | metadata |  |
| 3967 | 2612.15746 | 2026-12 | Carbon-Aware Load Shifting Across Multiple Buses: Increasing Accuracy and Impact through Validity-Constrained  | fresh6 | metadata |  |
| 3968 | 2612.15798 | 2026-12 | Beyond the Homogeneity Wall: A System-Level Perspective on Emerging Accelerators for Heterogeneous Agent Servi | speed | metadata |  |
| 3969 | 2612.15803 | 2026-12 | vCheck: Formally Verified Checkpointing for LLM Training | byte | metadata |  |
| 3970 | 2612.15818 | 2026-12 | Healing Unlocks Deep Cross-Layer KV Cache Compression | quant | metadata |  |
| 3971 | 2612.15928 | 2026-12 | LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine | quant | metadata |  |
| 3972 | 2612.15938 | 2026-12 | Recurrent Vision in Parallel: Spectral Convolutional State Space Models | ssm | metadata |  |
| 3973 | 2612.15943 | 2026-12 | Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzle | fresh6 | metadata |  |
| 3974 | 2612.15953 | 2026-12 | Optimal Opening Speakers and Majority Reversal in Meetings With Unequal Influence | fresh6 | metadata |  |
| 3975 | 2612.15968 | 2026-12 | MEMO: Memory-Guided Error Momentum for Prompt Optimization in Long-Context Reasoning | long | metadata |  |
| 3976 | 2612.16016 | 2026-12 | CMRC: Consistent Multi-level Representation Calibration for Cross-Domain Zero-Shot Anomaly Detection | fresh6 | metadata |  |
| 3977 | 2612.16022 | 2026-12 | LongCat-AudioDiT2: Unified Post-Training for Autoregressive and Non-Autoregressive Diffusion TTS | fresh6 | metadata |  |
| 3978 | 2612.16026 | 2026-12 | Stand Alone, Improve Together: Distributed Error-Aware Collaborative Inference for Edge Large Language Models | quant | metadata |  |
| 3979 | 2612.16031 | 2026-12 | Fock-lattice cellular automata and the friendship paradox in chemical reaction networks | fresh6 | metadata |  |
| 3980 | 2612.16049 | 2026-12 | Practical Streaming Decoding of Surface Codes on a Single CPU | fresh6 | metadata |  |
| 3981 | 2612.16054 | 2026-12 | A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Sy | ngram | metadata |  |
| 3982 | 2612.16055 | 2026-12 | CanonSparse: Replaying Sparse Computation Patterns for Efficient Long-Context Reinforcement Learning | attn,long | metadata |  |
| 3983 | 2612.16063 | 2026-12 | Slip-induced instability and transition in viscoelastic channel flow | fresh6 | metadata |  |
| 3984 | 2612.16070 | 2026-12 | FedVLA: Resource-Aware Sparse Attention for VLA Inference over Distributed Networks | attn | metadata |  |
| 3985 | 2612.16084 | 2026-12 | APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving | fresh6 | metadata |  |
| 3986 | 2612.16095 | 2026-12 | Teaching Masked Diffusion Language Models to Say Nothing | pos,fresh6 | metadata |  |
| 3987 | 2612.16096 | 2026-12 | MOSmaxxing: On the Pitfalls of Optimizing Predicted Speech Quality Scores | fresh6 | metadata |  |
| 3988 | 2612.16102 | 2026-12 | Don't Waste Tokens: Relaxed Resampling Speculative Decoding (RRSD) for Autoregressive Image Generation | speed,fresh6 | metadata |  |
| 3989 | 2612.16121 | 2026-12 | Understanding Neural Network Reparameterization in Geophysical Inversion from an Optimization Perspective | pos | metadata |  |
| 3990 | 2612.16158 | 2026-12 | AutoMind-DCAD: Precise Geometric Question Answering on Engineering Drawings with DXF-Native Geometric Understa | data | metadata |  |
| 3991 | 2612.16178 | 2026-12 | Edro: Microsecond-Scale Memory Bandwidth Control on Shared GPUs | fresh6 | metadata |  |
| 3992 | 2612.16186 | 2026-12 | ASIQ: Adaptive-Scale Integer Quantization and FeFET-RRAM Computing-in-Memory Co-Design for Accurate Low-Bit Tr | fresh6 | metadata |  |
| 3993 | 2612.16195 | 2026-12 | Differentiable renewal networks for learning interpretable non-Markovian dynamics | ssm | metadata |  |
| 3994 | 2612.16196 | 2026-12 | BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving | fresh6 | metadata |  |
| 3995 | 2612.16206 | 2026-12 | Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving | fresh6 | metadata |  |
| 3996 | 2612.16212 | 2026-12 | IRSTD-Agent: From Visual Perception to Interactive Cognition of Infrared Small Targets | fresh6 | metadata |  |
| 3997 | 2612.16213 | 2026-12 | Early Hallucination Detection in Small Language Models via Confidence Trajectories | ssm | metadata |  |
| 3998 | 2612.16214 | 2026-12 | FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation | fresh6 | metadata |  |
| 3999 | 2612.16224 | 2026-12 | Residual Proposal Pursuit for Pre-Semantic Auditory Object Individuation of Music Mixtures | fresh6 | metadata |  |
| 4000 | 2612.16246 | 2026-12 | A Lightweight Decoder-Guided Coupled Attention U-Net for Curvilinear Structure Segmentation | fresh6 | metadata |  |
| 4001 | 2612.16247 | 2026-12 | BadRoute: Content-Agnostic Backdoor Attacks on Vision-Language Retrieval-Augmented Generation | ngram | metadata |  |
| 4002 | 2612.16256 | 2026-12 | GeoAlign-WAM: A 4D World Action Model for Generalizable and Robust Robot Manipulation Using Video Foundation P | fresh6 | metadata |  |
| 4003 | 2612.16291 | 2026-12 | Covariance Weighting and the Low Cross-Run Linkability of Motor EEG Decoder Scores, with Cross-Day Tests | fresh6 | metadata |  |
| 4004 | 2612.16326 | 2026-12 | Beyond Isolated Speedups: Agentic Co-Optimization for VLM Inference | quant,fresh6 | metadata |  |
| 4005 | 2612.16329 | 2026-12 | Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication | fresh6 | metadata |  |
| 4006 | 2612.16337 | 2026-12 | ADAPT: Aggregate, Defer, and Align for Reliable Phenotype Screening under Treatment and Experiment Shift | fresh6 | metadata |  |
| 4007 | 2612.16348 | 2026-12 | Auditing Biological Plausibility Claims in Neural Architectures with Structural--Functional Connectomic Assays | ssm | metadata |  |
| 4008 | 2612.16349 | 2026-12 | Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion | attn,fresh6 | metadata |  |
| 4009 | 2612.16362 | 2026-12 | Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed | fresh6 | metadata |  |
| 4010 | 2612.16393 | 2026-12 | CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training | fresh6 | metadata |  |
| 4011 | 2612.16395 | 2026-12 | Thinking is Talking: Looped Transformers Natively Support Latent Communication | ssm | metadata |  |
| 4012 | 2612.16402 | 2026-12 | Joint KV Cache Scheduling and Resource Allocation for Collaborative LLM Inference in Wireless Edge Networks | fresh6 | metadata |  |
| 4013 | 2612.16417 | 2026-12 | Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Im | ssm | metadata |  |
| 4014 | 2612.16437 | 2026-12 | Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models | fresh6 | metadata |  |
| 4015 | 2612.16455 | 2026-12 | Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts | fresh6 | metadata |  |
| 4016 | 2612.16462 | 2026-12 | Near-Miss Detection Verification with Retrieval-Augmented Vision Language Models | ngram | metadata |  |
| 4017 | 2612.16478 | 2026-12 | Outlier-Preserved Quantization for Speculative Decoding | speed,fresh6 | metadata |  |
| 4018 | 2612.16498 | 2026-12 | Fill in the Blanks: Efficient Cloze-Based User Profiling for Personalized Recommendation | fresh6 | metadata |  |
| 4019 | 2612.16535 | 2026-12 | Formation of Supersoft X-ray Sources with Short Orbital Periods Driven by Dynamical Friction | fresh6 | metadata |  |
| 4020 | 2612.16580 | 2026-12 | Detached Black Hole-White Dwarf Binaries Formed Through the Isolated Binary Evolution Channel | fresh6 | metadata |  |
| 4021 | 2612.16581 | 2026-12 | CDO: Conditioning Deformation Operators for Adaptive Multi-Task Trajectory Generation | fresh6 | metadata |  |
| 4022 | 2612.16596 | 2026-12 | CS-LoRA: Gradient-Guided Channel Aggregation and Sparse Output Mapping for Low-Rank Adaptation | fresh6 | metadata |  |
| 4023 | 2612.16618 | 2026-12 | MAGNET: Accurate and Efficient Multi-Hop Question Answering via Evidence-Conditioned State Tracking | long,fresh6 | metadata |  |
| 4024 | 2612.16626 | 2026-12 | Relaxation of the electron excitation energy in a quantum well in a tilted quantizing magnetic field | quant | metadata |  |
| 4025 | 2612.16743 | 2026-12 | Stepwise Semantic Uncertainty in Long-Form Language Generation | fresh6 | metadata |  |
| 4026 | 2612.16779 | 2026-12 | Uniqueness and convexity of liquid drops in the large mass regime | fresh6 | metadata |  |
| 4027 | 2612.16817 | 2026-12 | Off with Their Heads: A Head-Level Study of Speech SSL Spoof Detectors | fresh6 | metadata |  |
| 4028 | 2612.16824 | 2026-12 | When Gradient Agreement Misleads: Cross-Domain Transfer for Parameter-Efficient Adaptation of Grounding DINO | fresh6 | metadata |  |
| 4029 | 2612.16828 | 2026-12 | CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation | fresh6 | metadata |  |
| 4030 | 2612.16851 | 2026-12 | Planopolis: From a Single Layout to a Realistic 3D Urban World | fresh6 | metadata |  |
| 4031 | 2612.16864 | 2026-12 | Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention | attn,fresh6 | metadata |  |
| 4032 | 2612.16903 | 2026-12 | Probe Hygiene: Same Hidden States, Opposite Probe Conclusions | fresh6 | metadata |  |
| 4033 | 2612.16914 | 2026-12 | StackEvolve: How Much Faster Can AI Make State-of-the-Art LLM Systems? | speed,fresh6 | metadata |  |
| 4034 | 2612.16925 | 2026-12 | Accessible History, Execution Strategy, and Training Energy of Recurrent Attention | ssm | metadata |  |
| 4035 | 2612.16928 | 2026-12 | Dual-Column Tensor Parallelism for MoE Inference | fresh6 | metadata |  |
| 4036 | 2612.16994 | 2026-12 | Reachability in 3-VASS Is PSPACE-Complete | fresh6 | metadata |  |
| 4037 | 2612.16999 | 2026-12 | Unlocking 3D in Video DiTs: Camera Adapters with SfM Supervision | pos | metadata |  |
| 4038 | 2612.17018 | 2026-12 | Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI | fresh6 | metadata |  |
| 4039 | 2612.17038 | 2026-12 | MESS-LAMOST. II. Contact Binaries in the Flux-Ratio--Mass-Ratio Plane | fresh6 | metadata |  |
| 4040 | 2612.17051 | 2026-12 | Evidence-Grounded OTC Medication Identification with Compact Models and a Large Language Model | fresh6 | metadata |  |
| 4041 | 2612.17066 | 2026-12 | Adapting Speech Foundation Models for Target-Speaker ASR via Prefix-Based Enrollment-Mixture Attention | fresh6 | metadata |  |
| 4042 | 2612.17067 | 2026-12 | Consensus-Gated Lateral Prompting for Mathematical Discovery | fresh6 | metadata |  |
| 4043 | 2612.17109 | 2026-12 | Coling-UniA at GermEval 2025 Shared Task on Candy Speech Detection: Retrieval Augmented Generation for Identif | ngram | metadata |  |
| 4044 | 2612.17140 | 2026-12 | Gabor transform on the two-sphere: covariant positive quantization and optimal windows | quant | metadata |  |
| 4045 | 2612.17188 | 2026-12 | Calibrated on Average, Biased for the Class: Peer-Informed Recalibration of Knowledge-Tracing Forecasts | fresh6 | metadata |  |
| 4046 | 2612.17215 | 2026-12 | Autoregressive proposals based upon Laplace approximations | fresh6 | metadata |  |
| 4047 | 2612.17230 | 2026-12 | Weight Space Misfolding | fresh6 | metadata |  |
| 4048 | 2612.17231 | 2026-12 | Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents | fresh6 | metadata |  |
| 4049 | 2612.17247 | 2026-12 | Hierarchically Gated Spiking Neural Networks for Interpretable Arrhythmia Detection | fresh6 | metadata |  |
| 4050 | 2612.17257 | 2026-12 | Parallel escape of cultivated magic states into quantum LDPC codes | fresh6 | metadata |  |
| 4051 | 2612.17319 | 2026-12 | On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models | fresh6 | metadata |  |
| 4052 | 2612.17344 | 2026-12 | SoPhy: Physically Plausible Video Generation via Self-Distillation | fresh6 | metadata |  |
| 4053 | 2612.17562 | 2026-12 | Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement | attn | metadata |  |
| 4054 | 2612.17564 | 2026-12 | Quantum vs. Pseudo-Random Number Generation in Randomized Machine Learning Algorithms: A Controlled Empirical  | fresh6 | metadata |  |
| 4055 | 2612.17576 | 2026-12 | Lightweight Transformer Autoencoders Efficiently Compress 3D Molecular Structures | fresh6 | metadata |  |
| 4056 | 2612.17590 | 2026-12 | BRACE: Distortion-Budgeted KV-Cache Communication and Repair for Efficient Multi-Agent LLM Serving | fresh6 | metadata |  |
| 4057 | 2612.17604 | 2026-12 | Starved by Attention: Mitigating Silent Expert Death in Sparse MoEs via Transient Language-Modeling Auxiliary  | fresh6 | metadata |  |
| 4058 | 2612.17625 | 2026-12 | Learning How to Ask: Closing the User Information Gap through Multi-Turn Interactions | fresh6 | metadata |  |
| 4059 | 2612.17655 | 2026-12 | Linear-Complexity Hybrid Beamforming for ISAC: From Optimization to Deep Unfolding | fresh6 | metadata |  |
| 4060 | 2612.17664 | 2026-12 | Configuring Project-then-Quantize Embedding Compression: An Exact Distortion-Rate Law and Recall Prediction | quant | metadata |  |
| 4061 | 2612.17671 | 2026-12 | Benchmarking Neural Architectures and Conditioning Strategies for Virtual Analog Modeling of Guitar Overdrive  | ssm | metadata |  |
| 4062 | 2612.17676 | 2026-12 | Fix the Code, Tune the Gain: A Gain--Shape Family for Embedding Quantization | quant | metadata |  |
| 4063 | 2612.17704 | 2026-12 | Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning | ssm,fresh6 | metadata |  |
| 4064 | 2612.17739 | 2026-12 | Reducing Verification and Drafting Costs in Lossless Speculative Decoding | speed,fresh6 | metadata |  |
| 4065 | 2612.17776 | 2026-12 | Premix: Towards Optimal Caching for Hybrid LLM Serving | fresh6 | metadata |  |
| 4066 | 2612.17816 | 2026-12 | Answer likelihood and person-specific recall after a training context change | fresh6 | metadata |  |
| 4067 | 2612.17838 | 2026-12 | Robust Multi-Exposure HDR Reconstruction via Hierarchical Bracket Synthesis and Feature Adaptation | attn | metadata |  |
| 4068 | 2612.17854 | 2026-12 | Group-wise Geometric Guidance for RFdiffusion | fresh6 | metadata |  |
| 4069 | 2612.17856 | 2026-12 | Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Expert | attn,fresh6 | metadata |  |
| 4070 | 2612.17862 | 2026-12 | Where Does 4-Bit Quantization Break the Safety of Vision-Language Models? | quant | metadata |  |
| 4071 | 2612.17884 | 2026-12 | NIQIA: A General Non-Intrusive Framework for Speech Quality and Intelligibility Assessment | pos | metadata |  |
| 4072 | 2612.17895 | 2026-12 | Demographic-Preserving Face Obfuscation via Constrained Latent Editing | fresh6 | metadata |  |
| 4073 | 2612.17909 | 2026-12 | Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language M | fresh6 | metadata |  |
| 4074 | 2612.17911 | 2026-12 | Two-Stage Manifold Condensation and Re-Expansion: A Geometric Account of Emergence in Pre-Training | fresh6 | metadata |  |
| 4075 | 2612.17915 | 2026-12 | ECS: Error-Clustered Steering for Post-Training Correction of Language Models | fresh6 | metadata |  |
| 4076 | 2612.17917 | 2026-12 | QuantEL: Quantization-Informed Activation Editing Localization for Hallucination Mitigation in Quantized LLMs | quant | metadata |  |
| 4077 | 2612.17921 | 2026-12 | Dependency-Aware Propagation of Radiologist Corrections in Chest X-Ray Report Generation | fresh6 | metadata |  |
| 4078 | 2612.17933 | 2026-12 | MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Disti | fresh6 | metadata |  |
| 4079 | 2612.17946 | 2026-12 | Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Posi | ssm,fresh6 | metadata |  |
| 4080 | 2612.17983 | 2026-12 | C2F-GRPO: Coarse-to-Fine Prompt Exploration and Selective Trajectory Projection for Diverse Text-to-Image Gene | fresh6 | metadata |  |
| 4081 | 2612.18027 | 2026-12 | Accelerating Tiled Programs with Lazy Hardware (De)compression | fresh6 | metadata |  |
| 4082 | 2612.18060 | 2026-12 | Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision | fresh6 | metadata |  |
| 4083 | 2612.18073 | 2026-12 | PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding | speed,fresh6 | metadata |  |
| 4084 | 2612.18091 | 2026-12 | Code$\times$KT: A Unified Framework for Programming Knowledge Tracing by Bridging Code Semantics and Collabora | pos | metadata |  |
| 4085 | 2612.18111 | 2026-12 | Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids | attn,ssm,pos | metadata |  |
| 4086 | 2612.18125 | 2026-12 | Auditing Acceptance-Curve Transfer for MTP Serving Under a Joint Latency Objective | fresh6 | metadata |  |
| 4087 | 2612.18156 | 2026-12 | MedITRP: Medical Image-Tabular Role-Conditioned Prompting with Biomedical Vision-Language Models | fresh6 | metadata |  |
| 4088 | 2612.18196 | 2026-12 | EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning | speed | metadata |  |
| 4089 | 2612.18220 | 2026-12 | Kin-$π$: Physics-Normalized Policies for Zero-Shot Humanoid Control | fresh6 | metadata |  |
| 4090 | 2612.18252 | 2026-12 | DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models | quant | metadata |  |
| 4091 | 2612.18297 | 2026-12 | ViPDA: Harness Pre-trained Visual Priors with Dual-Path Adaptation for Improved VLM Industrial Anomaly Detecti | fresh6 | metadata |  |
| 4092 | 2612.18308 | 2026-12 | FlowMamba: Efficient and High-Fidelity Packet Attribute Generation for Network Flow Synthesis | ssm | metadata |  |
| 4093 | 2612.18339 | 2026-12 | EventBound-Lit: What Do Narrative Transition Scores Measure? | fresh6 | metadata |  |
| 4094 | 2612.18341 | 2026-12 | Separate and Calibrate: Training-Free Same-Object Recognition with MLLMs | fresh6 | metadata |  |
| 4095 | 2612.18366 | 2026-12 | DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models | fresh6 | metadata |  |
| 4096 | 2612.18383 | 2026-12 | Residual Velocity Steering: Adapting Frozen Flow VLAs Beyond Demonstrations | fresh6 | metadata |  |
| 4097 | 2612.18394 | 2026-12 | TailKeep: Query-Agnostic Visual KV-Cache Compression via Spectral-Tail Selection | fresh6 | metadata |  |
| 4098 | 2612.18396 | 2026-12 | $Σ$-0: Learning Humanoid Dexterous Whole-Body Manipulation from Any Demonstration | fresh6 | metadata |  |
| 4099 | 2612.18433 | 2026-12 | Scheduling with Start-Triggered Revelation: Dual Bounds, Probing Policies, and an Application to Open-Pit Mini | fresh6 | metadata |  |
| 4100 | 2612.18434 | 2026-12 | Surface-Anchored Correspondence Injection for Video Reshooting | pos | metadata |  |
| 4101 | 2612.18451 | 2026-12 | Config2Weights: Generating LLM Initializations from Architecture Configurations | fresh6 | metadata |  |
| 4102 | 2612.18458 | 2026-12 | AnchorWorld: Spatially Controllable 3D World Generation via Optimal Transport | fresh6 | metadata |  |
| 4103 | 2612.18476 | 2026-12 | Lost in the Expansion: Anchor-Guided Tuning for Expansion-Robust LLM Reranking | fresh6 | metadata |  |
| 4104 | 2612.18486 | 2026-12 | Constrained Torque-Level Formation Control of Differential-Drive Wheeled Mobile Robots via Consensus-Based Fee | fresh6 | metadata |  |
| 4105 | 2612.18487 | 2026-12 | From Tokens to Physical Evidence: Query-Aware Visual Compression for Efficient 3D-VLMs | fresh6 | metadata |  |
| 4106 | 2612.18498 | 2026-12 | ResGate: A Category Firewall for Selectively Serving Abliterated Language Models | fresh6 | metadata |  |
| 4107 | 2612.18500 | 2026-12 | EO-DINO: Self-Distillation with No Labels for Earth Observation | fresh6 | metadata |  |
| 4108 | 2612.18502 | 2026-12 | Scale-Weighted Lloyd-Max Activation Codebooks for Low-Bit LLM Quantization | quant | metadata |  |
| 4109 | 2612.18509 | 2026-12 | Quality-Aware Formal Verification of LLM-Generated RTL Assertions | fresh6 | metadata |  |
| 4110 | 2612.18531 | 2026-12 | Edge-Authored, Cloud-Advised: Sparse Candidate Guidance for Collaborative LLM Decoding | fresh6 | metadata |  |
| 4111 | 2612.18591 | 2026-12 | Bias in Quantized MLLMs: Abstention Shifts and Output Instability | quant | metadata |  |
| 4112 | 2612.18604 | 2026-12 | How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding | speed,fresh6 | metadata |  |
| 4113 | 2612.18611 | 2026-12 | No Words Needed: Automated Semantic Prompt Injection via Text-Free Images | fresh6 | metadata |  |
| 4114 | 2612.18615 | 2026-12 | DECODE: Decoupling Unpredictable Content from Drift in Self-Distillation for Long Autoregressive Video Generat | fresh6 | metadata |  |
| 4115 | 2612.18619 | 2026-12 | A Modular Framework for Disruption-Aware Infrastructure Maintenance Planning: Endogenous Project Formation, Co | fresh6 | metadata |  |
| 4116 | 2612.18623 | 2026-12 | Sparse Mixture of Experts for Accelerating Machine-Learned Interatomic Potentials | fresh6 | metadata |  |
| 4117 | 2612.18626 | 2026-12 | Cypher2Text: Schema-Guided Generation with Structural Encoding and Large Language Models | pos | metadata |  |
| 4118 | 2612.18628 | 2026-12 | ZOLTRAAK-SC: Adversarial Robustness of ML-Based Detection of Malicious Smart Contracts | fresh6 | metadata |  |
| 4119 | 2612.18695 | 2026-12 | Efficient Online Decision Trees with Rademacher Bounds | fresh6 | metadata |  |
| 4120 | 2612.18699 | 2026-12 | Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Langu | quant | metadata |  |
| 4121 | 2612.18803 | 2026-12 | Genesis of non-Hermitian spectral scaling | fresh6 | metadata |  |
| 4122 | 2612.18943 | 2026-12 | Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model | fresh6 | metadata |  |
| 4123 | 2612.18975 | 2026-12 | Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2 | fresh6 | metadata |  |
| 4124 | 2612.18985 | 2026-12 | Action-Conditioned Video World Model as a Generalist Robotic Data Platform | fresh6 | metadata |  |
| 4125 | 2612.19012 | 2026-12 | FaceDiP: Identity-Level Differential Privacy for Massive Scale Open-Set Face Recognition | fresh6 | metadata |  |
| 4126 | 2612.19022 | 2026-12 | PolyCoSci: A Recurrent Agent Harness for Polymer Discovery with Molecular Dynamics | ssm | metadata |  |
| 4127 | 2612.19108 | 2026-12 | Predicting Brain Functional Connectivity beyond Population Mean from SNP Profile | fresh6 | metadata |  |
| 4128 | 2612.19110 | 2026-12 | Skip-RoPE: understanding long-range genomic interactions using skip-wise training | pos | metadata |  |
| 4129 | 2612.19160 | 2026-12 | Cross-Marker Correlation Improves Masked Autoencoding of Multiplexed Images | fresh6 | metadata |  |
| 4130 | 2612.19168 | 2026-12 | Detecting Visual Prompt Injection in Vision Language Models with a Recall Guarantee | fresh6 | metadata |  |
| 4131 | 2612.19173 | 2026-12 | HardMonotonicRiskNet: A Cross-Horizon Monotonically Constrained Expert System for Credit Risk Assessment | fresh6 | metadata |  |
| 4132 | 2612.19204 | 2026-12 | LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models | speed,fresh6 | metadata |  |
| 4133 | 2612.19209 | 2026-12 | Mitigating Overfitting in Recursive Self-Improvement via Information-Theoretic and Calibrated Semantic Verific | fresh6 | metadata |  |
| 4134 | 2612.19213 | 2026-12 | Separating Batch Drift from User Awareness: Identification Limits and Interleaved Designs for LLM Audits | fresh6 | metadata |  |
| 4135 | 2612.19224 | 2026-12 | Forward Proposals, Backward Anchors: Bidirectional Planning in Hierarchical World Models | fresh6 | metadata |  |
| 4136 | 2612.19226 | 2026-12 | Do Echocardiography Foundation Models Read Ejection Fraction off Ventricular Size? A Preregistered Audit | fresh6 | metadata |  |
| 4137 | 2612.19228 | 2026-12 | Sphota-240M Technical Report: Meaning-First Language Modelling at Sub-Billion Scale | long,data | metadata |  |
| 4138 | 2612.19236 | 2026-12 | Diagnosing Outer Step Computation in Tiny Recursive Models | fresh6 | metadata |  |
| 4139 | 2612.19300 | 2026-12 | Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models | fresh6 | metadata |  |
| 4140 | 2612.19334 | 2026-12 | When the Base Model Disbelieves the User: The Authenticity Gap in LLM Personalization | fresh6 | metadata |  |
| 4141 | 2612.19368 | 2026-12 | ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization | quant | metadata |  |
| 4142 | 2612.19407 | 2026-12 | When Do Redundancy Diagnostics for Frozen Representations Agree? A Preregistered, Cross-Domain Evaluation and  | fresh6 | metadata |  |
| 4143 | 2612.19412 | 2026-12 | Consolidating Specialized Drafters for Multi-Domain Speculative Decoding | speed,fresh6 | metadata |  |
| 4144 | 2612.19414 | 2026-12 | Where Does Multi-Agent Help? Ceiling Effects, Verified Repair, and a Safety-Refusal Confound | fresh6 | metadata |  |
| 4145 | 2612.19415 | 2026-12 | MLIP Embeddings Predict Extraordinary Material Properties | fresh6 | metadata |  |
| 4146 | 2612.19421 | 2026-12 | Coherent Parallel Drafting for Speculative Decoding in Looped Language Models | speed,ssm,fresh6 | metadata |  |
| 4147 | 2612.19439 | 2026-12 | One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines | fresh6 | metadata |  |
| 4148 | 2612.19461 | 2026-12 | Screening of the Out-of-Plane Coulomb Repulsion by Strong Correlations and Robustness of Superconductivity in  | fresh6 | metadata |  |
| 4149 | 2612.19471 | 2026-12 | The Commitment Tail: Do In-Flight LLM Requests Need Rescue When an Edge Digital Twin Goes Stale? | fresh6 | metadata |  |
| 4150 | 2612.19499 | 2026-12 | Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness | fresh6 | metadata |  |
| 4151 | 2612.19513 | 2026-12 | Auditable vision language model consensus for citywide property condition monitoring | fresh6 | metadata |  |
| 4152 | 2612.19516 | 2026-12 | Martelo-1: A Small Decision Model for Brazilian Portuguese | fresh6 | metadata |  |
| 4153 | 2612.19518 | 2026-12 | PoFormer: Recurrent Pointer Addressing for Length Generalization | pos | metadata |  |
| 4154 | 2612.19528 | 2026-12 | The Alienation of Mathematics | fresh6 | metadata |  |
| 4155 | 2612.19558 | 2026-12 | Penalty-Free QUBO for Constrained and Continuous Quantum Optimization using Active Sets | fresh6 | metadata |  |
| 4156 | 2612.19575 | 2026-12 | Clean accuracy does not predict how a virtual sensor responds to one faulty sensor | fresh6 | metadata |  |
| 4157 | 2612.19633 | 2026-12 | Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in LLM Weight-Space Editi | ssm,fresh6 | metadata |  |
| 4158 | 2612.19647 | 2026-12 | Tailored Teaching: Parameter-Subset Optimization for Cross-Architecture Knowledge Distillation | fresh6 | metadata |  |
| 4159 | 2612.19655 | 2026-12 | BENI Parkour: Depth-Based Obstacle Crossing for a Wheel-Legged Robot | ssm,data | metadata |  |
| 4160 | 2612.19683 | 2026-12 | CapKV: Caption-Indexed Sparse Visual KV Memory for Streaming Video Understanding | pos,fresh6 | metadata |  |
| 4161 | 2612.19690 | 2026-12 | Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models | attn | metadata |  |
| 4162 | 2612.19702 | 2026-12 | CKKStream: Memory-Efficient Fully Homomorphic LLM Inference via Quantized Plaintext Streaming | quant,fresh6 | metadata |  |
| 4163 | 2612.19709 | 2026-12 | Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV | quant,pos | metadata |  |
| 4164 | 2612.19715 | 2026-12 | EASE: Guiding Vision-Language-Action Model Quantization with Execution-Aware Sensitivity | quant | metadata |  |
| 4165 | 2612.19731 | 2026-12 | A Calibrated Canary: Per-Input Verification for Sub-8-Bit KV Compression in On-Device Agents | fresh6 | metadata |  |
| 4166 | 2612.19736 | 2026-12 | Light the Corners: Slot-Memories Control Information Highways over Loops | fresh6 | metadata |  |
| 4167 | 2612.19754 | 2026-12 | When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybr | speed,fresh6 | metadata |  |
| 4168 | 2612.19784 | 2026-12 | Robust Delegation | fresh6 | metadata |  |
| 4169 | 2612.19797 | 2026-12 | SIGMA: Self-supervised Isotropic-Gaussian-regularized Mamba Architecture for Spectral-Spatial Hyperspectral Im | fresh6 | metadata |  |
| 4170 | 2612.19820 | 2026-12 | SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs | speed,fresh6 | metadata |  |
| 4171 | 2612.19830 | 2026-12 | Associate, Match, and Propagate: Full-Spectrum Guidance for Training-free Zero-Shot Hyperspectral Classificati | fresh6 | metadata |  |
| 4172 | 2612.19835 | 2026-12 | A JWST-updated strong-lensing model of MACS J1206.2-0847: extended surface-brightness constraints from the Sna | fresh6 | metadata |  |
| 4173 | 2612.19837 | 2026-12 | Age of Information in MIMO Broadcast Channels: A Finite-State Characterization | fresh6 | metadata |  |
| 4174 | 2612.19850 | 2026-12 | SHINE: Uncertainty-Aware Specular Reflection Removal in Endoscopic Imaging with Cascaded State-Space Models | ssm | metadata |  |
| 4175 | 2612.19852 | 2026-12 | DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention | attn | metadata |  |
| 4176 | 2612.19859 | 2026-12 | BASIL: Breaking the Autoregressive Bandwidth Limit with Co-Designed Speculative Inference on Edge FPGAs | speed,fresh6 | metadata |  |
| 4177 | 2612.19861 | 2026-12 | Beyond One-Size-Fits-All: Dynamic Modeling Paradigm Switching for Power System Operations Under Uncertainty | fresh6 | metadata |  |
| 4178 | 2612.19891 | 2026-12 | Efficient Helper-Assisted Three-Party Sorting for 2-out-of-2 Additive Sharing | fresh6 | metadata |  |
| 4179 | 2612.19918 | 2026-12 | A vertex-edge energy formulation of geometrically exact quadrilateral shells: equivalence to director-based MI | fresh6 | metadata |  |
| 4180 | 2612.19976 | 2026-12 | Valen-Decision-1.5 Technical Report | fresh6 | metadata |  |
| 4181 | 2612.20010 | 2026-12 | From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials | fresh6 | metadata |  |
| 4182 | 2612.20022 | 2026-12 | Bringing Wireless Lookahead to Open-Ear Active Noise Control | fresh6 | metadata |  |
| 4183 | 2612.20047 | 2026-12 | MonoS6VO: Efficient Mamba-Based Monocular Visual Odometry for Forest Environments | ssm | metadata |  |
| 4184 | 2612.20068 | 2026-12 | ReMemGeo: Recurrent Memory of Geometry for UAV Navigation | ssm | metadata |  |
| 4185 | 2612.20089 | 2026-12 | Visual Reasoning in Foundation Models: A Unified Decision-Theoretic Framework, Empirical Analysis, and Researc | speed | metadata |  |
| 4186 | 2612.20185 | 2026-12 | Intent-Driven Shared Autonomy Enables In-Hand Manipulation in Dexterous Teleoperation | fresh6 | metadata |  |
| 4187 | 2612.20186 | 2026-12 | One Learning Rate, Many Positional Steps: Position-Aware RoPE Preconditioning | pos | metadata |  |
| 4188 | 2612.20204 | 2026-12 | Fixing the Errors That Flip Answers: Output-Weighted Low-Rank Correction for Quantized Vision-Language Models | quant | metadata |  |
| 4189 | 2612.20239 | 2026-12 | More Than Meets the Eye: When Text Overrides Correct Visual Answers in Multimodal LLMs | fresh6 | metadata |  |
| 4190 | 2612.20265 | 2026-12 | Towards Generalizable Medical Vision-Language Models for Pathology Classification via Reinforcement Learning | fresh6 | metadata |  |
| 4191 | 2612.20287 | 2026-12 | How Much of the Validation Gain of an LLM Machine-Learning Loop Is Real? Evidence from Known Data-Generating P | fresh6 | metadata |  |
| 4192 | 2612.20298 | 2026-12 | Processing EAGLE-I outage data to extract resilience events and metrics | speed,fresh6 | metadata |  |
| 4193 | 2612.20316 | 2026-12 | ReCoIL: Recognition-Control Inertia in Looped Language Models | ngram,fresh6 | metadata |  |
| 4194 | 2612.20328 | 2026-12 | Transformers Learn to Optimize In-Context Harnesses | attn | metadata |  |
| 4195 | 2612.20352 | 2026-12 | From Language to Weights: Models Can Inspect And Control Their Own Learning | fresh6 | metadata |  |
| 4196 | 2612.20381 | 2026-12 | Interlace: Reclaiming Host KV Cache for LLM Agent Workflows | fresh6 | metadata |  |
| 4197 | 2612.20394 | 2026-12 | SHORE: Parallel Decoding of Masked Diffusion LLMs under Spatial Uncertainty | fresh6 | metadata |  |
| 4198 | 2612.20395 | 2026-12 | KVStripe: Load-Balanced Execution of Decode Attention in LLM Serving | fresh6 | metadata |  |
| 4199 | 2612.20444 | 2026-12 | Computation-In-Transit with Programmable Integrated Photonics | quant | metadata |  |
| 4200 | 2612.20448 | 2026-12 | The Cost of Pruning Looped Language Models | fresh6 | metadata |  |
| 4201 | 2612.20455 | 2026-12 | DuplexFlow: Projection-Guided Dual-Frame Flow Matching for RNA 3D Structure Generation | fresh6 | metadata |  |
| 4202 | 2612.20456 | 2026-12 | AttestMoE: Adaptive and Efficient Attestation Framework for Mixture-of-Experts LLMs | speed | metadata |  |
| 4203 | 2612.20458 | 2026-12 | Who Selects? Covert Policy Steering through Rollout Selection in Decentralized GRPO | fresh6 | metadata |  |
| 4204 | 2612.20467 | 2026-12 | Actively Detachable Surgical Tool Modules for the Surgenoid: Toward Skin-Surgery Tasks with General-Purpose Ro | fresh6 | metadata |  |
| 4205 | 2612.20491 | 2026-12 | MORE-MoE: Memory-Optimized Route Expansion for Collaborative MoE Inference at the Edge | attn | metadata |  |
| 4206 | 2612.20507 | 2026-12 | LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity | fresh6 | metadata |  |
| 4207 | 2612.20540 | 2026-12 | Composite fermion theory of quantum-geometry-driven fractional quantization and transition beyond Landau-level | quant | metadata |  |
| 4208 | 2612.20546 | 2026-12 | Fisher-Hessian Based Mixed-Format Quantization | quant | metadata |  |
| 4209 | 2612.20571 | 2026-12 | AU-MambaFER: Anatomically Grounded Prototypes with Mamba Temporal Modeling for Imbalanced Dynamic Facial Expre | ssm | metadata |  |
| 4210 | 2612.20573 | 2026-12 | Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs | ssm | metadata |  |
| 4211 | 2612.20583 | 2026-12 | CatalytOne: A Graph-Language Multimodal Model for Catalytic Materials | fresh6 | metadata |  |
| 4212 | 2612.20595 | 2026-12 | A BiGaN CSI Drive with Modular Construction for a High-speed Motor | fresh6 | metadata |  |
| 4213 | 2612.20605 | 2026-12 | PolicyKF: Learning to Control a Kalman Filter | fresh6 | metadata |  |
| 4214 | 2612.20606 | 2026-12 | REGARD: Multi-Target Grounding and Relational Referring in Text-Rich Images | fresh6 | metadata |  |
| 4215 | 2612.20623 | 2026-12 | Clocked HRM: A Two-Timescale Hierarchical Reasoning Model | ssm | metadata |  |
| 4216 | 2612.20635 | 2026-12 | ArtiLogic: Manual-Grounded Generation of 3D Appliances with Physically Executable Logic | fresh6 | metadata |  |
| 4217 | 2612.20646 | 2026-12 | Prescribed Performance Sliding Mode Control for Underactuated Tower Cranes with Uncertain Disturbance | fresh6 | metadata |  |
| 4218 | 2612.20658 | 2026-12 | Uncovering Multilingual Forward-Pass Representation Dynamics across LLMs | fresh6 | metadata |  |
| 4219 | 2612.20687 | 2026-12 | MSFC: Learning Utility-Aware Context Selection for Tool Calling in Large Language Models | fresh6 | metadata |  |
| 4220 | 2612.20735 | 2026-12 | EROW: Scrubbing-Resilient On-Device Watermarking for Classification and Language Models | fresh6 | metadata |  |
| 4221 | 2612.20748 | 2026-12 | Digit-Budget Quantization: Cheap Weights for Hardwired Language Models | quant | metadata |  |
| 4222 | 2612.20757 | 2026-12 | Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization | data | metadata |  |
| 4223 | 2612.20761 | 2026-12 | Semantically-driven Scientific Workflows in Materials Data Science: Spanning historical and Sparse datasets fr | fresh6 | metadata |  |
| 4224 | 2612.20809 | 2026-12 | Replication-Free Risk-Averse Bayesian Optimization via Disentangled Uncertainty Learning | fresh6 | metadata |  |
| 4225 | 2612.20844 | 2026-12 | Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling | fresh6 | metadata |  |
| 4226 | 2612.20913 | 2026-12 | InVEST: Steering from Internal Visual Evidence to Mitigate Hallucinations in Large Vision-Language Models | fresh6 | metadata |  |
| 4227 | 2612.20920 | 2026-12 | CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models | fresh6 | metadata |  |
| 4228 | 2612.20932 | 2026-12 | Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap | fresh6 | metadata |  |
| 4229 | 2612.20946 | 2026-12 | Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation | fresh6 | metadata |  |
| 4230 | 2612.20963 | 2026-12 | Dust: Small Open Models That Write 3D Assets as Code | fresh6 | metadata |  |
| 4231 | 2612.20965 | 2026-12 | Curriculum-Aligned Formal Program Specification Using a Locally Fine-Tuned Small Language Model: Benchmark Eva | data,fresh6 | metadata |  |
| 4232 | 2612.21000 | 2026-12 | I-WAM: Data-Efficient In-Context Learning from Human Videos with Supervised Interaction Tokens | fresh6 | metadata |  |
| 4233 | 2612.21007 | 2026-12 | Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity | fresh6 | metadata |  |
| 4234 | 2612.21055 | 2026-12 | JEPO: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures | fresh6 | metadata |  |
| 4235 | 2612.21154 | 2026-12 | Statistical Views on Average Precision: Confidence Intervals and Test-Set Sizes | fresh6 | metadata |  |
| 4236 | 2612.21200 | 2026-12 | Medusa: Towards Personalizing Tumor-Treating Field Treatments using Flexible Waveguides | speed,fresh6 | metadata |  |
| 4237 | 2612.21202 | 2026-12 | ChemRxnKG: Semantic Data Management for Historical and Sparse Chemical Reaction Data | fresh6 | metadata |  |
| 4238 | 2612.21222 | 2026-12 | Passive, Frequency-Coded Wireless Moisture Sensors Enabled by High-Performance Guided-SAW Resonators | attn | metadata |  |
| 4239 | 2612.21229 | 2026-12 | Does Better Rationale Generation Improve Classification? Context-Aware Fusion and Dual-Head Reasoning Distilla | fresh6 | metadata |  |
| 4240 | 2612.21252 | 2026-12 | Deterministic Algorithms for Orthogonal Vectors via a Tradeoff Between Gate Count and Degree | fresh6 | metadata |  |
| 4241 | 2612.21270 | 2026-12 | SensitiveSplat: Feed-Forward Controllable 3D Gaussian Splatting via Rendering Sensitivity and Self Distillatio | fresh6 | metadata |  |
| 4242 | 2612.21278 | 2026-12 | Notes to self: Dissecting self-written memory in language model planning | fresh6 | metadata |  |
| 4243 | 2612.21306 | 2026-12 | Contrastive Representation Learning and Semantic State Substitution for Improved Out-of-Sample Performance and | attn | metadata |  |
| 4244 | 2612.21308 | 2026-12 | LatentJoin: Subspace RoPE-Phase Repair and Spectral Anomaly Governance for Fork-Join KV Reuse in Autonomous Ne | pos,fresh6 | metadata |  |
| 4245 | 2612.21311 | 2026-12 | The contact Eden bracket: the evolution of the observables | fresh6 | metadata |  |
| 4246 | 2612.21316 | 2026-12 | Temporal Evidence Structuring for Long-Video Question Answering | ssm,fresh6 | metadata |  |
| 4247 | 2612.21345 | 2026-12 | VLE-Quant: Accurate Quantization of Vision-Language Encoders via Diversity-Aware Calibration and Representatio | quant | metadata |  |
| 4248 | 2612.21396 | 2026-12 | Beyond Force History: Coupled Force-Displacement Encoding and Active Probing for Contact-Rich VLAs | fresh6 | metadata |  |
| 4249 | 2612.21405 | 2026-12 | Two Directions of FSM Stepping: Deriving KMP, Boyer-Moore, Character-Class, and $\varepsilon$-Free Regular-Exp | fresh6 | metadata |  |
| 4250 | 2612.21425 | 2026-12 | Lost in Translation: Bridging What and Where in Reasoning Segmentation | fresh6 | metadata |  |
| 4251 | 2612.21429 | 2026-12 | LangState: Evaluating What Multilingual Agent Memory Keeps After a Correction | fresh6 | metadata |  |
| 4252 | 2612.21440 | 2026-12 | WorldEdit: Agents Edit the Weights, a Differentiable World Model Checks and Refines Them | fresh6 | metadata |  |
| 4253 | 2612.21447 | 2026-12 | Precision Complexity of Algebraic Computation: From Border Rank to Quantization and Dropout | quant | metadata |  |
| 4254 | 2612.21462 | 2026-12 | Geometric Constraints on Hamiltonians in Affine Holonomy Group Quantization | quant | metadata |  |
| 4255 | 2612.21465 | 2026-12 | Enhancing the performance of quantum Otto engines driven by evolution-pause synthesis | attn | metadata |  |
| 4256 | 2612.21466 | 2026-12 | MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery | fresh6 | metadata |  |
| 4257 | 2612.21487 | 2026-12 | Thanks for Failing: Better Test-Time Search from Wrong Attempts | fresh6 | metadata |  |
| 4258 | 2612.21489 | 2026-12 | Lease: Certified Reuse of Sparse Attention Routes for Long-Context Decoding | attn,fresh6 | metadata |  |
| 4259 | 2612.21492 | 2026-12 | Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory | fresh6 | metadata |  |
| 4260 | 2612.21506 | 2026-12 | Joint Optimization of Multi-Cell Representation and Flash Channels for Processing-in-Memory | quant | metadata |  |
| 4261 | 2612.21531 | 2026-12 | UniRM: A Universal Large Model for Multiband 3D Radio Map Construction | fresh6 | metadata |  |
| 4262 | 2612.21541 | 2026-12 | Corporate Bond Valuation with Machine Learning: Model Choice and Investment Performance | attn | metadata |  |
| 4263 | 2612.21573 | 2026-12 | HabitSim: Habit-Aware LLMs for User Simulation in Short-Video Recommendation | fresh6 | metadata |  |
| 4264 | 2612.21580 | 2026-12 | Build on Recall: Query-reusable Just-in-Time Construction for On-Device Agent Memory | fresh6 | metadata |  |
| 4265 | 2612.21592 | 2026-12 | PatchMend: Backbone-Preserving Representation Adaptation for PatchTST under Block Missingness | fresh6 | metadata |  |
| 4266 | 2612.21597 | 2026-12 | Low-Rank Recurrent Spiking Encoder for Implantable Speech Brain-Computer Interfaces | ssm | metadata |  |
| 4267 | 2612.21600 | 2026-12 | ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models | fresh6 | metadata |  |
| 4268 | 2612.21620 | 2026-12 | Can Sparse Attention Prove What It Keeps? Coarse-to-Fine Mass Bounds for Memory-Constrained Long-Context Infer | attn | metadata |  |
| 4269 | 2612.21623 | 2026-12 | One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models | fresh6 | metadata |  |
| 4270 | 2612.21644 | 2026-12 | Looped Transformers: From Parameter Efficiency to Inference-Time Scaling | fresh6 | metadata |  |
| 4271 | 2612.21654 | 2026-12 | WAMU: Understanding How World Action Models Use Video Representations to Generalize | fresh6 | metadata |  |
| 4272 | 2612.21664 | 2026-12 | Fish Audio Realtime1-Mini Technical Report | attn | metadata |  |
| 4273 | 2612.21689 | 2026-12 | Eidolon: Accelerating OS Agent Serving with Speculative Action Execution | fresh6 | metadata |  |
| 4274 | 2612.21705 | 2026-12 | Functional Evidence Routing for Retrieval-Augmented Open-Vocabulary Segmentation | ngram | metadata |  |
| 4275 | 2612.21707 | 2026-12 | PSD: Pairwise Signed-Digit Encoding Framework for Mitigating Errors in OR-Approximated SRAM-Based Digital Comp | fresh6 | metadata |  |
| 4276 | 2612.21712 | 2026-12 | Reusing Sparse Attention Routes Across Depth and Position with Hashed Challengers | attn | metadata |  |
| 4277 | 2612.21736 | 2026-12 | RefSift-GS: Reference Sifting in 3D Gaussian Splatting for Novel View Synthesis Under Challenging Illumination | fresh6 | metadata |  |
| 4278 | 2612.21757 | 2026-12 | GET-VLA: Grounded Execution Tokens for Compact Vision-Language-Action Policies | fresh6 | metadata |  |
| 4279 | 2612.21769 | 2026-12 | Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses | quant,fresh6 | metadata |  |
| 4280 | 2612.21777 | 2026-12 | Reshaping RoPE Phase of Sink Frames for Consistent Autoregressive Video Generation | pos | metadata |  |
| 4281 | 2612.21793 | 2026-12 | Optuna GPSampler: Fast yet High-Performing Gaussian Process-Based Bayesian Optimization | attn | metadata |  |
| 4282 | 2612.21795 | 2026-12 | Scaling Inverse Design with Graph Energy Minimization | fresh6 | metadata |  |
| 4283 | 2612.21809 | 2026-12 | Policy-Conditioned Agentic Teaching: LLMs as Teachers that Improve VLA Performance at the Competence Frontier | attn | metadata |  |
| 4284 | 2612.21827 | 2026-12 | Numerical Approaches to Canonical Transformations in the Second-Quantized Representation | quant | metadata |  |
| 4285 | 2612.21828 | 2026-12 | Diagonal State Space Models Are Rational Dictionaries: Closed-Form Orthogonalization Removes Kernel-Bank Colla | ssm | metadata |  |
| 4286 | 2612.21839 | 2026-12 | AFTER: Intrinsic Alignment Feedback for Robust and Alignment-Aware Text-to-Speech | fresh6 | metadata |  |
| 4287 | 2612.21852 | 2026-12 | Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding | fresh6 | metadata |  |
| 4288 | 2612.21862 | 2026-12 | Learning What to Remember: Generative Memory Alignment via Downstream Verifiable Rewards | fresh6 | metadata |  |
| 4289 | 2612.21876 | 2026-12 | WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding | speed,fresh6 | metadata |  |
| 4290 | 2612.21888 | 2026-12 | What Repeats Is Heritable: Finding Latent Phenotypes in Image Embeddings of Replicated Field Trials | fresh6 | metadata |  |
| 4291 | 2612.21914 | 2026-12 | When Seeing Overrides Hearing: Mitigating Visual Dominance and Cross-Modal Hallucination in Audio-Visual LLMs | fresh6 | metadata |  |
| 4292 | 2612.21969 | 2026-12 | Quantization-Aware Non-Linear Primitives: A Self-Contained RVV ISA Extension for AI Inference | quant | metadata |  |
| 4293 | 2612.21992 | 2026-12 | Optimal Performance of Cooperative Energy-Replenishment in Robot Swarms | attn | metadata |  |
| 4294 | 2612.22004 | 2026-12 | Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models | quant | metadata |  |
| 4295 | 2612.22012 | 2026-12 | Predict and Intervene: What Interventional Training Adds to a Tabular Foundation Model | fresh6 | metadata |  |
| 4296 | 2612.22039 | 2026-12 | When to Remember: Working-Set Scheduling for Agentic RL Rollouts | pos,fresh6 | metadata |  |
| 4297 | 2612.22057 | 2026-12 | Efficient Layer Selection and Downstream Architecture Comparison for Frozen SSL-Based Cross-Corpus Speech Emot | fresh6 | metadata |  |
| 4298 | 2612.22083 | 2026-12 | Can an Optimizer Agent Replace a Learning-Rate Sweep? A Diagnostic Study of Agent-in-the-Loop Optimization for | fresh6 | metadata |  |
| 4299 | 2612.22110 | 2026-12 | SEE-Attn: Simple, Effective, and Efficient Attention for MiniMax-H3 Video Generation | attn,speed,fresh6 | metadata |  |
| 4300 | 2612.22130 | 2026-12 | Probing the DistPFN methods for mitigating label shift | fresh6 | metadata |  |
| 4301 | 2612.22134 | 2026-12 | Parameter-Efficient Adaptation of SAM-3 for Renal Tubule Segmentation: Cross-Species Generalization and Instan | fresh6 | metadata |  |
| 4302 | 2612.22157 | 2026-12 | COHPB: Blocking Hallucination Propagation via Counterfactual-Guided Attention Interventions in Multimodal Larg | fresh6 | metadata |  |
| 4303 | 2612.22161 | 2026-12 | Requirements as Oracle: Agentic Exploration over Simulated Software for Acceptance Test Generation | fresh6 | metadata |  |
| 4304 | 2612.22162 | 2026-12 | Weighted Monophonic-Convex Optimization on Chordal Graphs via Clique-Tree Dynamic Programming | fresh6 | metadata |  |
| 4305 | 2612.22172 | 2026-12 | Structure-Aware Exact Peeling for the Minimum Birkhoff Decomposition, with a Controlled Test of QAOA Proposals | fresh6 | metadata |  |
| 4306 | 2612.22188 | 2026-12 | UvSiB: a platform for integrated computational exploration of solar-fuel materials | fresh6 | metadata |  |
| 4307 | 2612.22227 | 2026-12 | GeoPilot: Pretrained Geometry Transformers as Endpoint Predictors for Iterative 3D Reconstruction | pos | metadata |  |
| 4308 | 2612.22243 | 2026-12 | Energy quantization identity for n-Laplace equations and refined blow-up analysis for the Trudinger-Moser func | quant | metadata |  |
| 4309 | 2612.22262 | 2026-12 | Watermarking Post-Trained Language Models on the Entropy Frontier | fresh6 | metadata |  |
| 4310 | 2612.22271 | 2026-12 | Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving | speed | metadata |  |
| 4311 | 2612.22274 | 2026-12 | Tight VC-Dimension Bounds for Delta Linear Attention | attn | metadata |  |
| 4312 | 2612.22300 | 2026-12 | PoseSpecGS: Pose-Aligned Multimodal Gaussian Splatting with Spectrum-Response Rendering | fresh6 | metadata |  |
| 4313 | 2612.22303 | 2026-12 | MIND: A Naturalistic Corpus of Longitudinal Dialogues for Mental State Inference about Non-Ideal Agents | fresh6 | metadata |  |
| 4314 | 2612.22307 | 2026-12 | Graph Neural Network-based Quantification of the Reserve Capacity of Steel Beams | fresh6 | metadata |  |
| 4315 | 2612.22325 | 2026-12 | CrackConcord: Evidence-Negotiated Semi-Supervised Vision-RWKV for Lightweight Multimodal Crack Segmentation | attn | metadata |  |
| 4316 | 2612.22346 | 2026-12 | Formal Modeling and Verification of BEEFY, a Protocol for Supporting Light Clients | fresh6 | metadata |  |
| 4317 | 2612.22354 | 2026-12 | Instability in Constraines School Choice | fresh6 | metadata |  |
| 4318 | 2612.22444 | 2026-12 | MambaSplat-4D: Rotation-Invariant 4D Classification of Gaussian Splatting Sequences | ssm | metadata |  |
| 4319 | 2612.22496 | 2026-12 | Mamba-TADL: Long-Term Temporal Audio Description Localization | attn | metadata |  |
| 4320 | 2612.22564 | 2026-12 | 4DCodeArena: Benchmarking Coding Agents for Executable 4D World Modeling | fresh6 | metadata |  |
| 4321 | 2612.22587 | 2026-12 | Random-Token Replacement Shifts Grammatical Errors Toward Frequent Words | fresh6 | metadata |  |
| 4322 | 2612.22602 | 2026-12 | YoDAN: Non-autoregressive Handwritten Paragraph Recognition with Line-level Queries | fresh6 | metadata |  |
| 4323 | 2612.22620 | 2026-12 | Do AI Learning Modes Improve Learning Outcomes? An Empirical Study in AI Education | ssm | metadata |  |
| 4324 | 2612.22625 | 2026-12 | BCA: Bidirectional Causal Attention | attn,long,fresh6 | metadata |  |
| 4325 | 2612.22657 | 2026-12 | Multi-Agent Differentiable Simulators | fresh6 | metadata |  |
| 4326 | 2612.22688 | 2026-12 | Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading | attn,long,speed | metadata |  |
| 4327 | 2612.22714 | 2026-12 | DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving | long | metadata |  |
| 4328 | 2612.22716 | 2026-12 | SOLID: Slot-Oriented Learning with Instance Denoising for Vehicle Routing Problems | fresh6 | metadata |  |
| 4329 | 2612.22728 | 2026-12 | Adaptive Multimodal Video Retrieval under Resource Constraints for Known-Item Search | fresh6 | metadata |  |
| 4330 | 2612.22737 | 2026-12 | Quantization Law for Magic Angles in Chiral Twisted Bilayer Graphene | quant | metadata |  |
| 4331 | 2612.22775 | 2026-12 | FLEX-Edit: Constraint-Adaptive Molecular Editing with Mode-Aware Reward Optimization | fresh6 | metadata |  |
| 4332 | 2612.22788 | 2026-12 | Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya | fresh6 | metadata |  |
| 4333 | 2612.22802 | 2026-12 | KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents | fresh6 | metadata |  |
| 4334 | 2612.22822 | 2026-12 | Runtime Monitoring of Robot Behavior with Model-Checked Differentiable Ternary Logic Networks | fresh6 | metadata |  |
| 4335 | 2612.22833 | 2026-12 | BlitzRank++ with Decision Models: Effective Reranking at Lower Cost | fresh6 | metadata |  |
| 4336 | 2612.22843 | 2026-12 | Test-Beam Performance of Monolithic PicoAD Sensors Irradiated with Protons up to $1\times10^{16}$ n$_{\rm eq}$ | attn | metadata |  |
| 4337 | 2612.22881 | 2026-12 | Neural Learnability and Verifier Information Efficiency of Substructural Logic Under Zero-Code Pretraining Pri | fresh6 | metadata |  |
| 4338 | 2612.22925 | 2026-12 | GenMap: Scaling Feed-Forward 3D Reconstruction with Video Generative Priors | fresh6 | metadata |  |
| 4339 | 2612.23060 | 2026-12 | From Undersampling to Latent Shifts: Characterizing Spatiotemporal Degradation Sensitivity of a Frozen V-JEPA  | fresh6 | metadata |  |
| 4340 | 2612.23064 | 2026-12 | A lag-variance criterion for target network shaping: From linear critic-target dynamics to deep reinforcement  | fresh6 | metadata |  |
| 4341 | 2612.23074 | 2026-12 | Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input | quant,ngram,fresh6 | metadata |  |
| 4342 | 2612.23081 | 2026-12 | Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modelin | fresh6 | metadata |  |
| 4343 | 2612.23085 | 2026-12 | Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller | fresh6 | metadata |  |
| 4344 | 2612.23086 | 2026-12 | Can a weight editor still identify its target after quantization? | quant | metadata |  |
| 4345 | 2612.23087 | 2026-12 | Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression | quant | metadata |  |
| 4346 | 2612.23090 | 2026-12 | PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning | fresh6 | metadata |  |
| 4347 | 2612.23096 | 2026-12 | Coarsely bounded automorphism groups of metric structures | fresh6 | metadata |  |
| 4348 | 2612.23105 | 2026-12 | What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Acti | fresh6 | metadata |  |
| 4349 | 2612.23131 | 2026-12 | A gravitational-wave background from the QCD axion: transition lines from self-gravitating superradiant clouds | fresh6 | metadata |  |
| 4350 | 2612.23168 | 2026-12 | Subliminal Learning Leaves Traceable Representations in MNIST Autoencoders | fresh6 | metadata |  |
| 4351 | 2612.23178 | 2026-12 | Numbers Matter: Rethinking Numerical Reasoning for CAD Generation | fresh6 | metadata |  |
| 4352 | 2612.23213 | 2026-12 | Few-Shot Design Matters: Understanding the Impact on LLM Performance and Cost - A Case Study on GitHub Issue C | attn | metadata |  |
| 4353 | 2612.23219 | 2026-12 | CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining | fresh6 | metadata |  |
| 4354 | 2612.23239 | 2026-12 | SoloSpec: Turning Any LLM into Its Own Diffusion Drafter | attn,fresh6 | metadata |  |
| 4355 | 2612.23267 | 2026-12 | AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System | attn,fresh6 | metadata |  |
| 4356 | 2612.23287 | 2026-12 | Meta-Learning Adaptations for Pretrained Language Models | fresh6 | metadata |  |
| 4357 | 2612.23323 | 2026-12 | Fewer Flags, More Silent Failures: Verifier-Guided Repair Shifts Risk onto the Human Reviewer of SLM-Written C | fresh6 | metadata |  |
| 4358 | 2612.23344 | 2026-12 | HiMAR: Rethinking CVE-to-CWE Mapping as Multi-Label Hierarchical Retrieval | fresh6 | metadata |  |
| 4359 | 2612.23356 | 2026-12 | SurgJev: System One Surgical VQA Model with Intermediate-Layer Ensembling | fresh6 | metadata |  |
| 4360 | 2612.23378 | 2026-12 | Understanding LLM Failures in Cyberbullying Detection and Participant-Role Classification | ssm | metadata |  |
| 4361 | 2612.23430 | 2026-12 | Scalar-induced gravitational waves as a probe of the pre-BBN expansion history: a LISA forecast | fresh6 | metadata |  |
| 4362 | 2612.23431 | 2026-12 | Aligning Human and Machine Skills for Continual Learning | fresh6 | metadata |  |
| 4363 | 2612.23452 | 2026-12 | Agreement in Disagreement: Probing Consensus Across Vision Foundation Model Paradigms and Tasks | fresh6 | metadata |  |
| 4364 | 2612.23488 | 2026-12 | SPECTER3: Embeddings for Scientific Search and Patent Retrieval | quant,fresh6 | metadata |  |
| 4365 | 2612.23549 | 2026-12 | Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF | quant | metadata |  |
| 4366 | 2612.23558 | 2026-12 | Bridge-Duplex: Bridging Semantic and Generative Streams for Full-Duplex Speech-to-Speech Dialogue | speed | metadata |  |
| 4367 | 2612.23572 | 2026-12 | UniMS: Unified Bidirectional Modeling of Molecules and Mass Spectra | fresh6 | metadata |  |
| 4368 | 2612.23595 | 2026-12 | Residual Geometry as a Diagnostic for Hidden Failure Modes in Fast Language Model Compression | quant | metadata |  |
| 4369 | 2612.23616 | 2026-12 | A Necessary Stochastic Maximum Principle for Coupled Forward-Backward Stochastic Differential Equations with S | fresh6 | metadata |  |
| 4370 | 2612.23630 | 2026-12 | WaMod: Visually Conditioned Weight-Aware Modulation for Vision-Language Models | fresh6 | metadata |  |
| 4371 | 2612.23634 | 2026-12 | Who Speaks, How They Feel, and What Lies Between: TriAD for Speaker-Emotion Disentanglement | fresh6 | metadata |  |
| 4372 | 2612.23653 | 2026-12 | Beyond Voting: Learning Internal Correction from Answer Competition | ssm,fresh6 | metadata |  |
| 4373 | 2612.23668 | 2026-12 | Rigid Positional Encoding for Multi-View Transformers | pos | metadata |  |
| 4374 | 2612.23679 | 2026-12 | CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention | speed,attn,fresh6 | metadata |  |
| 4375 | 2612.23681 | 2026-12 | Are LLM Rankers Worth It? Compact Fine-Tuned Rankers on Two Financial Retrieval Tasks | fresh6 | metadata |  |
| 4376 | 2612.23682 | 2026-12 | Faithful but Wrong: Romanized Code-Mixed Queries Break Retrieval While Faithfulness Metrics Barely Move | fresh6 | metadata |  |
| 4377 | 2612.23685 | 2026-12 | When Redaction Breaks Debugging: Measuring and Mitigating Diagnostic Information Loss in LLM Agent Traces | fresh6 | metadata |  |
| 4378 | 2612.23687 | 2026-12 | AnoCalib: Unified Anomaly-aware Feature Calibration for Zero-shot Industrial Anomaly Detection | fresh6 | metadata |  |
| 4379 | 2612.23691 | 2026-12 | CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals? | fresh6 | metadata |  |
| 4380 | 2612.23699 | 2026-12 | Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding | speed,fresh6 | metadata |  |
| 4381 | 2612.23758 | 2026-12 | Beyond Local Reconstruction: Transition Reconstruction for Quantizing Diffusion Models | quant,fresh6 | metadata |  |
| 4382 | 2612.23791 | 2026-12 | SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation | distill,fresh6 | metadata |  |
| 4383 | 2612.23802 | 2026-12 | NS-SES: Query-Anchored Sparse Evidence Selection with Null-Sink Anti-Contamination for Multi-Turn Jailbreak Gu | long | metadata |  |
| 4384 | 2612.23828 | 2026-12 | Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation | distill | metadata |  |
| 4385 | 2612.23846 | 2026-12 | Motion Before Appearance: Synthetic Motion Pretraining for Multi-Frame Tiny Object Perception | fresh6 | metadata |  |
| 4386 | 2612.23859 | 2026-12 | Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries | fresh6 | metadata |  |
| 4387 | 2612.23861 | 2026-12 | Factorized Fast Memories for Linearizing Vision Transformers | fresh6 | metadata |  |
| 4388 | 2612.23864 | 2026-12 | Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning | quant,fresh6 | metadata |  |
| 4389 | 2612.23875 | 2026-12 | High-performance computing of atomic nuclei with NuLattice | attn | metadata |  |
| 4390 | 2612.23876 | 2026-12 | Graph-Looped Transformer | ssm,fresh6 | metadata |  |
| 4391 | 2612.23878 | 2026-12 | Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling | distill | metadata |  |
| 4392 | 2612.23883 | 2026-12 | Control First, Robustness Next: Decoupled Representation Learning for Visual RL Generalization | fresh6 | metadata |  |
| 4393 | 2612.23888 | 2026-12 | INVAR: Randomization-Invariant Visual Representations for Zero-Shot Sim-to-Real | fresh6 | metadata |  |
| 4394 | 2612.23891 | 2026-12 | Physical learning in robotic mechanisms via isostatic equilibrium propagation | fresh6 | metadata |  |
| 4395 | 2612.23894 | 2026-12 | SIFT-VLA: Attention-Map-Free Relevance-Diversity Pruning for FlashAttention-Compatible Vision-Language-Action  | attn | metadata |  |
| 4396 | 2612.23896 | 2026-12 | Rebase, Don't Re-Anchor: Exact Route Reuse for Long-Context Decoding without Full Rescoring | attn,fresh6 | metadata |  |
| 4397 | 2612.23898 | 2026-12 | Searching Places in Historical Photo Archives by Fusing Complementary Visual Features | fresh6 | metadata |  |
| 4398 | 2612.23910 | 2026-12 | Certify with Cheap Keys, Attend with Exact Ones: Shadow-Key Mass Certificates for Sparse Attention | attn,fresh6 | metadata |  |
| 4399 | 2612.23917 | 2026-12 | IG-FM: Imputation-Guided Flow Matching for Multivariate Time-Series Generation | fresh6 | metadata |  |
| 4400 | 2612.23918 | 2026-12 | SpeCo: Unifying Draft Model Training for Speculative Decoding | speed,fresh6 | metadata |  |
| 4401 | 2612.23920 | 2026-12 | Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models | ssm | metadata |  |
| 4402 | 2612.23924 | 2026-12 | DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding | speed,fresh6 | metadata |  |
| 4403 | 2612.23927 | 2026-12 | Facet: Query-Anchored Tangent Summaries of Skipped Chunks for Long-Context Attention | attn | metadata |  |
| 4404 | 2612.23940 | 2026-12 | Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing | attn,speed,fresh6 | metadata |  |
| 4405 | 2612.23949 | 2026-12 | EGRGC: Evidence-Gated Reference Group Consistency for Long-Tailed Deep Metric Learning | fresh6 | metadata |  |
| 4406 | 2612.23953 | 2026-12 | Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream | attn | metadata |  |
| 4407 | 2612.23966 | 2026-12 | Where Does More Computation Help? Investigating Spatial Heterogeneity in Geospatial Forecasting with Looped Tr | ssm | metadata |  |
| 4408 | 2612.23995 | 2026-12 | STAR: Stratified Invariance and Action Refinement Empower Tiny Policies to Rival Billion-Parameter VLAs | fresh6 | metadata |  |
| 4409 | 2612.24012 | 2026-12 | Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters | speed,fresh6 | metadata |  |
| 4410 | 2612.24021 | 2026-12 | Harvesting Epsilon-Near-Zero Hyperbolicity of Anisotropic Crystals at Extreme Ultraviolet Frequencies | fresh6 | metadata |  |
| 4411 | 2612.24036 | 2026-12 | Optimal Operation Strategy III: Transient Performance for the Optimal Cost | attn | metadata |  |
| 4412 | 2612.24052 | 2026-12 | Quantization of electric charge and electrostrong interaction | quant | metadata |  |
| 4413 | 2612.24078 | 2026-12 | Entanglement Distillation via Hybrid Coherent Control of Paths and Causal Order | distill | metadata |  |
| 4414 | 2612.24090 | 2026-12 | A Building-Informed Surrogate Model for the Temporal Shape of Outdoor RF-EMF Exposure | fresh6 | metadata |  |
| 4415 | 2612.24148 | 2026-12 | Inefficiency and Redistribution in a Partial-Information Relative-Performance Portfolio Game | attn | metadata |  |
| 4416 | 2612.24159 | 2026-12 | The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in  | quant,fresh6 | metadata |  |
| 4417 | 2612.24160 | 2026-12 | From Offline Trajectories to Online Adaptation: A Multimodal JEPA Pretraining Study on Pokemon Red | fresh6 | metadata |  |
| 4418 | 2612.24184 | 2026-12 | What Validation Misses: Evaluating Low-Rank Adaptation of DINOv2 for Aerial Semantic Segmentation | fresh6 | metadata |  |
| 4419 | 2612.24191 | 2026-12 | A Workflow for Evaluating Implications of Induced Non-axisymmetric Currents in Fusion Devices | fresh6 | metadata |  |
| 4420 | 2612.24193 | 2026-12 | UniVIA: A Unified Video Intelligence Architecture for Offline Understanding and Duplex Streaming Interaction | fresh6 | metadata |  |
| 4421 | 2612.24212 | 2026-12 | Universal emergence of quantum interference patterns of massive particles | fresh6 | metadata |  |
| 4422 | 2612.24263 | 2026-12 | Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model | fresh6 | metadata |  |
| 4423 | 2612.24270 | 2026-12 | Deep State Space Model Predictive Control for Quadrotor Trajectory Tracking | ssm | metadata |  |
| 4424 | 2612.24277 | 2026-12 | Performance Estimation Reveals Worst-Case Limitations of Finite-Horizon LQR | attn | metadata |  |
| 4425 | 2612.24291 | 2026-12 | ConciseQuant: Suppressing Redundant Reflection in Post-Training Quantization for Reasoning Models | quant | metadata |  |
| 4426 | 2612.24319 | 2026-12 | From Prediction to Discovery: Learning Climate Teleconnections with Graph-Guided State Space Models | ssm | metadata |  |
| 4427 | 2612.24323 | 2026-12 | Generalised Autoregressive Gamma Processes | ssm | metadata |  |
| 4428 | 2612.24349 | 2026-12 | Performance of a monolithic stitched sensor with timing: the ALICE ITS3 MOST | attn | metadata |  |
| 4429 | 2612.24351 | 2026-12 | From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Dis | distill | metadata |  |
| 4430 | 2612.24385 | 2026-12 | SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning | quant | metadata |  |
| 4431 | 2612.24441 | 2026-12 | EgoAhead: Egocentric Human Motion Understanding with Joint Video-Motion Prediction | speed | metadata |  |
| 4432 | 2612.24448 | 2026-12 | Beyond the Diagram: Probing VLMs on Bangla Geometry | data | metadata |  |
| 4433 | 2612.24450 | 2026-12 | PairLens: Uncloaking the Secret Representation Space of Linearly Obfuscated LLMs | fresh6 | metadata |  |
| 4434 | 2612.24451 | 2026-12 | A Multi-Node Performance Evaluation of Shared Edge AI Inference | attn | metadata |  |
| 4435 | 2612.24481 | 2026-12 | Cockatiel Singer: A Unified Song Foundation Model with Attention-Anchored Post-Training | fresh6 | metadata |  |
| 4436 | 2612.24497 | 2026-12 | HelixLoop: Scaling Looped Transformers with Loop Transition Blocks | fresh6 | metadata |  |
| 4437 | 2612.24507 | 2026-12 | Relativistic tidal properties of realistic anisotropic neutron stars | fresh6 | metadata |  |
| 4438 | 2612.24517 | 2026-12 | Comparing Neural Network Representations with Bayesian Prior Predictive Distributions | fresh6 | metadata |  |
| 4439 | 2612.24527 | 2026-12 | All Distillable States are Multi-Copy Bell Nonlocal | distill | metadata |  |
| 4440 | 2612.24553 | 2026-12 | Distillation-Based CTDE for Collaborative Transportation of Unknown Objects Across Team Sizes with Local Colli | distill | metadata |  |
| 4441 | 2612.24571 | 2026-12 | RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer | fresh6 | metadata |  |
| 4442 | 2612.24572 | 2026-12 | IwaPE: Symplectic Positional Encoding via the Iwasawa Decomposition | pos | metadata |  |
| 4443 | 2612.24577 | 2026-12 | Tracy-Widom calculus, noncommutative algebra, and Edgeworth expansions for unitary ensembles | fresh6 | metadata |  |
| 4444 | 2612.24579 | 2026-12 | PHASE: History-Aware Perception for Memory-Dependent Robot Manipulation | fresh6 | metadata |  |
| 4445 | 2612.24603 | 2026-12 | EvoDRL: Evolve, Distill, and Reinforce -- From Self-Evolving LLM Portfolios to Compact Students under Sparse F | distill | metadata |  |
| 4446 | 2612.24604 | 2026-12 | Scaling Laws for Speech-Only Language Models | fresh6 | metadata |  |
| 4447 | 2612.24620 | 2026-12 | An ECG-based Biometric Authentication System using Deep Learning | fresh6 | metadata |  |
| 4448 | 2612.24630 | 2026-12 | Agentic visual retrieval-augmented generation for evidence-grounded land-use characterization | ngram | metadata |  |
| 4449 | 2612.24632 | 2026-12 | Computational cost reduction strategies for all-electron fully self-consistent $GW$ in molecules and solids | fresh6 | metadata |  |
| 4450 | 2612.24638 | 2026-12 | Learning Motion Priors for Robust Human-Like Path-Conditioned Humanoid Whole-Body Control | fresh6 | metadata |  |
| 4451 | 2612.24643 | 2026-12 | QUILT: Quantum Observable Encoded Static Biases for Pruned MoE Recovery | fresh6 | metadata |  |
| 4452 | 2612.24650 | 2026-12 | Which neural network layers have stable representations? | fresh6 | metadata |  |
| 4453 | 2612.24689 | 2026-12 | Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence | fresh6 | metadata |  |
| 4454 | 2612.24729 | 2026-12 | Neural Decoding for Brain-Machine Interfaces: A Review and Roadmap via the Lens of Signal Separation | fresh6 | metadata |  |
| 4455 | 2612.24777 | 2026-12 | Predicting Semantic Latents for Robust and Efficient World-Action Models | fresh6 | metadata |  |
| 4456 | 2612.24781 | 2026-12 | Efficient Concept-Level Representation Learning with Cross-Document Context Awareness | fresh6 | metadata |  |
| 4457 | 2612.24788 | 2026-12 | Spatial Multiplexing for Scalable Parallel Inference on a Shared Photonic Processor | fresh6 | metadata |  |
| 4458 | 2612.24800 | 2026-12 | Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation | fresh6 | metadata |  |
| 4459 | 2612.24808 | 2026-12 | TOPSPIN: A Domain-Specific Choreographic Language for Performance Analysis of Distributed Systems | attn | metadata |  |
| 4460 | 2612.24815 | 2026-12 | Don't Restart the Loop: Carrying State in Looped Diffusion Language Models | fresh6 | metadata |  |
| 4461 | 2612.24914 | 2026-12 | Probing the Symmetries of Strongly Regular Graphs and a Resolution of Two Conjectures of Babai | fresh6 | metadata |  |
| 4462 | 2612.24951 | 2026-12 | Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective | ssm,pos | metadata |  |
| 4463 | 2612.24976 | 2026-12 | Beyond Stateless Composition: Disentangling Interface Compliance and Stateful Transfer in Cyclic Control Code  | fresh6 | metadata |  |
| 4464 | 2612.24987 | 2026-12 | Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models | fresh6 | metadata |  |
| 4465 | 2612.25077 | 2026-12 | Query Likelihood, Three Decades Later | fresh6 | metadata |  |
| 4466 | 2612.25096 | 2026-12 | Completing the Leading Stringy Corrections to Type II Supergravity | fresh6 | metadata |  |
| 4467 | 2612.25102 | 2026-12 | Two-way assisted quantum and secret-key capacities from bipartite state distillation | distill | metadata |  |
| 4468 | 2612.25117 | 2026-12 | World Model Planning for Autonomous Mobile Energy Storage in Distribution Network Restoration | ssm | metadata |  |
| 4469 | 2612.25118 | 2026-12 | Krylov Complexity of Wilson Loops: From Scalar Fields to Yang-Mills Theory | fresh6 | metadata |  |
| 4470 | 2612.25128 | 2026-12 | Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry | pos | metadata |  |
| 4471 | 2612.25144 | 2026-12 | PokeBot: Physics-Ready Digital Twins from a Phone and a Poke | fresh6 | metadata |  |
| 4472 | 2612.25146 | 2026-12 | Shockwaves in type IIB warped compactifications and graviton mediated amplitudes | fresh6 | metadata |  |
| 4473 | 2612.25270 | 2026-12 | Calibrating Rydberg atom quantum simulator from many-body dynamics using diffusion transformer | pos | metadata |  |
| 4474 | 2612.25271 | 2026-12 | Inverse Grounding Under Attack: The Recurrent State of VLMs as a Security Surface | attn,ssm | metadata |  |
| 4475 | 2612.25280 | 2026-12 | Zero Entropy Speculative Decoding | speed,fresh6 | metadata |  |
| 4476 | 2612.25296 | 2026-12 | Ultracompact minihalo abundances and their implications for primordial black hole formation | fresh6 | metadata |  |
| 4477 | 2612.25316 | 2026-12 | V3101 Cyg as a Cataclysmic Variable Born with a Brown Dwarf Donor | fresh6 | metadata |  |
| 4478 | 2612.25326 | 2026-12 | Do intervening clusters significantly enhance the millilensing probability for distant compact radio sources? | fresh6 | metadata |  |
| 4479 | 2612.25332 | 2026-12 | Dark Matter from flavour deconstruction | fresh6 | metadata |  |
| 4480 | 2612.25365 | 2026-12 | Exploring Hardware Support for Ternary LLMs in CPUs | quant | metadata |  |
| 4481 | 2612.25371 | 2026-12 | Constraint preserving quantum circuits for credit line optimization | fresh6 | metadata |  |
| 4482 | 2612.25382 | 2026-12 | Re-encoding Continuous Markowitz Portfolio Optimization as Discrete QUBO Problems | fresh6 | metadata |  |
| 4483 | 2612.25419 | 2026-12 | Entity J-Space Is an Output Interface, Not the Consumer-Independent Code at the Memory Position | fresh6 | metadata |  |
| 4484 | 2612.25461 | 2026-12 | SkipStop: Self-Distilling Whether and How Long to Think without a Verifier | distill,fresh6 | metadata |  |
| 4485 | 2612.25499 | 2026-12 | Do Words Outweigh Visual Evidence? Probing Inside Pathology VLMs | fresh6 | metadata |  |
| 4486 | 2612.25521 | 2026-12 | Dynamic survival modelling of live-cell imaging data: time-varying effects of syntaxin on the residence time o | fresh6 | metadata |  |
| 4487 | 2612.25528 | 2026-12 | Benchmarking the Transferability of Vision Foundation Models to Medical Image Classification | fresh6 | metadata |  |
| 4488 | 2612.25545 | 2026-12 | Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics | fresh6 | metadata |  |
| 4489 | 2612.25566 | 2026-12 | Yachachiq-Yachakuq: Teacher-Student Transfer and Candidate Reranking for Puno Quechua ASR | fresh6 | metadata |  |
| 4490 | 2612.25579 | 2026-12 | SafeServe: Securing LLM Agents via Introspective Serving | attn,long | metadata |  |
| 4491 | 2612.25581 | 2026-12 | Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering | ngram | metadata |  |
| 4492 | 2612.25582 | 2026-12 | Performance Analysis of Differential Space-Time Line Code | attn | metadata |  |
| 4493 | 2612.25599 | 2026-12 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models | ssm,speed | metadata |  |
| 4494 | 2612.25616 | 2026-12 | SPEC. I. Spectroscopic PEriod Change of J0651+2844, a Method for LISA Binaries | fresh6 | metadata |  |
| 4495 | 2612.25639 | 2026-12 | Automated Space Mission Design via Agentic Loops | fresh6 | metadata |  |
| 4496 | 2612.25654 | 2026-12 | Frozen RNA Foundation Models Already Generalize: On-Policy Iterative Refinement with Vizsla | fresh6 | metadata |  |
| 4497 | 2612.25683 | 2026-12 | Stationary non-ideal cylindrical flux ropes: orthogonal decomposition, Maxwell locking and magnetic helicity | pos | metadata |  |
| 4498 | 2612.25687 | 2026-12 | Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers | attn,ssm | metadata |  |
| 4499 | 2612.25692 | 2026-12 | ECG-CAST: Pretraining an ECG Foundation Model on Machine-Generated Interpretations | ssm | metadata |  |
| 4500 | 2612.25706 | 2026-12 | Robust Transfer Learning in Likelihood Agnostic Bayesian Regression Models | fresh6 | metadata |  |
| 4501 | 2612.25716 | 2026-12 | PinPatch: Self-Evolving Agent Procedures that Learn from Failure without Self-Diagnosis | fresh6 | metadata |  |
| 4502 | 2612.25717 | 2026-12 | RoboQuiz 1.0: Towards General Physical Agents | fresh6 | metadata |  |
| 4503 | 2612.25726 | 2026-12 | Quorum: A Multi-Reference Benchmark for Egocentric Video Captioning | fresh6 | metadata |  |
| 4504 | 2612.25731 | 2026-12 | O-MoE: Oblivious Mixture-of-Experts in Confidential LLM Inference | byte | metadata |  |
| 4505 | 2612.25732 | 2026-12 | Learned Rotations for Low-Bandwidth Pipeline-Parallel GRPO | quant | metadata |  |
| 4506 | 2612.25759 | 2026-12 | Hypervelocity Stars in Gaia DR4: A Closer Look at RVS Spectra, Epoch Astrometry, and Galactic Center Origin | fresh6 | metadata |  |
| 4507 | 2612.25768 | 2026-12 | Prune to Fuse: Multi-sensor Fusion as a Token Pruning Problem for Vision-Language Models | fresh6 | metadata |  |
| 4508 | 2612.25777 | 2026-12 | ASUKA: Aligned Semantics and Unified Karyology Architecture for Pathology-Grounded Coarse-to-Fine Nuclei Insta | fresh6 | metadata |  |
| 4509 | 2612.25785 | 2026-12 | OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones | fresh6 | metadata |  |
| 4510 | 2612.25814 | 2026-12 | CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers | attn,fresh6 | metadata |  |
| 4511 | 2612.25816 | 2026-12 | Internalizing the Unspoken: Test-Time Self-Distillation for Implicit Response Control in Speech Language Model | distill,fresh6 | metadata |  |
| 4512 | 2612.25827 | 2026-12 | Recovering Tool Caches from Mutable Contexts via Projection Steering | fresh6 | metadata |  |
| 4513 | 2612.25854 | 2026-12 | Tensor Restriction and Next-Token Response in Power Law Graph Attention | pos | metadata |  |
| 4514 | 2612.25884 | 2026-12 | A Dichotomy for Complex-Valued Holant Problems on Every Finite Domain | fresh6 | metadata |  |
| 4515 | 2612.25893 | 2026-12 | Buoyancy-Assisted Phase-Change Actuation of a Soft Robotic Limb Using Ambient Thermal Stimuli | fresh6 | metadata |  |
| 4516 | 2612.25895 | 2026-12 | Information Flow within Infinite-Dimensional Systems | fresh6 | metadata |  |
| 4517 | 2612.25899 | 2026-12 | Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers | pos | metadata |  |
| 4518 | 2612.25909 | 2026-12 | DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding | speed,fresh6 | metadata |  |
| 4519 | 2612.25911 | 2026-12 | Grounding One Object at a Time: History Heads Read Generated Boxes to Avoid Repeating Objects in Vision-Langua | fresh6 | metadata |  |
| 4520 | 2612.25912 | 2026-12 | RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric F | attn,long | metadata |  |
| 4521 | 2612.25920 | 2026-12 | Generative vs. Embedding-Based Emotion Recognition in Dialogue: The Role of Symbolic Multimodal Cues | fresh6 | metadata |  |
| 4522 | 2612.25924 | 2026-12 | Probing dark matter using gravitational-wave strong lensing: Characterisation of systematic errors | fresh6 | metadata |  |
| 4523 | 2612.25948 | 2026-12 | Few-Shot Cross-Day Neural Decoding of Attempted Handwriting | ssm | metadata |  |
| 4524 | 2612.25949 | 2026-12 | Demonstration-Free VLA Adaptation by Inferring Actions from Task-Agnostic Probing | fresh6 | metadata |  |
| 4525 | 2612.25956 | 2026-12 | Fast-SAM3Dv2: 3Dfy Anything in Images Faster with High-Fidelity Reconstruction | attn | metadata |  |
| 4526 | 2612.25958 | 2026-12 | Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation | attn | metadata |  |
| 4527 | 2612.25962 | 2026-12 | TOSS: Test-Time On-Policy Self-Distillation for Continual Self-Improvement | distill,fresh6 | metadata |  |
| 4528 | 2612.25986 | 2026-12 | EffectVLA: Grounding Action Representations through Effect Prediction | fresh6 | metadata |  |
| 4529 | 2612.25996 | 2026-12 | Software Engineering 3.0: A Specification-Driven Agentic Engineering Paradigm | fresh6 | metadata |  |
| 4530 | 2612.26024 | 2026-12 | Micro-Saccadic Response Forensics: Separating Probing Dynamics from Connectome Wiring | fresh6 | metadata |  |
| 4531 | 2612.26034 | 2026-12 | ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference | speed,fresh6 | metadata |  |
| 4532 | 2612.26035 | 2026-12 | Before Explicit Patch-Level Correspondence: A Controlled Audit of Aggregation in Cross-View Assembly-State Mat | fresh6 | metadata |  |
| 4533 | 2612.26075 | 2026-12 | Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation | distill,fresh6 | metadata |  |
| 4534 | 2612.26076 | 2026-12 | First-principles investigation of exciton binding energies, photovoltaic performance, and band alignment of ni | attn | metadata |  |
| 4535 | 2612.26085 | 2026-12 | EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving | fresh6 | metadata |  |
| 4536 | 2612.26096 | 2026-12 | Better Selection, Worse Recognition? Joint Relative and Absolute Supervision for N-Best ASR Distillation | distill | metadata |  |
| 4537 | 2612.26111 | 2026-12 | Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillatio | distill | metadata |  |
| 4538 | 2612.26137 | 2026-12 | TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models | pos,fresh6 | metadata |  |
| 4539 | 2612.26157 | 2026-12 | LLM$^{2}$RBTP: Verified Multi-Robot Behavior Tree Planning and Runtime Adaptation | fresh6 | metadata |  |
| 4540 | 2612.26162 | 2026-12 | Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding | speed,fresh6 | metadata |  |
| 4541 | 2612.26164 | 2026-12 | TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans | ssm,fresh6 | metadata |  |
| 4542 | 2612.26169 | 2026-12 | DJSCC-DiVeQ: Differentiable Hard Quantization for Constellation-Constrained Semantic Image Transmission | quant,fresh6 | metadata |  |
| 4543 | 2612.26203 | 2026-12 | Modality-Depth Routing for Visual Reasoning in VLM Post-Training | fresh6 | metadata |  |
| 4544 | 2612.26217 | 2026-12 | Adaptive Knot Quantization with Usage-Weighted Error for Efficient Look-Up Table Compression in Image Super-Re | quant | metadata |  |
| 4545 | 2612.26227 | 2026-12 | Spatial-temporal Attributes Enhanced Prompt Weighting and Fusion for Video Recognition | fresh6 | metadata |  |
| 4546 | 2612.26237 | 2026-12 | DecOne: Fine-Tuning a Small Multimodal Decision Model for Legal-Action Robot Choices and Calibrated Escalation | fresh6 | metadata |  |
| 4547 | 2612.26261 | 2026-12 | GeoVerdict: Image Geolocalization as Dynamic Evidential Argumentation with Vision-Language Agents | fresh6 | metadata |  |
| 4548 | 2612.26278 | 2026-12 | Domain-Adversarial Training Under Label Shift Can Silently Invert Out-of-Distribution Detection | fresh6 | metadata |  |
| 4549 | 2612.26285 | 2026-12 | Optimizing RAG Performance through Regime-Dependent Causal Modeling | attn,fresh6 | metadata |  |
| 4550 | 2612.26301 | 2026-12 | NLC$^2$: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome | fresh6 | metadata |  |
| 4551 | 2612.26305 | 2026-12 | Overtaking at Highway Speed: A Maneuver-Aware Decision Layer for Autoware | fresh6 | metadata |  |
| 4552 | 2612.26322 | 2026-12 | Distribution Matching for Long-tailed Dataset Distillation | distill | metadata |  |
| 4553 | 2612.26335 | 2026-12 | Distillability Implies Many-Copy Bell Nonlocality | distill | metadata |  |
| 4554 | 2612.26350 | 2026-12 | LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models | speed,fresh6 | metadata |  |
| 4555 | 2612.26372 | 2026-12 | Online Context Distillation: Learning from a Single Forward Pass | distill | metadata |  |
| 4556 | 2612.26384 | 2026-12 | Estimating Operator Fatigue During Manual Assembly with a State-Space Model of Wearable Eye-Tracking Signals | ssm | metadata |  |
| 4557 | 2612.26402 | 2026-12 | Quantum HiPPO State-Space Memory via Schrödingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Pi | ssm | metadata |  |
| 4558 | 2612.26432 | 2026-12 | Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models | fresh6 | metadata |  |
| 4559 | 2612.26475 | 2026-12 | The Tracy--Widom distribution for $β=2n$ and the matrix Painlevé II equation | fresh6 | metadata |  |
| 4560 | 2612.26480 | 2026-12 | HPIC: A High Performance Instruction Cache for RISC-V manycores | attn | metadata |  |
| 4561 | 2612.26484 | 2026-12 | CHORD: A State-Space EEG Foundation Model with Low-Rank Cross-Channel Coupling | ssm | metadata |  |
| 4562 | 2612.26521 | 2026-12 | MooM: A Unified Multimodal Motion Engine for Heterogeneous Humanoids | fresh6 | metadata |  |
| 4563 | 2612.26528 | 2026-12 | SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models | ssm,fresh6 | metadata |  |
| 4564 | 2612.26548 | 2026-12 | When Do Two Photons Suffice to Bound Multiphoton Contamination? | fresh6 | metadata |  |
| 4565 | 2612.26563 | 2026-12 | Sixteen-Point Quantizers of the Standard Gaussian: Symmetric Codes and Certified Bounds | quant | metadata |  |
| 4566 | 2612.26569 | 2026-12 | Memorization Diagnostics for Code LLMs Should Be Architecture and Scale Aware | fresh6 | metadata |  |
| 4567 | 2612.26590 | 2026-12 | Locking Two-Way Distillable Entanglement and the Secret Key Rate with One Classical Bit | distill | metadata |  |
| 4568 | 2612.26601 | 2026-12 | Implicit Neural Tokenizers | long | metadata |  |
| 4569 | 2612.26609 | 2026-12 | PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving | attn,fresh6 | metadata |  |
| 4570 | 2612.26612 | 2026-12 | NeuroMDD: Frontal EEG Biomarker Discovery and Cross-Dataset Replication for Major Depressive Disorder | fresh6 | metadata |  |
| 4571 | 2612.26615 | 2026-12 | Beyond KV Isolation: Cross-Tenant Leakage from Shared Speculative Corpora in LLM Serving | speed,fresh6 | metadata |  |
| 4572 | 2612.26618 | 2026-12 | Multimodal Learning Analytics in Open-Ended Learning Environments | fresh6 | metadata |  |
| 4573 | 2612.26631 | 2026-12 | Panova 1.0: A Foundation Model for Panoramic Image Generation | pos | metadata |  |
| 4574 | 2612.26645 | 2026-12 | READit: Rapid and Efficient Attention-based Distillation for Irregularly Sampled Light Curves | attn,distill,fresh6 | metadata |  |
| 4575 | 2612.26647 | 2026-12 | Performance Evaluation of VibeCodeHPC with a Supervisor LLM | attn | metadata |  |
| 4576 | 2612.26652 | 2026-12 | The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in | quant | metadata |  |
| 4577 | 2612.26671 | 2026-12 | PMM: Physicalizing the Motion Manifold through Supervised Tracking | fresh6 | metadata |  |
| 4578 | 2612.26675 | 2026-12 | Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation | distill | metadata |  |
| 4579 | 2612.26689 | 2026-12 | A Self-Supervised Foundation Model for Cellular Morphology in Computational Pathology | fresh6 | metadata |  |
| 4580 | 2612.26690 | 2026-12 | FreeFlow: Reference-Free Flow Matching for Proton-Proton Hadronic Event Generation, Joint Conformal Uncertaint | fresh6 | metadata |  |
| 4581 | 2612.26712 | 2026-12 | Vibe-Anime: Making 2D Performances Programmable through a Unified Object Model and Synchronized Spatial Comput | attn | metadata |  |
| 4582 | 2612.26721 | 2026-12 | Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models | fresh6 | metadata |  |
| 4583 | 2612.26724 | 2026-12 | Hierarchical Cross-Modal Distillation for Cancer Survival Prediction from Whole Slide Images | distill,fresh6 | metadata |  |
| 4584 | 2612.26755 | 2026-12 | LISA time-frequency response for extreme-mass ratio inspirals | fresh6 | metadata |  |
| 4585 | 2612.26756 | 2026-12 | Projection View of Probing in MIP: A Computational Study | fresh6 | metadata |  |
| 4586 | 2612.26786 | 2026-12 | Koopman Amplitudes and Floquet Asymptotics of Oscillatory Reaction--Diffusion Patterns | fresh6 | metadata |  |
| 4587 | 2612.26797 | 2026-12 | Predicting Bivariate Bicycle Code Performance | attn | metadata |  |
| 4588 | 2612.26827 | 2026-12 | Probing anomalous quartic gauge couplings with diphotons and missing energy at muon colliders | fresh6 | metadata |  |
| 4589 | 2612.26839 | 2026-12 | General-to-Specific Knowledge Transfer: Modality-Aware On-Policy Distillation for Compact RGB-T Vision-Languag | distill,fresh6 | metadata |  |
| 4590 | 2612.26840 | 2026-12 | Weight-Space Response Oracles: Generalizing Program Equilibrium from Code to Neural Weights | fresh6 | metadata |  |
| 4591 | 2612.26850 | 2026-12 | The celerity of footprints as a probe of wall turbulence. Reattachment across scales | fresh6 | metadata |  |
| 4592 | 2612.26854 | 2026-12 | Malicious Thoughts: Compiling Malware into Language Models without Training | quant | metadata |  |
| 4593 | 2612.26865 | 2026-12 | Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students | distill | metadata |  |
| 4594 | 2612.26870 | 2026-12 | ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reason | fresh6 | metadata |  |
| 4595 | 2612.26871 | 2026-12 | Full temporal response encoding for multistate microwave frequency sensing in a Brillouin photonic link | fresh6 | metadata |  |
| 4596 | 2612.26885 | 2026-12 | Climbing the Ladder: Quantile-based Curricula for the Distributional Approximation of LLMs under Rare Constrai | data,fresh6 | metadata |  |
| 4597 | 2612.26888 | 2026-12 | A trapped-ion simulation stack driven by timing-accurate ARTIQ emulation | fresh6 | metadata |  |
| 4598 | 2612.26897 | 2026-12 | Cross-validation Inference for Comparing Procedures with Similar Predictive Performance | attn | metadata |  |
| 4599 | 2612.26899 | 2026-12 | Fast Block Diffusion Training via Multi-Mask Context Sharing | attn,fresh6 | metadata |  |
| 4600 | 2612.26909 | 2026-12 | Knowing Is Not Acting: When Better Representations Fail to Improve Robot Control | fresh6 | metadata |  |
| 4601 | 2612.26952 | 2026-12 | Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference | quant | metadata |  |
| 4602 | 2612.26959 | 2026-12 | Alambic: Open Medical Rerankers | fresh6 | metadata |  |
| 4603 | 2612.26966 | 2026-12 | Agensh 1.5: Advancing the Cost-Performance Pareto Frontier with Multi-Agent Intelligence | attn | metadata |  |
| 4604 | 2612.26985 | 2026-12 | VideoScale: Uncovering Decisive Moments by Tracking Evidence Balance in Long Video Understanding | fresh6 | metadata |  |
| 4605 | 2612.26988 | 2026-12 | FeatMode: Conditional Distillation of Visual Representations | distill | metadata |  |
| 4606 | 2612.26991 | 2026-12 | AquaMamba: Physics-Guided Residual Learning for Underwater Image Enhancement | ssm | metadata |  |
| 4607 | 2612.27012 | 2026-12 | Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work | ssm,fresh6 | metadata |  |
| 4608 | 2612.27025 | 2026-12 | Integrability and quantization of decorated quiver varieties | quant | metadata |  |
| 4609 | 2612.27029 | 2026-12 | Fast Weight External Memory | long | metadata |  |
| 4610 | 2612.27039 | 2026-12 | ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs | fresh6 | metadata |  |
| 4611 | 2612.27041 | 2026-12 | GXSplat: High performance GPU accelerated 3DGS-based X-ray imaging | attn | metadata |  |
| 4612 | 2612.27051 | 2026-12 | HD 165353: The Nearest Known Neutron-Star Candidate Orbiting a Sun-like Star, 250 Light-Years Away | fresh6 | metadata |  |
| 4613 | 2612.27054 | 2026-12 | OccSum: Occurrence-Based Keyframe Selection for Video Summarization | fresh6 | metadata |  |
| 4614 | 2612.27072 | 2026-12 | Towards Performance Evaluation of Object Tracking for Rapid Drone Motion in LWIR | attn | metadata |  |
| 4615 | 2612.27074 | 2026-12 | Improved Local Performance Robustness of the XMSE-matching Bayes Estimator over the Empirical Bayes Estimator | attn | metadata |  |
| 4616 | 2612.27090 | 2026-12 | Bulk superconducting gap and pair-breaking excitation in bilayer nickelates | fresh6 | metadata |  |
| 4617 | 2612.27095 | 2026-12 | Science Performance of the INO Telescope: Results from Commissioning | attn | metadata |  |
| 4618 | 2612.27116 | 2026-12 | PathMark: Structured Encoding and Two-Stage List Decoding for Multi-Bit LLM Watermarking | fresh6 | metadata |  |
| 4619 | 2612.27122 | 2026-12 | Uncovering the intergalactic medium temperature in quasar proximity zones during reionisation with machine lea | fresh6 | metadata |  |
| 4620 | 2612.27170 | 2026-12 | You Only Denoise Once: $L_1$ Fine-Tuning for One-Step Action Prediction in World Action Models | speed | metadata |  |
| 4621 | 2612.27188 | 2026-12 | The QCD Phase Diagram: chiral crossover and deconfinement | fresh6 | metadata |  |
| 4622 | 2612.27215 | 2026-12 | Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation | distill | metadata |  |
| 4623 | 2612.27227 | 2026-12 | Sampling a Language Model by Perturbing Its Weights | fresh6 | metadata |  |
| 4624 | 2612.27261 | 2026-12 | SURGE: GPU-parallel river routing with the implicit kinematic wave | fresh6 | metadata |  |
| 4625 | 2612.27306 | 2026-12 | Performance Analysis of Multi-RIS-assisted Integrated Sensing and Communication Networks | attn | metadata |  |
| 4626 | 2612.27312 | 2026-12 | Phase dependent optical response of hybrid cavity magnonical system | fresh6 | metadata |  |
| 4627 | 2612.27318 | 2026-12 | Anomalous dimension of the BFKL detector in QCD at two loops and beyond | fresh6 | metadata |  |
| 4628 | 2612.27328 | 2026-12 | Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficie | fresh6 | metadata |  |
| 4629 | 2612.27335 | 2026-12 | Model Compression and Inference Acceleration for Large Language Models: A Survey | quant,speed,fresh6 | metadata |  |
| 4630 | 2612.27346 | 2026-12 | Iron before its time: prompt Type Ia supernova enrichment in rapidly growing black hole hosts | fresh6 | metadata |  |
| 4631 | 2612.27391 | 2026-12 | Axial perturbations of viscous stars: quasinormal modes, tidal response, and gravitational-wave scattering | fresh6 | metadata |  |
| 4632 | 2612.27394 | 2026-12 | Compositional Inverse Rendering: Objects as Imperfect Light Probes | fresh6 | metadata |  |
| 4633 | 2612.27420 | 2026-12 | VLM-Guided Cross-Encoders for Scalable Search Relevance | fresh6 | metadata |  |
| 4634 | 2612.27439 | 2026-12 | STOP: Sparse Task-Orthogonal Projections for Controlled Sharing in Multi-Task Recommendation | fresh6 | metadata |  |
| 4635 | 2612.27495 | 2026-12 | Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defens | fresh6 | metadata |  |
| 4636 | 2612.27517 | 2026-12 | Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models | pos | metadata |  |
| 4637 | 2612.27544 | 2026-12 | Arma: a high-performance BFT ordering service for Chaguar | attn | metadata |  |
| 4638 | 2612.27569 | 2026-12 | Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals | quant | metadata |  |
| 4639 | 2612.27599 | 2026-12 | A reduction of the (slightly weakened) gap conjecture | fresh6 | metadata |  |
| 4640 | 2612.27617 | 2026-12 | TC-Next: Implement Profiles for a Plug-and-Play ISO 11783 Task Controller | fresh6 | metadata |  |
| 4641 | 2612.27644 | 2026-12 | Digital Twins for Chemical Engineering Research, Education, and Outreach | fresh6 | metadata |  |
| 4642 | 2612.27650 | 2026-12 | Blind audio effects estimation with parameter-domain flow matching | fresh6 | metadata |  |
| 4643 | 2612.27653 | 2026-12 | SkipBand: Training VLMs on Questions That Are Hard, but Not Too Hard | fresh6 | metadata |  |
| 4644 | 2612.27657 | 2026-12 | Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models | fresh6 | metadata |  |
| 4645 | 2612.27670 | 2026-12 | Efficient Fluctuation-Rescaled Acceptance Criterion for Replica-Exchange Path-Integral Molecular Dynamics | fresh6 | metadata |  |
| 4646 | 2612.27685 | 2026-12 | Foldable Reconfigurable Intelligent Surface for Full-Space Beamforming | fresh6 | metadata |  |
| 4647 | 2612.27692 | 2026-12 | PRISM-DS: Closing the Task-Profile-to-Skill Loop for Data-Science Agents | fresh6 | metadata |  |
| 4648 | 2612.27703 | 2026-12 | Harness engineering as a capacity substitute for small language models on commodity hardware | fresh6 | metadata |  |
| 4649 | 2612.27714 | 2026-12 | SR Data Extraction Plugin: A Browser-Based Tool for AI-Assisted Data Extraction with Source Highlighting and H | fresh6 | metadata |  |
| 4650 | 2612.27717 | 2026-12 | TICK: Self-Grounding from Unlabeled Videos for Open-World Activity Recognition | fresh6 | metadata |  |
| 4651 | 2612.27730 | 2026-12 | Simulation-Based Inference for Line Intensity Mapping: From Summary Statistics to Field-Level Analysis | fresh6 | metadata |  |
| 4652 | 2612.27750 | 2026-12 | Touch to Trust: Checking Vision-Language Claims by Touch Before Acting in Glovebox Waste Sorting | fresh6 | metadata |  |
| 4653 | 2612.27753 | 2026-12 | Discovery of a hot, 9-minute orbital period, ultra-compact accreting binary: BGEM J1853-1854 | fresh6 | metadata |  |
| 4654 | 2612.27759 | 2026-12 | Knowing Why Not to Answer: Evaluating Diagnostic Abstention of Video Agents over Long Egocentric Recordings | fresh6 | metadata |  |
| 4655 | 2612.27765 | 2026-12 | Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression | quant | metadata |  |
| 4656 | 2612.27785 | 2026-12 | Your Cache Leaves a Trail: Prompt Leakage through CPU-GPU KV-Cache Management | long,fresh6 | metadata |  |
| 4657 | 2612.27806 | 2026-12 | Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems | fresh6 | metadata |  |
| 4658 | 2612.27824 | 2026-12 | PanoViT: Applying Spherical Geometry to Vision Transformers for Efficient 360° Panoramic Understanding | pos | metadata |  |
| 4659 | 2612.27839 | 2026-12 | VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention | fresh6 | metadata |  |
| 4660 | 2612.27849 | 2026-12 | Consensus-Anchored Expansion for Noise-Resilient Re-ranking | fresh6 | metadata |  |
| 4661 | 2612.27852 | 2026-12 | Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields | fresh6 | metadata |  |
| 4662 | 2612.27854 | 2026-12 | Decoupled Conservation Flow Matching for Ambiguous Inverse Problems on Physical Networks | fresh6 | metadata |  |
| 4663 | 2612.27861 | 2026-12 | How Far Does the First Post Go? LLM and Human Diagnosis of Performance Problems Reported by FPGA HLS Developer | attn | metadata |  |
| 4664 | 2612.27871 | 2026-12 | Outcome or Process? Rethinking Supervision for Flow-Matching VLA Policies | fresh6 | metadata |  |
| 4665 | 2612.27876 | 2026-12 | Unpaired Image Denoising via Iterative Multi-Mask Distillation | speed,distill,fresh6 | metadata |  |
| 4666 | 2612.27884 | 2026-12 | NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents | speed | metadata |  |
| 4667 | 2612.27891 | 2026-12 | Learning symbolic Koopman representations to discover governing equations from sparse observations | fresh6 | metadata |  |
| 4668 | 2612.27896 | 2026-12 | NOMUS-preview, A Neural Operator Model for Universal Simulation | ssm | metadata |  |
| 4669 | 2612.27926 | 2026-12 | E-SDS: Energy-guided Score Distillation Sampling for Realistic Text-to-3D Synthesis | distill | metadata |  |
| 4670 | 2612.27951 | 2026-12 | What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models | fresh6 | metadata |  |
| 4671 | 2612.27975 | 2026-12 | Forging Obstacles into Reasoning via Guided Exploration | fresh6 | metadata |  |
| 4672 | 2612.27978 | 2026-12 | BLoCS-GDN: Block-Level Streaming and Cooperative Scheduling for Efficient Gated DeltaNet | attn,ssm,long | metadata |  |
| 4673 | 2612.27980 | 2026-12 | A Lightweight Model with Structured Actuation Memory for Full-Centerline Prediction of a Tendon-Driven Continu | ssm | metadata |  |
| 4674 | 2612.27995 | 2026-12 | MICA: Multi-resolution Inference via Curvature-adaptive Scheduling and Entropy-aware Attention | attn | metadata |  |
| 4675 | 2612.28002 | 2026-12 | What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU | quant | metadata |  |
| 4676 | 2612.28008 | 2026-12 | Provenance Verification for Vision-Language Models Robust to Downstream Adaptation | fresh6 | metadata |  |
| 4677 | 2612.28013 | 2026-12 | StreamDelta: Computing Only What Changes in Streaming Video LLMs | ssm | metadata |  |
| 4678 | 2612.28037 | 2026-12 | How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and  | fresh6 | metadata |  |
| 4679 | 2612.28043 | 2026-12 | PROPEL: Global Evolutionary Latents for Autoregressive Protein Language Models | fresh6 | metadata |  |
| 4680 | 2612.28051 | 2026-12 | SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts | quant,fresh6 | metadata |  |
| 4681 | 2612.28085 | 2026-12 | Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes | long,fresh6 | metadata |  |
| 4682 | 2612.28089 | 2026-12 | Semantic-Guided Local-Global Multi-Instance Fusion for Label-Efficient 3D Chest CT Diagnosis | fresh6 | metadata |  |
| 4683 | 2612.28098 | 2026-12 | Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task | attn | metadata |  |
| 4684 | 2612.28115 | 2026-12 | Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox in Long-Term Conversations | ngram | metadata |  |
| 4685 | 2612.28134 | 2026-12 | ViViTac: A Gripper with Vision, Vibration, and Tactile Sensing for Operating Hinged Tools | fresh6 | metadata |  |
| 4686 | 2612.28142 | 2026-12 | Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models | fresh6 | metadata |  |
| 4687 | 2612.28147 | 2026-12 | Ungrounded Spans and Unverified Claims: Auditing and Aligning Explain-then-Decide Models for Partial Audio Dee | fresh6 | metadata |  |
| 4688 | 2612.28156 | 2026-12 | IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation | distill,fresh6 | metadata |  |
| 4689 | 2612.28157 | 2026-12 | Timing performance of a double-sided 3D silicon sensor with square electrode geometry using MIP-like laser sig | attn | metadata |  |
| 4690 | 2612.28160 | 2026-12 | GoWAM: World Action Models with Subgoal Imagination | fresh6 | metadata |  |
| 4691 | 2612.28165 | 2026-12 | View-aware Semi-supervised Multi-task Learning Framework for Fetal Cardiac Ultrasound | fresh6 | metadata |  |
| 4692 | 2612.28168 | 2026-12 | Spike-guided Distillation Enables Energy-Efficient Multimodal Reasoning | distill,fresh6 | metadata |  |
| 4693 | 2612.28172 | 2026-12 | CrossViewReasoner: Spatial Reasoning for Active Perception | fresh6 | metadata |  |
| 4694 | 2612.28201 | 2026-12 | MMAX-ja: A Japanese Audio Benchmark that Localizes, Extends, and Audits Its Source Benchmarks | fresh6 | metadata |  |
| 4695 | 2612.28220 | 2026-12 | SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models | ssm | metadata |  |
| 4696 | 2612.28221 | 2026-12 | Koopman-Guided Diffusion for Probabilistic Time Series Forecasting | speed | metadata |  |
| 4697 | 2612.28227 | 2026-12 | Composable and Exact Context Parallelism for Million-Token LLM Training | attn,ngram | metadata |  |
| 4698 | 2612.28230 | 2026-12 | Optimization of Non-stellarator-symmetric Omnigenous Magnetic Fields | fresh6 | metadata |  |
| 4699 | 2612.28238 | 2026-12 | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth | distill,fresh6 | metadata |  |
| 4700 | 2612.28241 | 2026-12 | Monitorability in Multiplayer Partially Observable Stochastic Games | fresh6 | metadata |  |
| 4701 | 2612.28242 | 2026-12 | Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness | fresh6 | metadata |  |
| 4702 | 2612.28250 | 2026-12 | PhotoDAgger: On-Policy Distillation of Self-Play Driving Policies into End-to-End Planners via Render-to-Photo | distill | metadata |  |
| 4703 | 2612.28253 | 2026-12 | Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents | distill | metadata |  |
| 4704 | 2612.28261 | 2026-12 | LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding | speed,fresh6 | metadata |  |
| 4705 | 2612.28281 | 2026-12 | Enhanced chiral gravitational waves from non-canonical axion inflation with homogeneous backreaction | fresh6 | metadata |  |
| 4706 | 2612.28284 | 2026-12 | Anchor-Conditioned On-Policy Distillation for Concept Erasure in Text-to-Image Generative Models | distill | metadata |  |
| 4707 | 2612.28287 | 2026-12 | Beyond Maximum Entropy in Stationary Online Matching | fresh6 | metadata |  |
| 4708 | 2612.28288 | 2026-12 | Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data | fresh6 | metadata |  |
| 4709 | 2612.28293 | 2026-12 | GameEvoBench: Evaluating Multimodal Coding Agents under Evolving Game Requirements | fresh6 | metadata |  |
| 4710 | 2612.28294 | 2026-12 | TSpot: A Simple Ensemble Sets the One-Frame State of the Art in Tennis Event Spotting | fresh6 | metadata |  |
| 4711 | 2612.28298 | 2026-12 | Assessing Cross-Cohort Generalization of Medical Foundation Models for MRI-based Alzheimer's Disease Classific | fresh6 | metadata |  |
| 4712 | 2612.28314 | 2026-12 | Nambu World Model with Volume Preservation | fresh6 | metadata |  |
| 4713 | 2612.28321 | 2026-12 | SmartInvest: Multi-view Enterprise Ranking and LLM-Assisted Investment Analysis | fresh6 | metadata |  |
| 4714 | 2612.28329 | 2026-12 | Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inferen | fresh6 | metadata |  |
| 4715 | 2612.28330 | 2026-12 | FaithKV: Diagnosing and Mitigating Faithfulness Collapse in Heterogeneous KV-Cache Collaboration | fresh6 | metadata |  |
| 4716 | 2612.28346 | 2026-12 | PeekTok: Pre-Encoder Nested Tokenization for High-Resolution Transformers | pos,fresh6 | metadata |  |
| 4717 | 2612.28354 | 2026-12 | Weight-Space Programming of Reusable Neural Representations for Human Activity Recognition | fresh6 | metadata |  |
| 4718 | 2612.28370 | 2026-12 | Enhancing 3D Medical MLLM via Reverse Chain-of-Thought Reasoning | data,fresh6 | metadata |  |
| 4719 | 2612.28376 | 2026-12 | AI-Powered Text-to-SQL System for Large Databases | fresh6 | metadata |  |
| 4720 | 2612.28378 | 2026-12 | A Benchmark for Compact Aerial Face Recognition Across Acquisition Days | fresh6 | metadata |  |
| 4721 | 2612.28382 | 2026-12 | WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation | distill | metadata |  |
| 4722 | 2612.28387 | 2026-12 | GAF-WAM: Geometry-Aligned Features for Direct Geometric Conditioning within the Action Expert in World Action  | fresh6 | metadata |  |
| 4723 | 2612.28399 | 2026-12 | Expressiveness Limits of GQL Path Patterns | fresh6 | metadata |  |
| 4724 | 2612.28405 | 2026-12 | Counterfactual Value-Guided Adversarial Training in Self-Play for Robust Autonomous Driving | fresh6 | metadata |  |
| 4725 | 2612.28420 | 2026-12 | OptLoop: Joint Step-and-Loop Allocation for Looped Diffusion Transformers | fresh6 | metadata |  |
| 4726 | 2612.28422 | 2026-12 | Dislocation cell structures in ductile single crystals: Cells beat Gauss | fresh6 | metadata |  |
| 4727 | 2612.28478 | 2026-12 | Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation | distill | metadata |  |
| 4728 | 2612.28483 | 2026-12 | DUET: Dual-Axis View Differentiation for Deep Graph Clustering (Full Paper) | fresh6 | metadata |  |
| 4729 | 2612.28502 | 2026-12 | Constraining Potential Third Bodies around Double White Dwarfs with Electromagnetic and Future Gravitational-W | fresh6 | metadata |  |
| 4730 | 2612.28503 | 2026-12 | On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score | attn | metadata |  |
| 4731 | 2612.28507 | 2026-12 | One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Th | fresh6 | metadata |  |
| 4732 | 2612.28509 | 2026-12 | Are the Judges Really Listening? Causal Acoustic Grounding for Reliable Long-Audio Evaluation | fresh6 | metadata |  |
| 4733 | 2612.28510 | 2026-12 | QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation | ngram,fresh6 | metadata |  |
| 4734 | 2612.28513 | 2026-12 | Politics in Control Design: Elections, Courts, and a Bill of Rights for Redundant Feedback Loops | fresh6 | metadata |  |
| 4735 | 2612.28517 | 2026-12 | From Local Edits to Repository Closure: A Benchmark and Evolved Skills for LaTeX Authoring Agents | fresh6 | metadata |  |
| 4736 | 2612.28533 | 2026-12 | A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended M | attn | metadata |  |
| 4737 | 2612.28536 | 2026-12 | Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding | byte,fresh6 | metadata |  |
| 4738 | 2612.28556 | 2026-12 | Accretion Flow and Black Hole Images in Cubic Gravity | fresh6 | metadata |  |
| 4739 | 2612.28564 | 2026-12 | When Is Accuracy Enough? Verifiers as Replacements versus Verifiers as Tests under Correlated AI Experts | fresh6 | metadata |  |
| 4740 | 2612.28565 | 2026-12 | SightLine: What a Vision-Language Model Reads From an Image Is Not What It Answers From | fresh6 | metadata |  |
| 4741 | 2612.28566 | 2026-12 | Few-Shot Transductive Retrieval for Robust MRI Quality Checks | fresh6 | metadata |  |
| 4742 | 2612.28590 | 2026-12 | RoboForcing: Streaming Action-Conditioned World Models across Embodiments | fresh6 | metadata |  |
| 4743 | 2612.28600 | 2026-12 | The Dimensional Cost of Context in Language Models | fresh6 | metadata |  |
| 4744 | 2612.28608 | 2026-12 | How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory | attn,ssm | metadata |  |
| 4745 | 2612.28620 | 2026-12 | Decentralized Software-based EMT Stability Enhancement for Power-electronics-rich Microgrids | ssm | metadata |  |
| 4746 | 2612.28623 | 2026-12 | Tangent Geometry Structures Fine-Tuning Forgetting | fresh6 | metadata |  |
| 4747 | 2612.28626 | 2026-12 | Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Lear | fresh6 | metadata |  |
| 4748 | 2612.28635 | 2026-12 | A Compiler for Position-independent KV Cache Reuse | fresh6 | metadata |  |
| 4749 | 2612.28647 | 2026-12 | Group-Relative Self-Verified Policy Optimization for Label-Free GUI Grounding | fresh6 | metadata |  |
| 4750 | 2612.28663 | 2026-12 | On-the-fly Knowledge Distillation of Vision Foundation Models on Ultra-low-power MCUs | distill | metadata |  |
| 4751 | 2612.28669 | 2026-12 | Where Do Spatial Answers Come From? Tracing Utility Across the Visual Scene | fresh6 | metadata |  |
| 4752 | 2612.28714 | 2026-12 | Don't Drop the Weak Pairs: Alignment-Aware Distillation of Vision-Language Models | distill | metadata |  |
| 4753 | 2612.28719 | 2026-12 | Certifying Segmentation Performance Gains Under Benchmark Reweighting | attn | metadata |  |
| 4754 | 2612.28729 | 2026-12 | Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks | fresh6 | metadata |  |
| 4755 | 2612.28730 | 2026-12 | LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education | fresh6 | metadata |  |
| 4756 | 2612.28738 | 2026-12 | A Foundation Model for Small-Molecule Annotation from Tandem Mass Spectra | fresh6 | metadata |  |
| 4757 | 2612.28739 | 2026-12 | FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding | attn,long | metadata |  |
| 4758 | 2612.28745 | 2026-12 | Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models | fresh6 | metadata |  |
| 4759 | 2612.28748 | 2026-12 | Generalize or Remember? Rethinking Generative Recommendation from a Data-Centric Perspective | fresh6 | metadata |  |
| 4760 | 2612.28757 | 2026-12 | VLMVaccine: A Defense Against Jailbreak Attacks on Vision-Language Models Preserving Legitimate Functionality  | speed | metadata |  |
| 4761 | 2612.28771 | 2026-12 | COMAP Galactic science II: Observations of spinning-dust emission at 30 GHz in the Eagle and Omega nebulae | speed,fresh6 | metadata |  |
| 4762 | 2612.28782 | 2026-12 | Perfect Quantum State Transfer from a Krylov-Space Perspective | fresh6 | metadata |  |
| 4763 | 2612.28783 | 2026-12 | Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs | fresh6 | metadata |  |
| 4764 | 2612.28787 | 2026-12 | Black-Box Parameter Recovery of Multilayer Transformers in FP16: Attack on Pythia-14M | fresh6 | metadata |  |
| 4765 | 2612.28797 | 2026-12 | Discourse-Level Watermarking using Rhetorical Structure Theory | fresh6 | metadata |  |
| 4766 | 2612.28798 | 2026-12 | AffectEdit: What Should an Affective Image Editing Metric Measure? | fresh6 | metadata |  |
| 4767 | 2612.28801 | 2026-12 | Beyond Fixed Rubrics: An LLM-Written Per-Problem Verifier for Math Diagrams | fresh6 | metadata |  |
| 4768 | 2612.28822 | 2026-12 | ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting | pos,fresh6 | metadata |  |
| 4769 | 2612.28827 | 2026-12 | Rediscussion of eclipsing binaries. Paper 34. The pulsating systems V575 Carinae and V681 Carinae in the PLATO | fresh6 | metadata |  |
| 4770 | 2612.28848 | 2026-12 | Kwen: From Post-Trained Qwen to Fixed-State Recurrence | ssm | metadata |  |
| 4771 | 2612.28856 | 2026-12 | ZK-Bind: Stealing-Resistant Zero-Knowledge Watermarking for Large Language Models | fresh6 | metadata |  |
| 4772 | 2612.28863 | 2026-12 | TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment | fresh6 | metadata |  |
| 4773 | 2612.28864 | 2026-12 | APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR | fresh6 | metadata |  |
| 4774 | 2612.28867 | 2026-12 | Aligning and Folding: What Networks Do Before They Learn | fresh6 | metadata |  |
| 4775 | 2612.28878 | 2026-12 | Evaluating the Potential of Small Language Models to Support Mathematics Education | fresh6 | metadata |  |
| 4776 | 2612.28880 | 2026-12 | The Computational Landscape of Constrained Cubic Regularization and Quadratic Programming | fresh6 | metadata |  |
| 4777 | 2612.28897 | 2026-12 | UX-JEPA: Dense Features and World Modeling for Variable-Rate User Web Sessions | fresh6 | metadata |  |
| 4778 | 2612.28906 | 2026-12 | How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits | fresh6 | metadata |  |
| 4779 | 2612.28920 | 2026-12 | SC-KAN: Selective Conditional Injection for Pansharpening with Kolmogorov-Arnold Networks | fresh6 | metadata |  |
| 4780 | 2612.28931 | 2026-12 | InMem: Your VLM Already Knows What to Remember in Streaming Video | fresh6 | metadata |  |
| 4781 | 2612.28943 | 2026-12 | CodeWeave: Code-Driven Data Synthesis for Interleaved Reasoning in Unified Multimodal Models | fresh6 | metadata |  |
| 4782 | 2612.28946 | 2026-12 | Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness | fresh6 | metadata |  |
| 4783 | 2612.28947 | 2026-12 | Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3- | quant,data | metadata |  |
| 4784 | 2612.28988 | 2026-12 | SGNet: A Scan-then-Gaze Network for Efficient Moving Object Detection in Satellite Videos | speed | metadata |  |
| 4785 | 2612.29013 | 2026-12 | Photon transverse momentum and interference in exclusive $J/ψ$ and $φ$ photoproduction in ultra-peripheral col | fresh6 | metadata |  |
| 4786 | 2612.29026 | 2026-12 | What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning? | distill,fresh6 | metadata |  |
| 4787 | 2612.29028 | 2026-12 | MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management | fresh6 | metadata |  |
| 4788 | 2612.29038 | 2026-12 | daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently | fresh6 | metadata |  |
| 4789 | 2612.29053 | 2026-12 | NePO: Matrix-Free Multilevel Preconditioning and Learned Optimization for Injective Surface Parameterization | fresh6 | metadata |  |
| 4790 | 2612.29078 | 2026-12 | How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks | ssm | metadata |  |
| 4791 | 2612.29081 | 2026-12 | From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agen | fresh6 | metadata |  |
| 4792 | 2612.29107 | 2026-12 | On Confidence Estimation in Knowledge-Based Visual Question Answering | fresh6 | metadata |  |
| 4793 | 2612.29110 | 2026-12 | J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking | fresh6 | metadata |  |
| 4794 | 2612.29112 | 2026-12 | Matryoshka Semantic Learning: Goal-Oriented Wireless Communication | fresh6 | metadata |  |
| 4795 | 2612.29115 | 2026-12 | From Relevance to Utility: Yuanbao Search for LLM Agents | fresh6 | metadata |  |
| 4796 | 2612.29141 | 2026-12 | Spec-WAM: Efficient World-Action Models with Feedback-Grounded Speculative Inference | fresh6 | metadata |  |
| 4797 | 2612.29153 | 2026-12 | Growing in the Right Coordinates: Schur-Gated Function-Preserving Network Expansion | fresh6 | metadata |  |
| 4798 | 2612.29214 | 2026-12 | Logical Distillation of Transformer Encoders | distill | metadata |  |
| 4799 | 2612.29218 | 2026-12 | MisLocus: A single-cell imaging benchmark for protein mislocalization | fresh6 | metadata |  |
| 4800 | 2612.29242 | 2026-12 | Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models | fresh6 | metadata |  |
| 4801 | 2612.29249 | 2026-12 | Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving | fresh6 | metadata |  |
| 4802 | 2612.29283 | 2026-12 | Radiative Losses of Spinning Bodies at Fourth Post-Minkowskian Order | fresh6 | metadata |  |
| 4803 | 2612.29308 | 2026-12 | Comparing approaches to screening for cognitive impairment during sleep studies in the George B. Moody PhysioN | fresh6 | metadata |  |
| 4804 | 2612.29311 | 2026-12 | ReAdam: Reformulating Adam for Low-bit Quantization | quant,fresh6 | metadata |  |
| 4805 | 2612.29351 | 2026-12 | EgoCraft: A Recipe for Turning Human Experience into Robot Skills | fresh6 | metadata |  |
| 4806 | 2612.29397 | 2026-12 | EVidRL: Efficient Long-Video Reinforcement Learning through Cross-Stage Execution Orchestration | fresh6 | metadata |  |
| 4807 | 2612.29399 | 2026-12 | CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness | fresh6 | metadata |  |
| 4808 | 2612.29408 | 2026-12 | AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems? | fresh6 | metadata |  |
| 4809 | 2612.29410 | 2026-12 | Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation | fresh6 | metadata |  |
| 4810 | 2612.29421 | 2026-12 | Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding | fresh6 | metadata |  |
| 4811 | 2612.29429 | 2026-12 | Hybrid Analytic Differentiability for Physics Simulation | fresh6 | metadata |  |
| 4812 | 2612.29441 | 2026-12 | MEO-WM: Multi-view Efficiency-Oriented World Model for Better Zero-Shot Robotic Planning | fresh6 | metadata |  |
| 4813 | 2612.29446 | 2026-12 | What to Trust, What to Learn: A Grounded Learning Curriculum for Self-Evolving Large Multimodal Models | fresh6 | metadata |  |
| 4814 | 2612.29447 | 2026-12 | S$^2$-JEPA: Self-Sparsifying Representations in Joint-Embedding Predictive Architectures | fresh6 | metadata |  |
| 4815 | 2612.29452 | 2026-12 | Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning | fresh6 | metadata |  |
| 4816 | 2612.29462 | 2026-12 | When Earlier Updates Change Later Ones: Interactions Among Stored Targets in Test-Time Training | fresh6 | metadata |  |
| 4817 | 2612.29495 | 2026-12 | TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly | fresh6 | metadata |  |
| 4818 | 2612.29512 | 2026-12 | Jumpstarting the symbol bootstrap in planar $\mathcal{N}=4$ super Yang-Mills theory | fresh6 | metadata |  |
| 4819 | 2612.29520 | 2026-12 | Post-training World Models for Control | fresh6 | metadata |  |
| 4820 | 2612.29524 | 2026-12 | Kinematic signatures for fossil AGN outflows in the SDSS MaNGA sample | fresh6 | metadata |  |
| 4821 | 2612.29546 | 2026-12 | FlowState: Task-Specific Geometric State for Frugal Optical Flow | fresh6 | metadata |  |
| 4822 | 2612.29567 | 2026-12 | TriAD: A Tri-Mode Autoregressive-Diffusion Language Model | fresh6 | metadata |  |
| 4823 | 2612.29570 | 2026-12 | AVMS-Bench: A Dataset and Benchmark for Dispatching Autonomous EV Fleets as Mobile Storage under Lossy Telemet | fresh6 | metadata |  |
| 4824 | 2612.29577 | 2026-12 | Understanding Before Forecasting: Multi-City Urban Dynamics Prediction with Vision-Language Model | fresh6 | metadata |  |
| 4825 | 2612.29585 | 2026-12 | Measuring the Model, Not the Drive: How Well Do Open-Loop Metrics Predict Closed-Loop Driving Robustness under | fresh6 | metadata |  |
| 4826 | 2612.29590 | 2026-12 | SCHEMA: Hierarchical Reinforcement Learning for Scheduling Under Communication Contention | fresh6 | metadata |  |
| 4827 | 2612.29601 | 2026-12 | Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer | fresh6 | metadata |  |
| 4828 | 2612.29642 | 2026-12 | Data Efficient Image Synthesis For InfraRed Target Recognition via PCA Back-Projection | fresh6 | metadata |  |
| 4829 | 2612.29673 | 2026-12 | SuperFloat: A Parameter-Aware Numeric Format for Efficient Deep Learning Inference | fresh6 | metadata |  |
| 4830 | 2612.29682 | 2026-12 | Quantum Geometry of the Light Cone: Non-Perturbative Quantisation of the Gravitational Constraint Algebra | fresh6 | metadata |  |
| 4831 | 2612.29686 | 2026-12 | ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering | fresh6 | metadata |  |
| 4832 | 2612.29696 | 2026-12 | Statistical Properties of Self-Supervised Reconstruction: Analysis and Application to Ultrafast Ultrasound Ima | fresh6 | metadata |  |
| 4833 | 2612.29723 | 2026-12 | Measuring and Mitigating Chain-of-Thought Forgery | fresh6 | metadata |  |
| 4834 | 2612.29724 | 2026-12 | Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abste | fresh6 | metadata |  |
| 4835 | 2612.29735 | 2026-12 | Virtual life from first principles and recursive self-improvement: eight virtual organs as case studies | fresh6 | metadata |  |
| 4836 | 2612.29751 | 2026-12 | Turn or Move? Vision-Language Models Cannot Tell When the Camera Does Both | fresh6 | metadata |  |
| 4837 | 2612.29759 | 2026-12 | Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm | fresh6 | metadata |  |
| 4838 | 2612.29783 | 2026-12 | Cut Generation with Large Language Models and Formal Verification | fresh6 | metadata |  |
| 4839 | 2612.29789 | 2026-12 | DiPA-WM: Diffusion Policy Adaptation with Continual World Modeling | fresh6 | metadata |  |
| 4840 | 2612.29796 | 2026-12 | Ansight: Answer-Sensitive, Spatially Diverse Visual Token Pruning | fresh6 | metadata |  |
| 4841 | 2612.29811 | 2026-12 | Encrypted Top-p Sampling: An Output-Distribution Audit and a CKKS Threshold Sampler | fresh6 | metadata |  |
| 4842 | 2612.29817 | 2026-12 | Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning | fresh6 | metadata |  |
| 4843 | 2612.29823 | 2026-12 | Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment | fresh6 | metadata |  |
| 4844 | 2612.29876 | 2026-12 | Say What You Want, Skip What You Don't: Steering Generative Recommenders via Decoupled Reading and Descendant  | fresh6 | metadata |  |
| 4845 | 2612.29880 | 2026-12 | Quality Signal Is Already There: Training-Free Cross-Domain IQA by Amplifying latent Quality Direction in Froz | fresh6 | metadata |  |
| 4846 | 2612.29882 | 2026-12 | AnyVIA: A Universal Visible-Infrared Adapter for UAV Perception | fresh6 | metadata |  |
| 4847 | 2612.29886 | 2026-12 | GeoFirst: Learning World-Consistent Geometry for Robust Robot Manipulation | fresh6 | metadata |  |
| 4848 | 2612.29898 | 2026-12 | Fair-LoRA: A Unified LoRA Framework for Fairness-Aware Medical Vision-Language Model Fine-Tuning | fresh6 | metadata |  |
| 4849 | 2612.29927 | 2026-12 | Reliability Filters for Context-Free Z-Grammars and Z-Pushdown Automata | fresh6 | metadata |  |
| 4850 | 2612.29929 | 2026-12 | Learning Beyond the Endpoints: Benchmarking and Learning Transition-State-Informed Reaction Representations | fresh6 | metadata |  |
| 4851 | 2612.29934 | 2026-12 | AdaBAT: Scene-Adaptive Behavior-Aware Temporal-Visual Modeling for Generalizable Long-Term Viewport Prediction | fresh6 | metadata |  |
| 4852 | 2612.29955 | 2026-12 | Which Answers does Option Rotation fix? Reference-dependent Gains after Medical VLM Fine-tuning | fresh6 | metadata |  |
| 4853 | 2612.29957 | 2026-12 | Canvas-VLN: From Future Plans to Execution-Grounded Memories for Vision-Language Navigation | fresh6 | metadata |  |
| 4854 | 2612.29966 | 2026-12 | SafeDarwin: Anchored Evolution of Context-Conditioned Safety Memory for Vision-Language Models | fresh6 | metadata |  |
| 4855 | 2612.29968 | 2026-12 | Stop-Gradient Compound BSDEs for Path-Dependent Optimal Stopping: Interface Bias and Error Analysis | fresh6 | metadata |  |
| 4856 | 2612.29969 | 2026-12 | MuDS-SCA: Multiclass Decision Support for Satellite Conjunction Avoidance Using Explainability-Focused Machine | fresh6 | metadata |  |
| 4857 | 2612.29977 | 2026-12 | Masked Video-Action Prediction | fresh6 | metadata |  |
| 4858 | 2612.29982 | 2026-12 | Evaluating Situated Affordances in Egocentric Video | fresh6 | metadata |  |
| 4859 | 2612.29992 | 2026-12 | R3DBridge: Structured-Latent Bridge for 3D Restoration | fresh6 | metadata |  |
| 4860 | 2612.29998 | 2026-12 | Spectral Perturbation based Active Learning for Tiny Object Detection | fresh6 | metadata |  |
| 4861 | 2612.30000 | 2026-12 | Learning World Dynamics from Deblurring Discrepancy for Hand Trajectory Prediction | fresh6 | metadata |  |
| 4862 | 2612.30020 | 2026-12 | KNIT: Recovering the Passage That Top-k Truncation Cuts | fresh6 | metadata |  |
| 4863 | 2612.30038 | 2026-12 | I-CVA: Identity-Initialized Cross-View Adaptation for Compact Multimodal Models | fresh6 | metadata |  |
| 4864 | 2612.30045 | 2026-12 | TacFRS: Plug-in Flow Reversal for High-Frequency Tactile Revision of VLA Models | fresh6 | metadata |  |
| 4865 | 2612.30059 | 2026-12 | Unlearning Mimicry Attack: On the Limits of Black-Box Unlearning Verification | fresh6 | metadata |  |
| 4866 | 2612.30074 | 2026-12 | ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning | fresh6 | metadata |  |
| 4867 | 2612.30088 | 2026-12 | RAESep: Shaping Latent Representations for Language-Queried Target Sound Extraction | fresh6 | metadata |  |
| 4868 | 2612.30091 | 2026-12 | When Does Reranking Resolve Conflicts in Conversational Memory? | fresh6 | metadata |  |
| 4869 | 2612.30095 | 2026-12 | IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory | fresh6 | metadata |  |
| 4870 | 2612.30103 | 2026-12 | DriveDiffuse: Iterative Multi-Camera Diffusion Feedback for Structured Driving Scene Reconstruction | fresh6 | metadata |  |
| 4871 | 2612.30107 | 2026-12 | When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation | fresh6 | metadata |  |
| 4872 | 2612.30120 | 2026-12 | When Frozen Foundation Features Help Geometry: Learning Correspondence with No Extra Inference Cost | fresh6 | metadata |  |
| 4873 | 2612.30127 | 2026-12 | Twisted Bilayer Graphene Hot-Electron Dynamics Near the Magic Angle | fresh6 | metadata |  |
| 4874 | 2612.30137 | 2026-12 | Seeing the Channel Beyond Position: Attitude-Aware Large Multimodal Model-Assisted Channel Estimation for UAV  | fresh6 | metadata |  |
| 4875 | 2612.30186 | 2026-12 | Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts | fresh6 | metadata |  |
| 4876 | 2612.30212 | 2026-12 | UniHand2Rob: Contact-Guided Cross-Morphology Latent Space for Unified Hand-to-Robot Dexterous Manipulation | fresh6 | metadata |  |
| 4877 | 2612.30218 | 2026-12 | Etak: General Embodied Navigation with Evolving Associative Memory and Agentic Harness | fresh6 | metadata |  |
| 4878 | 2612.30221 | 2026-12 | FOCO: Test-Time Refinement for PDE Surrogates via Flow Corrector | fresh6 | metadata |  |
| 4879 | 2612.30223 | 2026-12 | LSM-VLM: Combining Long- and Short-Term Memory with a World Model for 3D Spatial Reasoning | fresh6 | metadata |  |
| 4880 | 2612.30224 | 2026-12 | Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software  | fresh6 | metadata |  |
| 4881 | 2612.30227 | 2026-12 | OSFAL: Orthogonal Cross-Spectral Feature Alignment and Layer-Localized Cross-View Learning for Any-Scenario Pe | fresh6 | metadata |  |
| 4882 | 2612.30232 | 2026-12 | TTT-360: Geometry-Guided Test-Time Training for Zero-Shot Panoramic Depth Estimation | fresh6 | metadata |  |
| 4883 | 2612.30235 | 2026-12 | A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a S | fresh6 | metadata |  |
| 4884 | 2612.30238 | 2026-12 | BBQ: Regularizing Binary Scalar Quantization via Batch Normalization | fresh6 | metadata |  |
| 4885 | 2612.30244 | 2026-12 | DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training | fresh6 | metadata |  |
| 4886 | 2612.30279 | 2026-12 | Vision-Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation | fresh6 | metadata |  |
| 4887 | 2612.30317 | 2026-12 | Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings | fresh6 | metadata |  |
| 4888 | 2612.30321 | 2026-12 | Solving 3D Brain MRI Tasks Out of the Box with a Frozen Multimodal Language Model | fresh6 | metadata |  |
| 4889 | 2612.30324 | 2026-12 | SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding | fresh6 | metadata |  |
| 4890 | 2612.30341 | 2026-12 | Uninterrupted Retrievals: Depleting Resources in Retrieval-Augmented Generation | fresh6 | metadata |  |
| 4891 | 2612.30350 | 2026-12 | FedTASC: Global VLM Calibration and Tail-Aware Sampling for One-Shot Federated Active Learning | fresh6 | metadata |  |
| 4892 | 2612.30355 | 2026-12 | Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging | fresh6 | metadata |  |
| 4893 | 2612.30357 | 2026-12 | LR-Bench: Diagnosing and Mitigating Left-Right Confusion in MLLMs for Human-Centric Spatial Understanding | fresh6 | metadata |  |
| 4894 | 2612.30358 | 2026-12 | Disentangling Photometric Rendering from Domain Shift in Wireless Capsule Endoscopy Lesion Detection | fresh6 | metadata |  |
| 4895 | 2612.30363 | 2026-12 | EAGLE: Scalable Privacy-Preserving Graph-based Anomaly Detection with Practical Cross-silo Partitioning | fresh6 | metadata |  |
| 4896 | 2612.30374 | 2026-12 | COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation | fresh6 | metadata |  |
| 4897 | 2612.30389 | 2026-12 | Profile, Adapt, Lock: Row-Sparse Fine-Tuning for Continual and Test-Time Adaptation | fresh6 | metadata |  |
| 4898 | 2612.30403 | 2026-12 | The Cost of Symmetry: Universality and Hardness for Permutation-Invariant Neural Networks | fresh6 | metadata |  |
| 4899 | 2612.30417 | 2026-12 | DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models | fresh6 | metadata |  |
| 4900 | 2612.30432 | 2026-12 | Machine learning interatomic potentials for electrochemistry: Merging GRACE with ACKS2 charge equilibration | fresh6 | metadata |  |
| 4901 | 2612.30433 | 2026-12 | VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding | fresh6 | metadata |  |
| 4902 | 2612.30435 | 2026-12 | Cross Encoders for Natural Logic: Data and Models | fresh6 | metadata |  |
| 4903 | 2612.30442 | 2026-12 | LOBRE: Transferable Limit Order Book Representations for Low-Data Regimes | fresh6 | metadata |  |
| 4904 | 2612.30452 | 2026-12 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel | fresh6 | metadata |  |
| 4905 | 2612.30465 | 2026-12 | Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation | fresh6 | metadata |  |
| 4906 | 2612.30471 | 2026-12 | A Fully Differentiable Lattice Boltzmann Method for Data-Driven Kinetic Modelling of Collisionless Plasmas | fresh6 | metadata |  |
| 4907 | 2612.30501 | 2026-12 | Breaking the First-Order Degeneracy between Type Ia Supernova Luminosity Evolution and Cosmic Distance-Duality | fresh6 | metadata |  |
| 4908 | 2612.30508 | 2026-12 | Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models | fresh6 | metadata |  |
| 4909 | 2612.30511 | 2026-12 | Causal Intervention Matters: The Pursuit of Invariant Cues in Single-Domain Generalized Deep Metric Learning | fresh6 | metadata |  |
| 4910 | 2612.30519 | 2026-12 | Quantum-Inspired Hyperparameter Optimization for Driver Monitoring Models | fresh6 | metadata |  |
| 4911 | 2612.30523 | 2026-12 | VideoAHE: Annotation-Free Harness Evolution for Multi-Task Video Understanding | fresh6 | metadata |  |
| 4912 | 2612.30539 | 2026-12 | Porting a Production CFD Code from Fortran to C++ Using a Self-Hosted LLM with Bitwise Validation | fresh6 | metadata |  |
| 4913 | 2612.30544 | 2026-12 | Continual Learning via Activation Modulation | fresh6 | metadata |  |
| 4914 | 2612.30546 | 2026-12 | InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning | fresh6 | metadata |  |
| 4915 | 2612.30580 | 2026-12 | ACTS: Controlling Evidence Acquisition Before Writing Questions for Search Agents | fresh6 | metadata |  |
| 4916 | 2612.30585 | 2026-12 | ASPECT: Agent-Specific Parameter-Efficient Core Tuning for Multi-Agent LLM Workflows | fresh6 | metadata |  |
| 4917 | 2612.30613 | 2026-12 | Learning a Shared Beam-Pair Subset with Beamforming Gain Guarantees | fresh6 | metadata |  |
| 4918 | 2612.30624 | 2026-12 | CrossTTT: Cross-Embodiment Adaptation via Task-Agnostic Test-Time Training | fresh6 | metadata |  |
| 4919 | 2612.30627 | 2026-12 | Fast continental scale ice sheet inversion via high-rank Laguerre-Gaussian point spread function Hessian appro | fresh6 | metadata |  |
| 4920 | 2612.30639 | 2026-12 | RPL: Training-Free Packet-Loss Resilience for Stateful Neural Video Codecs via Reference-State Isolation and C | fresh6 | metadata |  |
| 4921 | 2612.30650 | 2026-12 | Latency Controllable Speech Enhancement | fresh6 | metadata |  |
| 4922 | 2612.30668 | 2026-12 | Off-the-Shelf CLIP and DINOv2 Embeddings for Ocular Age and Gender Estimation | fresh6 | metadata |  |
| 4923 | 2612.30675 | 2026-12 | No Coding Advantage Implies no No-signaling Advantage | fresh6 | metadata |  |
| 4924 | 2612.30684 | 2026-12 | OmniRefill: Reclaiming Audio KV Budgets for Active Visual Refilling in Omni-Modal Videos | fresh6 | metadata |  |
| 4925 | 2612.30693 | 2026-12 | Learning Dynamics for Feedback-Aware Recursive Self-Improvement | fresh6 | metadata |  |
| 4926 | 2612.30702 | 2026-12 | Layer-wise Client Geometry for Personalized Federated Learning | fresh6 | metadata |  |
| 4927 | 2612.30722 | 2026-12 | Structure-revealing sample-assisted curve recovery | fresh6 | metadata |  |
| 4928 | 2612.30729 | 2026-12 | Map-Consistent $k$-Clustering | fresh6 | metadata |  |
| 4929 | 2612.30743 | 2026-12 | Full Parameter Extraction on Multilayer Transformers with Discrete Token-ID Inputs | fresh6 | metadata |  |
| 4930 | 2612.30745 | 2026-12 | SAGE: A Few-Shot Adaptive Model for Semantic-Geometric Scene Understanding | fresh6 | metadata |  |
| 4931 | 2612.30758 | 2026-12 | WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention | fresh6 | metadata |  |
| 4932 | 2612.30813 | 2026-12 | IterUI: Learning DOM-Grounded Local Visual Code Editing for UI-to-Code | fresh6 | metadata |  |
| 4933 | 2612.30818 | 2026-12 | Modeling Observed Spacecraft Glints with Localized Specular Patches | fresh6 | metadata |  |
| 4934 | 2612.30820 | 2026-12 | CorticAll: A Universal Intracortical Decoder For Communication BCIs | fresh6 | metadata |  |
| 4935 | 2612.30824 | 2026-12 | Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning | fresh6 | metadata |  |
| 4936 | 2612.30827 | 2026-12 | A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs | fresh6 | metadata |  |
| 4937 | 2612.30830 | 2026-12 | Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation | fresh6 | metadata |  |
| 4938 | 2612.30839 | 2026-12 | Non-Gaussianity from an upward step in a single-field inflationary potential and its imprint on primordial bla | fresh6 | metadata |  |
| 4939 | 2612.30848 | 2026-12 | Collective Dynamics of Packaging Systems: Foundations, Prediction, and Macroscopic Limits | fresh6 | metadata |  |
| 4940 | 2612.30851 | 2026-12 | TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions | fresh6 | metadata |  |
| 4941 | 2612.30852 | 2026-12 | ViSPaC: Visual Spatial Pose Codec for Camera-Controlled Video Generation | fresh6 | metadata |  |
| 4942 | 2612.30861 | 2026-12 | Latent-Space Action Optimization under Implicit Constraints for Robotic Manipulation | fresh6 | metadata |  |
| 4943 | 2612.30868 | 2026-12 | The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs | fresh6 | metadata |  |
| 4944 | 2612.30871 | 2026-12 | Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models | fresh6 | metadata |  |
| 4945 | 2612.30879 | 2026-12 | Machine-Checked Polynomial Formal Verification: Tighter Adder Bounds with AI-Written Lean Proofs | fresh6 | metadata |  |
| 4946 | 2612.30919 | 2026-12 | Modeling Halo-states and broad Feshbach resonances in ultracold dysprosium gases | fresh6 | metadata |  |
| 4947 | 2612.30921 | 2026-12 | Probing van der Waals interactions with halo state spectroscopy | fresh6 | metadata |  |
| 4948 | 2612.30940 | 2026-12 | Simple Baselines for Action Recognition Under Visual Detail Loss: Training, Capacity, and Fusion | fresh6 | metadata |  |
| 4949 | 2612.30946 | 2026-12 | CoTWatch: Activation Oracles as Chain-of-Thought Monitors | fresh6 | metadata |  |
| 4950 | 2612.30969 | 2026-12 | hudini: Recovering da Vinci Xi System State from the Heads-Up Display in Surgical Video | fresh6 | metadata |  |
| 4951 | 2612.30986 | 2026-12 | Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents | fresh6 | metadata |  |
| 4952 | 2612.31022 | 2026-12 | Underwater Uncertainty: A Multi-Annotator Image Dataset for Benthic Habitat Classification | fresh6 | metadata |  |
| 4953 | 2612.31033 | 2026-12 | The Cost of Equivalent Exchange Law: Complex, Hypercomplex and Dirac-Hestenes Spinors on Adaptive Multiwavelet | fresh6 | metadata |  |
| 4954 | 2612.31036 | 2026-12 | Benchmarking and improving decoder confidence for quantum LDPC codes | fresh6 | metadata |  |
| 4955 | 2612.31084 | 2026-12 | One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes | fresh6 | metadata |  |
| 4956 | 2612.31105 | 2026-12 | Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving | fresh6 | metadata |  |
| 4957 | 2612.31111 | 2026-12 | Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding | fresh6 | metadata |  |
| 4958 | 2612.31118 | 2026-12 | Content or Position? How Task Sharing Changes State Tracking Inside Language Models | fresh6 | metadata |  |
| 4959 | 2612.31139 | 2026-12 | PolyClone: Probe-Anchored Multi-Domain Model Extraction | fresh6 | metadata |  |
| 4960 | 2612.31175 | 2026-12 | Converging Evidence for AI's Role in Reshaping Empirical Research Practices | fresh6 | metadata |  |
| 4961 | 2612.31221 | 2026-12 | jina-embeddings-v5.1-omni: Improving Embeddings Across Tasks and Modalities | fresh6 | metadata |  |
| 4962 | 2612.31264 | 2026-12 | Whose Motion Is It? Learning Motion-Source Attribution in Vision-Language Models | fresh6 | metadata |  |
| 4963 | 2612.31275 | 2026-12 | QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding | fresh6 | metadata |  |
| 4964 | 2612.31306 | 2026-12 | IWCAE: Importance-Weighted Conditional Autoencoders for Domain-Adaptive Generative Modeling | fresh6 | metadata |  |
| 4965 | 2612.31345 | 2026-12 | AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning | fresh6 | metadata |  |
