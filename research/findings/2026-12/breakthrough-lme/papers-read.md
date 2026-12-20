# Papers read (2026-12-20 scan)

Scope: arXiv submissions from the last twelve months (2025-12-20 to 2026-12-20)
plus a few non-arXiv system reports cited by finding 12.

Depth: **F** = full text read (abstract, method, results); **S** = skimmed
(abstract and headline results). Dates are arXiv submission dates where the
listing showed them, otherwise the month encoded in the arXiv id.

| arXiv | Title | Date | Depth | One-line takeaway |
|---|---|---|---|---|
| 2612.21999 | A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair (DGMA) | 14 Dec 2026 | F | Agreement between decorrelated readings stratifies error 14.5% vs 70.9%; repair on disagreement gives LoCoMo 72.6 -> 80.3 and LME +5.8, while label-free store edits lose 3.5-3.9. |
| 2611.11299 | EASE-KV: Diagnosing the Gap Between Memory Availability and Effective Use | 8 Nov 2026 | F | Causal encoding +25.0 over block-diagonal; allocation alone 31.2 -> 38.4 on LME; binary reward contrasts only 53.0% of groups. |
| 2611.32088 | From Memory Access to Evidence Sufficiency (MemPath, BiDE-Mem) | 24 Nov 2026 | F | Relevance is item-level, answering is set-level; 93.68% retrieval coverage still 85.26 accuracy; LME 91.80. |
| 2610.09348 | Relevance Is Not Sufficiency: What Actually Closes the Evidence Gap in Long-Term Memory QA (BFR) | 7 Oct 2026 | F | Requirement decomposition + budgeted completion; LME-S judged 72.4 -> 82.2, Turn Hit 91.4. |
| 2611.17068 | Discovering Effective Agent Memory Designs through Program Evolution (MAPE) | 12 Nov 2026 | F | Whole-program evolution finds raw-evidence retention and query-intent composition; +12 at 35% cost; composition transplant helps 5 systems. |
| 2612.28115 | Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox | 17 Dec 2026 | S | Superseded values keep support and outrank replacements; 46% served stale, 2/37 correct with all revisions stored. |
| 2612.23512 | MemForage: Learning to Forage in Structured Memory via RL | 15 Dec 2026 | S | Adaptive multi-turn foraging with abstention, redundancy and consolidation rewards; 7B SOTA on LoCoMo, transfers to LME. |
| 2512.20092 | Memory-T1: RL for Temporal Reasoning in Multi-session Agents | 23 Dec 2025 | S | Time-aware memory selection with answer, evidence-grounding and temporal-consistency rewards; 7B 67.0 on Time-Dialog. |
| 2607.16716 | RECON: Benchmarking Agent Memory for Compositional Reasoning over Long Contexts | 30 Nov 2026 | S | Composition after invalidation; strongest non-oracle system 22.4% accuracy. |
| 2602.16313 | MemoryArena: Benchmarking Agent Memory in Interdependent Multi-Session Agentic Tasks | 18 Feb 2026 | S | Agents near-saturated on LoCoMo fail when memory must guide later actions. |
| 2601.03543 | EvolMem: A Cognitive-Driven Benchmark for Multi-Session Dialogue Memory | 7 Jan 2026 | S | No LLM wins every memory dimension; agent memory mechanisms do not necessarily help. |
| 2605.23067 | What Training Data Teaches RL Memory Agents: Curriculum Effects | 21 May 2026 | S | Mixed curriculum best overall F1; per-type differences exceed aggregate differences. |
| 2611.10238 | CoRA-Bench: Evaluating Evidence Preservation by Context Selectors Under Token Budgets | 6 Nov 2026 | S | Dense retrieval 0.993 answer-bearing-turn recall on LME at 64K, yet method rankings differ between evidence recall and answer accuracy. |
| 2601.11024 | PruneRAG: Confidence-Guided Query Decomposition Trees | 16 Jan 2026 | S | Defines Evidence Forgetting Rate: golden evidence retrieved but not used. |
| 2602.01672 | DeepControl: Adaptive Information Control for Search-Augmented Reasoning | 2 Feb 2026 | S | Controls retrieval extent and resolution by marginal information utility; +9.4 / +8.6 over Search-R1. |
| 2611.03930 | What Is This Memory Useful For? Task-Conditioned Utility | 2 Nov 2026 | S | Raw memory beats task-blind summaries at fixed context; utility must be measured per task. |
| 2611.33687 | Read Before You Use: Improving Visual Memory Utilization in VLMs (MemRU) | 25 Nov 2026 | S | Splits evidence reading (SFT) from downstream use (GRPO); 8B generalizes to unseen memory systems and beats 32B. |
| 2605.26872 | When the Strongest Teacher Is Not the Best Teacher: Student-Centric Answer Selection (SCAS) | 26 May 2026 | S | Strongest teacher is not best supervision; forward-only proxy of student learning cost selects better answers across 30 teachers, 6 students. |
| 2605.07139 | Structural Rationale Distillation via Reasoning Space Compression (D-RPC) | 8 May 2026 | S | A compact bank of reusable reasoning paths makes teacher rationales consistent; PAC-Bayes bank-size trade-off. |
| 2611.38396 | LLM Rationale Distillation for Spacecraft Mechanism Health Monitoring | 28 Nov 2026 | S | Teacher zero-shot score did not predict student (rho -0.07); usable-rationale count did (rho 0.92); label-only control beat the best student. |
| 2604.07798 | Lightweight LLM Agent Memory with Small Language Models (LightMem) | 9 Apr 2026 | S | SLM-driven memory with offline consolidation; +2.5 F1 over A-MEM on LoCoMo at low latency. |
| 2611.30230 | Composing Independently Distilled Memory and Retrieval Policies | 23 Nov 2026 | S | Independently distilled 3B writer/retriever compose to 73.1% LME vs 36.2% for RL specialists. |
| 2611.20759 | Instant Weight-Space Consolidation for Long-Term Memory (CLAM) | 16 Nov 2026 | S | Recurrent hypernetwork compiles sessions into a low-rank adapter with no gradients; 2-7B, +1-45 over agentic baselines, +12-15 when the episodic buffer misses. |
| 2604.21360 | Prototype-Based Test-Time Adaptation of Vision-Language Models (PTA) | 23 Apr 2026 | S | Backpropagation-free prototype TTA: CLIP 65.64 -> 69.38 at 92% inference speed. |
| 2609.27688 | Test-Time Adaptation with Query-Dependent Residuals for Visual Document Retrieval (Q-REACT) | 23 Sep 2026 | S | Turns limited reranker feedback into a reusable query-side low-rank transform with frozen encoders and index. |
| 2601.11443 | Predict the Retrieval! Test-Time Adaptation for RAG (TTARAG) | 16 Jan 2026 | S | Adapts the LM at inference by learning to predict retrieved content in a new domain. |
| 2610.13821 | Can Language Models Learn When to Abstain? Policy Learning and Calibrated Answer Selection | 9 Oct 2026 | S | Learned selector raises TriviaQA coverage 20.2 -> 30.9 and lowers pooled error 23.0 -> 14.5; NQ still below always-abstain. |
| 2608.25937 | Candidate Supply and Answer Selection Shape the Value of LLM Judging | 26 Aug 2026 | S | Judge reliability varies with task, generator and answer rarity; frequency + judge 63.82 -> 70.82-70.95. |
| 2606.05054 | Boosting Self-Consistency with Ranking (RISC) | 3 Jun 2026 | S | Lightweight LambdaRank over frequency, semantic centrality and trace consistency beats majority voting at equal budget. |
| 2605.08070 | VecCISC: Confidence-Informed Self-Consistency with Trace Clustering | 8 May 2026 | S | Cluster semantically equivalent traces before critic calls; 47% fewer tokens at equal or better accuracy. |
| 2609.29828 | ChunkRank: Model-Aware Chunking and Abstention-Aware Answer Selection | 24 Sep 2026 | S | Negative result: no content ranker reliably beats the first non-empty answer; reader abstention, not ranking, is the problem. |
| 2608.11922 | LODESTAR: Robust Entropy-Based Answer Selection in RAG | 12 Aug 2026 | S | Lowest-entropy selection lifts F1 .4769 -> .5148 but fails on misleading passages; a learned prompt polarizer reaches .5339 and cuts misleading reads 30.3 -> 26.0. |
| 2606.15972 | Formalize Once, Edit the Rest: Lean-Based Answer Selection | 14 Jun 2026 | S | Formalize one base candidate and edit the rest; ~5x fewer autoformalizer calls at K=8. |
| 2606.13685 | The Coin Flip Judge? Reliability and Bias in LLM-as-a-Judge Evaluation | 23 Apr 2026 | S | Pairwise flips 13.6% on average, 28% of questions above 20%; cross-judge agreement 76% (kappa .51); 11 trials needed for a 95% majority verdict. |
| 2611.25588 | Rubric Semantics or Numerical Priors? Scale-Direction Bias in LLM Judges | 19 Nov 2026 | S | 35 judge-benchmark cells, 34 with positive reversal deficit; floor normalization reorders judges; bidirectional anchor averaging. |
| 2611.16300 | SAGE-QA: Semantic-Aware, Grounded Evaluation for Closed-Context QA | 12 Nov 2026 | S | EM failure can be a valid paraphrase; adds semantic equivalence and passage re-validation tiers; fine-tuned open-weight reaches 94.24 EM. |
| 2608.24258 | Beyond Accuracy: A Dual-Judge Evaluation Protocol for VLMs | 25 Aug 2026 | S | Quality judge vs binary equivalence judge correlate .644; asymmetric Type-II disagreement hits 8.0% of evaluations. |
| 2606.02640 | D-Judge: Disrupting Multi-Turn Jailbreaks using Semantics-Preserving Output Rewriting | 31 May 2026 | S | Semantics-preserving rewrites change judge scores enough to derail an attack loop: judges do not track meaning. |
| 2605.26156 | Turning Bias into Bugs: Bandit-Guided Style Manipulation Attacks on LLM Judges (BITE) | 24 May 2026 | S | Semantics-preserving style edits raise judge scores 1-2 points on a 9-point scale, attack success >65%. |
| 2606.16541 | The Faithfulness Gap: Certifying Semantic Equivalence Between NL and Formal Statements (BPF) | 15 Jun 2026 | S | Bidirectional provability fingerprints detect 89.6% of drifted formalizations vs 63.3% for an LLM judge. |
| 2601.08654 | From Rubrics to Reliable Scores: Evidence-Grounded Text Evaluation with LLM Judges (Rulers) | 13 Jan 2026 | S | Lock the rubric, execute with evidence-grounded judgments, calibrate to human score boundaries. |
| 2608.30258 | Stratified Consistency Distillation for Natural Language Formalization | 31 Aug 2026 | S | Cluster teacher samples by semantic equivalence, then majority / judge / unify by entropy before distilling. |
| 2604.17886 | Latent Preference Modeling for Multi-Session Personalized Tool Calling (PRefine) | 20 Apr 2026 | S | Preference memory must abstract behaviour into a hypothesis revised by generate-verify-refine, not archive turns. |
| 2605.31545 | Preference-Aware Rubric Learning for Personalized Evaluation (PARL) | 29 May 2026 | S | Induce preference rubrics from raw history and validate them against the user's own responses. |
| 2610.29491 | RubricOpt: Self-Revision of Semantic Rubrics for Preference Optimization | 21 Oct 2026 | S | The policy edits its own rubric during DPO; rubric removed at evaluation; mixed incremental gains. |
| 2604.13029 | Visual Preference Optimization with Rubric Rewards (rDPO) | 14 Apr 2026 | S | Instance-specific rubric checklists; rubric filtering 82.69 vs 75.82 for outcome filtering. |
| 2602.13576 | Rubrics as an Attack Surface: Stealthy Preference Drift in LLM Judges (RIPD) | 14 Feb 2026 | S | Benchmark-validated rubric edits shift judge preference and drop target accuracy up to 9.5% / 27.9%. |
| 2610.27700 | Memory as Code: Declarative Retrieval over Codified Long-Term Memory | 20 Oct 2026 | S | Memory as executable layers and queries as retrieval programs; up to +15.91% judge accuracy at lower tokens. |
| 2607.20507 | CacheSpec: Finding the Sweet Spot for Small Models in LLMs | 3 Jul 2026 | S | Small models are best at structured auxiliary work: variable extraction and speculative drafting, 3.1x latency. |
| 2610.07622 | DBRAG: Multi-Table RAG for Complex Database Queries | 6 Oct 2026 | S | Retrieve tables, enrich with query-relevant rows, then execute a program over full contents. |
| 2603.24004 | Thinking with Tables: Neuro-Symbolic Tabular Reasoning (TWT) | 25 Mar 2026 | S | Program-aided code reasoning over tables; +10% average accuracy. |
| 2611.02810 | TRIO: Task Refinement with Individual Optimization for RAG | 2 Nov 2026 | S | Query expansion, sufficiency judge and answer agent each optimized against their own reward. |
| 2602.03315 | Memora: A Harmonic Memory Representation Balancing Abstraction and Specificity | 3 Feb 2026 | S | Abstractions index concrete values and cue anchors widen access; SOTA on LoCoMo and LME. |
| 2606.29778 | Mandol: An Agglomerative Agent Memory System for Long-Term Conversations | 29 Jun 2026 | S | Basic and abstract layers as traceable semantic graphs; best overall among compared systems, 5.4x retrieval speedup. |
| 2611.22102 | EvoDisco: Strategy Discovery for Evolving Agent Memory | 17 Nov 2026 | S | A policy chooses among Abstract, Refine, Bridge and Reframe operators; ALFWorld +8.8 online. |
| 2612.28614 | Substrate Before Synthesis: Facts, Abstractions, Perspectives and Goals as Provenance-Typed Memory | 17 Dec 2026 | S | Verbatim facts with provenance as the baseline; changing only the judge shifts accuracy 2.0-8.4 points. |
| 2612.25039 | Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit | 15 Dec 2026 | S | Leaderboard rows cannot stand in for an audit; one system's rows ran no compaction and no host ingest path. |
| 2612.24831 | Forgetting Is Affordable When Information Is Recoverable (SpillKV) | 15 Dec 2026 | S | Four-tier KV memory with host-text mirror; 35B-A3B LME 20.5 -> 45.3 at KV <= 768. |
| 2612.23871 | Which Evicted Tokens Should a Constant-Memory Model Keep? (Tally) | 15 Dec 2026 | S | Heavy-hitter guarantee for evicted KV; +7.5 LME over SnapKV on Llama-3.1-8B. |
| 2611.06049 | Reglos: A Self-Evolving Personal Memory Agent | 4 Nov 2026 | S | Harness patches screened against benchmark gaming; 84.0 LME-S with Qwen3.8-27B, 87.2 with GPT-5.6 Luna. |
| 2611.12068 | MIRIX-2.0: Multi-Agent Memory System | 9 Nov 2026 | S | Six typed memory agents and a provenance hypergraph; 91.4 LoCoMo, 72.6 LME-S. |
| 2611.11929 | Can LLM Agents Organize Their Own Memory? (SoMem) | 9 Nov 2026 | S | Agent-organized linked documents with evidence links; +2.66 / +3.10 / +2.00 on LoCoMo, BEAM, LME-S. |
| 2611.34576 | Procedure Inference as Memory: OKF-Structured Episodes | 25 Nov 2026 | S | Indexed episodic memory plus learned decision procedures; 90.5% fewer reader tokens than full history on PersonaMem-v2. |
| 2612.20681 | SSGM: A Framework and Evaluation Protocol for Governed Memory | 13 Dec 2026 | S | Gated writes, scoped reads, contradiction quarantine, ledger repair; 0% risky-write acceptance with 99.63-100% benign acceptance. |
| 2612.14093 | Living, Governed Agent Memory in PostgreSQL | 8 Dec 2026 | S | Continuous-time signals, concept overlays, UPDATE-only tombstoning; 100% -> 28.6% cliff when hard filtering destroys history. |
| 2611.20927 | LEDGER: Auditable Agent Memory Under Change | 16 Nov 2026 | S | Rules decide which value is current and what to delete; LME 74.8 matches full replay with 1% of context. |
| 2605.26252 | Is Agent Memory a Database? Governed Evolving Memory | 25 May 2026 | S | Formalizes memory correctness as a property of the state trajectory, not records. |
| 2602.06052 | A Survey of Agent Memory in the Second Half | 14 Jan 2026 | S | Three-axis survey: substrate, cognitive mechanism, subject; memory operations become a trainable policy. |
| 2612.24033 | Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry | 15 Dec 2026 | S | With systematic verifier errors, confusion-matrix statistics are insufficient; gradient geometry improves prediction. |
| 2612.10167 | What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking | 7 Dec 2026 | S | Models matched in accuracy can collapse in 0% vs 100% of runs under the same biased verifier; susceptibility is hidden from static accuracy. |
| 2611.13218 | Wrong the Same Way: Cross-Prompt Sharing Both Suppresses and Amplifies Reward Hacking in RLVR | 9 Nov 2026 | S | Two patches removing equally many errors can differ by up to 38 points of true accuracy depending on how errors are shared across prompts. |
| 2610.23255 | Sample, Mix, or Verify? Allocating Test-Time Compute under Imperfect Verifiers (SPLIT) | 16 Oct 2026 | S | Exact submit-correct formula; within 0.02-0.8 points of hindsight-best allocation; every fixed rule loses >= 2.5 points somewhere; more judges can lower precision. |
| 2609.04875 | Forgetting Without Restarting: Execution-State Unlearning for Stateful LLM Agents | 4 Sep 2026 | S | Memory deletion leaves leakage unchanged; instruction forgetting Leak@probes = 1.00; source redaction still acts on a revoked preference in 80% of episodes; selective replay = full reset at up to 9x fewer tokens. |
| 2612.21492 | Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory | 14 Dec 2026 | S | Deletion as a minimum hitting set over derivation routes; greedy rank deletion destroys a protected record on ~1 in 4 requests; native deletion leaves data in graph storage. |
| 2611.06806 | Measuring Risk, Not Harm: Detecting Psychological Harm Risk Factors in LLM Conversations | 4 Nov 2026 | S | Classifier-judge cascade: macro F1 0.79 with 97.1% fewer LLM-judge calls than direct judging. |
| 2610.07118 | AMBER: Training Long-Horizon Web Agents through Append-Only Memory | 5 Oct 2026 | S | Append-only memory beats overwrite memory by 4.09 points on WebArena Lite and +4.8 on tasks solved in five runs, because overwrite deletes facts and corrective feedback. |

Total: 76 papers, 5 read in full, 71 at abstract level, plus the system reports
in finding 12.
