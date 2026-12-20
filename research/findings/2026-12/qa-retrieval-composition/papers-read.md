# Papers read (2026-12-19 scan)

Depth: **F** = full text read (abstract, method, results, ablations);
**S** = skimmed (abstract/intro/results excerpt). All dates are arXiv submission
dates as shown on the listing.

| arXiv | Title | Date | Depth | One-line takeaway |
|---|---|---|---|---|
| 2612.28614 | Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory | 17 Dec 2026 | F | Verbatim facts + provenance beats synthesis; judge choice alone moves 2-8.4 points |
| 2612.10557 | Setting, Topic, Target, and Goal: Contextual Applicability for Preference Memory Retrieval | 7 Dec 2026 | F | Preference validity != applicability; scene-guided precision 60.24% but recall drops |
| 2612.05422 | GAPMem: Boundary-First Graph-Constrained Preference Memory Formation | 7 Dec 2026 | S | Exploratory 3-case CUPID study; scenario-aware F1 .8235 |
| 2611.40954 | Compare Before You Pack: Single-Pass Joint Evidence Selection (Vernier) | 30 Nov 2026 | F | Bidirectional set head + expected-utility knapsack; LME-M +2.76 at 50-57% fewer tokens |
| 2611.38395 | Verification Beats Voting, If the Verifier Is Stronger (ESV) | 28 Nov 2026 | F | Strong checker +8-15; self-check -3; structured form loses to free-form |
| 2611.30230 | Composing Independently Distilled Memory and Retrieval Policies | 23 Nov 2026 | F | Independently distilled 3B writer/retriever compose to 73.1% LME vs 36.2% for RL specialists |
| 2611.25705 | STARK: Personalized Agents That Truly Learn and Remember | 20 Nov 2026 | S | Dual episodic/insight graph; +1.48 LME IE, +0.93 LoCoMo |
| 2611.25588 | Rubric Semantics or Numerical Priors? Scale-Direction Bias in LLM Judges | 19 Nov 2026 | F | 34/35 judge-benchmark cells show reversal deficits; raw agreement misranks judges |
| 2611.22179 | RAG in a Trenchcoat: When Minimal Memory Is Enough | 17 Nov 2026 | F | Minimal hybrid RAG matches SOTA; standing-rules block lifts rule use 52.6 -> 94.7 |
| 2611.19199 | What Moves a LoCoMo Score? Memory Context, Answer Prompts and Judges | 14 Nov 2026 | F | Judge spread 7.2 points, prompt 4.6-9.3; per-message dates +17.6 temporal on one conv |
| 2611.15538 | Faithful in Steps: Query Decomposition for Citation in RAG (QDRAG) | 11 Nov 2026 | F | Train the decomposition sub-skill, not the end task: 2h vs 28h and better OOD |
| 2611.10170 | Where Did the Evidence Go? Proof-Set Loss in Long-Term Conversational Memory (EviCover) | 6 Nov 2026 | F | Requirement discovery raises recall, selection still loses 22/108 complete sets; evidence gain != answer gain |
| 2611.03930 | What Is This Memory Useful For? Task-Conditioned Utility | 2 Nov 2026 | F | Summaries/structured records gain less than raw at fixed context |
| 2611.00491 | VoirDire: Counterfactual Calibration for Judge Aggregation | 31 Oct 2026 | F | Paired interventions beat observational judge agreement: +5.3 pp |
| 2610.30755 | Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought | 22 Oct 2026 | F | Raw-RAG first in 6/7 settings; fact extraction -19.6; coverage dominates utilization |
| 2610.26401 | One Fact, Many Places: Redundant Evidence Breaks Single-Gold Evaluation | 19 Oct 2026 | F | 19.5% strict copies; recall underestimated 13-24 points; 11% pairwise orderings reverse |
| 2610.23313 | From Memory Hits to Answerable Evidence: Query-Conditioned Memory Compilation | 16 Oct 2026 | F | 27% of budget eaten by duplicate sources; scheduling +28.93 recall; claim bundles +23.5 judge |
| 2610.13821 | Can Language Models Learn When to Abstain? | 9 Oct 2026 | F | Selector 20.2 -> 30.9 coverage at 23.0 -> 14.5 error on TriviaQA, but below always-abstain on NQ |
| 2610.13277 | Beyond the Final Embedding: Retrieving Memories from Token-Level Evidence | 7 Nov 2026 | F | Token-state sparse matching: LME R@10 59.2 -> 95.9, downstream +4.8 |
| 2610.08814 | Route-Verify-Vote: Procedure-Conditioned Self-Consistency | 23 Sep 2026 | F | Set-level voting + margin-based sample allocation: 74.6 -> 77.3 |
| 2610.07570 | Unanimously Wrong: Certified Abstention from Medical LLM Consensus | 6 Oct 2026 | F | 13.4% unanimous votes wrong; process features 0.696 AUROC; 9.0% risk at 6/10 coverage |
| 2610.36991 | SpectRAG: Weighted Chunk Graphs for Token-Budgeted Context Selection | 10 Nov 2026 | F | Recall 91.8 vs 65.6 but EM 71.2 vs 70.5; broader retrieval hurts abstention |
| 2609.14875 | EviQE: Evidence Selection for LLM-Based Query Expansion | 14 Sep 2026 | F | Reformulators complement at doc level; select evidence then expand once |
| 2609.14245 | The Attribution-Compression Frontier in RAG | 13 Sep 2026 | F | Citation precision 0.86 vs summaries but 0.12 vs source spans |
| 2609.12002 | Can We Trust LLM Judges: Capability-Dependent Biases and Multi-Judge Ensemble | 10 Sep 2026 | F | Judge accuracy r>=.90, leniency toward capable examinees r>=.83; label-free WMV |
| 2609.09664 | PRAGMA: Personalized Guidance with Memory Alignment | 23 Sep 2026 | F | Oracle-Session 17 grounding vs Oracle-Summary 86; corrective queries near 0 alignment |
| 2609.07093 | Where to Look and What to Use: Retrieve-Localize-Generate (MemLoc) | 14 Sep 2026 | F | Multi-granularity routing + locator + ID cues: 56.60 -> 67.20 |
| 2608.30508 | UtilMem: Benchmarking Evidence Utilization in Long-Term Conversational Memory | 31 Aug 2026 | F | Compression-heavy systems collapse (Mem0 17.3 NR); high recall still fails utilization |
| 2608.30005 | Small Language Models as Judges for Rubric-Based RL | 30 Aug 2026 | F | Probe readout 0.835 vs generative 0.443; better RL reward at 10.7x less time |
| 2608.27925 | Entity-Memory Graph Retrieval Improves Evidence Coverage | 28 Aug 2026 | F | Recall +4.74 at every cutoff, F1 null everywhere |
| 2608.09393 | Temporal Misgrounding in Legal RAG (FiscalQA Pro) | 10 Aug 2026 | F | Static RAG 2.7% vs versioned 98.3%; 0% applicable-version retrieval |
| 2607.29104 | Reproducing LightMem: When Does Memory Construction Help Over Raw-Turn Retrieval? | 17 Oct 2026 | F | Retriever swap 58.1 -> 75.5; naive RAG generally higher at matched depth |
| 2606.00029 | TCAR-Gen: Temporal Graph Retrieval with Evidence Fusion | 15 Apr 2026 | S | Temporal graph + chain-of-trees on a crime-diary benchmark; Recall@5 0.3738 |
| 2602.04755 | When Silence Is Golden: Can LLMs Learn to Abstain in Temporal QA? | 4 Mar 2026 | F | Time-relevant sub-context > full context > KG; RL abstention, SFT overconfident |
| 2411.06254 | EviRerank: Adaptive Evidence Construction for Long-Document LLM Reranking | 14 Oct 2026 | F | Adaptive budget + summary cue each add ~0.5-1 nDCG |
| 2410.16708 | Atomic Fact Decomposition Helps Attributed QA (ARE) | 12 Sep 2025 | F | Atomic facts +23.9% Attr_r; clause structure needed for intent preservation |

Total: 36 papers read (33 full, 3 skimmed).
