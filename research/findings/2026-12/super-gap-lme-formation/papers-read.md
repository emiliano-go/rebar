# Papers read or targeted

Scan date 2026-12-20. This session is a formation/synthesis pass, so "scanned"
means metadata-level across the sibling December scans (super-memory 591,
super-transformers 983, super-decode 1,917, breakthrough-lme 100+, novel-*
155, qa-retrieval-composition, memory-organs, cross-domain, reasoning-thinking,
agents-planning, eval-continual, small-models-heads, inference-speed, tool-
calling) - well over 3,500 records - plus new web queries in this session.
"Targeted" means the abstract/results/excerpts were read for this theme.

How: D = full-text digest or deep notes in a sibling scan; A = abstract-level in
a sibling scan; N = new in this session (web search result, read at excerpt
level).

## Answer formation, aggregation, composition

| ID | Date | Title | How | Why here |
|---|---|---|---|---|
| 2610.09348 | 2026-10-07 | Relevance Is Not Sufficiency: What Actually Closes the Evidence Gap in Long-Term Memory QA (BFR) | D | requirement decomposition + completion; LME-S judged 72.4 -> 82.2 |
| 2611.17068 | 2026-11-12 | Discovering Effective Agent Memory Designs through Program Evolution (MAPE) | D | query-intent composition transplant; +12 at 35% cost |
| 2610.27700 | 2026-10-20 | Memory as Code: Declarative Retrieval over Codified Long-Term Memory | A | queries as retrieval programs; +15.91% judge |
| 2610.07622 | 2026-10-06 | DBRAG: Multi-Table RAG for Complex Database Queries | A | retrieve tables then execute a program |
| 2603.24004 | 2026-03-25 | Thinking with Tables: Neuro-Symbolic Tabular Reasoning (TWT) | A | program-aided exact operations, +10 |
| 2610.41521 | 2026-10 | KITE: plan over a governed topic index | A | retrieval compiled to a plan with conditions |
| 2611.10683 | 2026-11 | TransMem: Transition-Aware Retrieval | A | transition records as the retrievable unit |
| 2604.27695 | 2026-04 | EviMem: iterative evidence-gap retrieval | A | temporal 58.8 -> 81.6 single-pass to iterative |
| 2609.32049 | 2026-09 | EngramRAG: usage-weighted topology | A | temporal +6.23, multi-session +5.78 Recall@5 |
| 2610.02472 | 2026-10 | APDMem: key-fact layer plus drill-down | A | most questions answer from a high-level layer |
| 2610.09193 | 2026-10 | Bookkeeping, Composition, or Unreachable Gold? | A | answer errors split into bookkeeping vs composition |
| 2607.16716 | 2026-11-30 | RECON: Benchmarking Agent Memory for Compositional Reasoning | A | composition after invalidation; best non-oracle 22.4% |
| 2602.16313 | 2026-02-18 | MemoryArena: Interdependent Multi-Session Agentic Tasks | A | agents saturating LoCoMo fail when memory must guide actions |
| 2601.03543 | 2026-01-07 | EvolMem: Cognitive-Driven Benchmark for Multi-Session Dialogue Memory | A | no LLM wins every memory dimension |
| 2605.23067 | 2026-05 | What Training Data Teaches RL Memory Agents | A | per-type differences exceed aggregate differences |
| 2512.20092 | 2025-12-23 | Memory-T1: RL for Temporal Reasoning in Multi-session Agents | A | temporal rewards for grounding consistency |
| 2610.11268 | 2026-10 | TaReD: Tool-Aware Recursive Decomposition | A | recursive decomposition of long-horizon tasks |

## Selection, verification, self-consistency, test-time compute

| ID | Date | Title | How | Why here |
|---|---|---|---|---|
| 2608.25937 | 2026-08 | frequency + judge selection over replayed candidate pools | A | 63.82 -> 70.82-70.95 when the answer is in the pool |
| 2606.05054 | 2026-06-03 | Boosting Self-Consistency with Ranking (RISC) | A | LambdaRank over frequency/centrality/trace beats voting |
| 2605.08070 | 2026-05-08 | VecCISC: Confidence-Informed Self-Consistency with Trace Clustering | A | 47% fewer tokens at equal accuracy |
| 2609.29828 | 2026-09 | ChunkRank | A | no content ranker reliably beats first non-empty answer |
| 2608.11922 | 2026-08 | LODESTAR: lowest-entropy selection | A | entropy selection inverts under misleading evidence |
| 2610.13821 | 2026-10 | calibrated answer-vs-abstain selection | A | coverage 20.2 -> 30.9, error 23.0 -> 14.5 on TriviaQA; fails on NQ-Open |
| 2611.06606 | 2026-11 | Verifier-Guided Self-Consistency with Imperfect Generators and Verifiers | A | verifier imperfection prices the second vote |
| 2610.23255 | 2026-10-16 | Sample, Mix, or Verify? Allocating Test-Time Compute under Imperfect Verifiers (SPLIT) | A | every fixed allocation rule loses >= 2.5 points somewhere |
| 2611.11201 | 2026-11 | majority voting can flip correct greedy answers | A | voting is not monotone in correctness |
| 2604.26940 | 2026-04 | SLM top-k selection matches 8-path self-consistency | A | selection beats generation at this scale |
| 2610.34375 | 2026-10 | best-of-N can get worse with more budget | A | verifier noise dominates at large N |
| 2605.29800 | 2026-05 | nine judges are worth ~2 independent votes | A | judge correlation |
| 2609.35677 | 2026-09 | imperfect verifiers let reward rise while correctness falls | A | verifier is the ceiling |

## Preference, rubric, absence, answer acts

| ID | Date | Title | How | Why here |
|---|---|---|---|---|
| 2605.31545 | 2026-05-29 | Preference-Aware Rubric Learning for Personalized Evaluation (PARL) | A | induce rubrics from history, validate against user responses |
| 2604.17886 | 2026-04-20 | Latent Preference Modeling for Multi-Session Personalized Tool Calling (PRefine) | A | preference memory is a revised hypothesis, not an archive |
| 2610.29491 | 2026-10-21 | RubricOpt: Self-Revision of Semantic Rubrics | A | policy edits its rubric; mixed gains |
| 2604.13029 | 2026-04-14 | Visual Preference Optimization with Rubric Rewards (rDPO) | A | instance-specific rubric checklists |
| 2611.25588 | 2026-11-19 | Rubric Semantics or Numerical Priors? Scale-Direction Bias in LLM Judges | A | floor normalization reorders judges |
| 2601.08654 | 2026-01-13 | From Rubrics to Reliable Scores (Rulers) | A | lock rubric, execute grounded judgments, calibrate |
| 2611.25855 | 2026-11 | HabitusMem: belief memory over evolving preferences | A | preference state with revisions |
| 2603.23231 | 2026-03 | PERMA | A | preference evaluation (fetched, not read) |
| 2611.15729 | 2026-11 | DISCERN: answer/update/clarify/abstain with gates | A | the four answer acts |

## Programs, execution, constrained decoding

| ID | Date | Title | How | Why here |
|---|---|---|---|---|
| 2605.12975 | 2026-05 | Retrieval is Cheap, Show Me the Code: Executable Multi-Hop Reasoning for RAG | N | executable multi-hop reasoning; the program is the evidence plan |
| 2610.16635 | 2026-10 | ACED: Reference-Anchored Aggregation of Natural-Language and Executable Evidence | N | aggregation of NL and executable evidence for math reasoning |
| zenodo 23715242 | 2026-12 | Form Rescued Is Not Content Gained: What Constrained Decoding Does to Accuracy | N | constrained decoding fixes form more than content |
| 2610.28671 | 2026-10-17 | Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation | A | CPU decode path |
| 2610.40444 | 2026-10-29 | Prefix Executability | A | process metric for executable plans |
| 2609.26911 | 2026-09-22 | TwinCheck | A | execution-boundary repair |
| 2608.18171 | 2026-08-17 | Looped Language Models Improve Compositional Tool Calling | A | loops + composition |

## Test-time adaptation (surveyed for transfer)

| ID | Date | Title | How | Why here |
|---|---|---|---|---|
| 2610.00722 | 2026-10 | JEPA-TTT: Persistent Test-Time Training of Latent World Models | A | TTT as memory of dynamics |
| 2610.12002 | 2026-10 | Agentic-TTT: Training test-time policy for test-time training | A | policy learns how to adapt |
| 2609.35738 | 2026-09 | Harness Learning Enables Generalizable Test-Time Adaptation | A | harness-level adaptation |
| 2609.35109 | 2026-09 | Using Context Is Not Enough: TTT for Personalized Reward Modeling | A | personalization by adaptation |
| 2601.11443 | 2026-01-16 | Predict the Retrieval! Test-Time Adaptation for RAG (TTARAG) | A | adapt by predicting retrieved content |
| 2604.21360 | 2026-04-23 | Prototype-Based Test-Time Adaptation of VLMs | A | backprop-free prototype TTA |
| 2609.27688 | 2026-09-23 | Q-REACT: TTA with Query-Dependent Residuals | A | reusable query-side transform |
| 2612.29065 | 2026-12-17 | Stability of deep test-time-training memories: divergence and silent collapse | A | stability is the TTT failure mode |

## How this was used

The cross-paper conclusion that matters here: program/executable-evidence work
(Memory as Code, DBRAG, TWT, 2605.12975, ACED) reports gains from *exact
operations over structured evidence*, while memory-QA work (BFR, MAPE, EviMem,
KITE) reports gains from *getting the right evidence into a plan*. Neither
closes the gap measured here, which is between a manufactured value and its
selection: the pool exists, the ranker does not. Constrained decoding is
explicitly a form lever (zenodo 23715242) and is not counted as content gain.
