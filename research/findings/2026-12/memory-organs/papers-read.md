# Papers read

Method: arXiv API search + web search, 2026-12-19. The pool contained 347 unique
records matching memory/agent queries; 131 were downloaded as PDFs and text
extracted. Tier A = read across multiple sections with numbers extracted. Tier B =
abstract plus at least one targeted section or table. Tier C = fetched and
screened by title/abstract, not used in a finding. Dates are from the arXiv
listing when fetched, otherwise the month encoded in the id (YYMM).

## Tier A - read in depth (21)

| id | title | why |
|---|---|---|
| 2612.04831 | LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory | the closest system to Rebar's design; CR-SH/CR-MH split, failure analysis |
| 2612.28614 | Substrate Before Synthesis (Proxiima) | typed provenance, equal-budget control, judge variance |
| 2612.25039 | Lossless Is Not a Benchmark Score | occurrence contract, storage audit, leaderboard caveats |
| 2611.40954 | Compare Before You Pack (VERNIER) | set-level selection, knapsack packing, zero-build indexing |
| 2611.20927 | LEDGER: Auditable Agent Memory Under Change | source trust, current-value rules, deletion compliance |
| 2611.10683 | TransMem: Transition-Aware Retrieval | preference transition records as retrieval units |
| 2610.36308 | When Retrieval Is Not Enough: Obsolete Facts | quantified harm of stale evidence |
| 2610.09193 | Bookkeeping, Composition, or Unreachable Gold? | last-write resolver audit of MemoryAgentBench CR |
| 2609.37474 | Authority Before Utility | non-compensatory admission, scale invariance, measured effect |
| 2609.36059 | Mnemon: Raw Records, Fast Judgments, Slow Thoughts | System 1/2 split, DPI argument, raw record store |
| 2609.03201 | MemoryLACE | lifecycle relations, evidence units, runtime |
| 2608.07429 | TEPA: Revoking Stale Memories | revocation; stale memory below no-memory |
| 2608.12428 | MindMemOS | entity-property-time memory OS, dreaming |
| 2608.12888 | ReFind: Agent-Controlled Search over Raw Chat Logs | structure-free retrieval result |
| 2607.27834 | MemTxn: Transaction Boundary for Memory Updates | write validation, version resolution, recovery |
| 2610.30755 | RAW-RAG: Is Complex Agentic Memory Always Needed? | coverage vs utilization, complete-store gap |
| 2609.16053 | REALM: Retrieval-Driven Memory Reconsolidation | reconsolidation from retrieval feedback |
| 2609.08273 | MemForest | event-tree compression, retention at 50% |
| 2512.13564 | Memory in the Age of AI Agents (survey) | taxonomy and frontiers |
| 2610.24030 | Label-Free Abstention for Structured Retrieval | structural abstention signal |
| 2607.05844 | StateFuse: Conflict-Preserving Memory | conflicts visible, abstention/correction |

## Tier B - abstract plus a section or table (40)

| id | title (short) | why |
|---|---|---|
| 2410.10813 | LongMemEval | five abilities incl. abstention; 30% long-context drop |
| 2512.06688 | PersonaMem-v2 | personalization ceiling 37-48%; 55% agentic memory |
| 2608.21381 | PersonaMem-v3 | over-personalization / holding back |
| 2506.21605 | MemBench | factual vs reflective, effectiveness/efficiency/capacity |
| 2505.22101 | MemOS | memory as OS resource, MemCube |
| 2601.02163 | EverMemOS | MemCell -> MemScene consolidation |
| 2602.05665 | Graph-based Agent Memory (survey) | extraction/storage/retrieval/evolution taxonomy |
| 2602.10715 | LoCoMo-Plus | beyond-factual cognitive memory, constraint consistency |
| 2603.10062 | Multi-Agent Memory from a Computer Architecture Perspective | hierarchy, consistency gap |
| 2603.17244 | Kumiho | AGM belief revision over a versioned graph |
| 2605.07313 | When Stored Evidence Stops Being Usable | scale-conditioned reliability; HippoRAG -16..20 pp |
| 2606.05684 | AdaMEM | test-time adaptive memory, short/long-term split |
| 2606.06448 | Agent Memory: system characterization | phase-aware profiling, 10 recommendations |
| 2607.06595 | When Agents Remember Too Much (GhostWriter) | memory poisoning attack vector |
| 2608.00009 | AgentMemBench | storage strategies head-to-head, key-value dominates |
| 2608.12990 | LycheeMemory V2 | segment-level consolidation, 89.22 / 92.20 |
| 2608.13334 | RippleMem | cue-rich episodic units, associative recollection |
| 2608.16168 | QUMem | typed stores, query-conditioned user state |
| 2609.05553 | EdgeMem | multi-anchor hypergraph, cheap construction |
| 2609.08550 | CreaMem | scene-aware partitions, dual-coded memories |
| 2609.19877 | JustMem | discovery breadth x reading fidelity |
| 2609.21940 | AutoViewMem | self-configuring views, write-time extraction |
| 2609.33268 | LSTMem | online memory cell/hidden separation across layers |
| 2609.38353 | TAGGRAPH | BM25 0.867 MRR beats AdaptiveGraph 0.844 |
| 2610.05343 | MemStrata | source-aware vs reference-only grading; full-history control |
| 2610.09348 | Relevance Is Not Sufficiency (BFR) | requirement decomposition, 72.4 -> 82.2 |
| 2610.14952 | Do Personalized LLMs Need the Whole Conversation? | 5% text matches full; half answerable with no history |
| 2610.19472 | MemCode | codebook co-occurrence retrieval, 3-21x faster build |
| 2610.22209 | Beyond Downstream QA (FEB-30) | intrinsic vs extrinsic diverge 16 pp |
| 2610.25119 | Memory as Belief (BEAM) | context-conditioned belief valuation |
| 2610.29823 | MemoryTax | memory as a patch for a weak model; writer ceiling |
| 2610.31303 | The Value of Memory in Language Agents | decision-theoretic memory value |
| 2610.32752 | ActionRAG | graph diffusion retrieval, MAB 55.1 |
| 2610.34507 | The Price of Scale in Proactive Memory Recall | multiple-testing gate; conformal fix |
| 2611.19199 | What Moves a LoCoMo Score? | judge 7.2 / prompt 9.3 points |
| 2611.20144 | HEAMS | holistic governance evaluation |
| 2611.25855 | HabitusMem | belief memory over evolving preferences |
| 2611.26427 | MemFolder | record/context folding, 99.0% retention at 50% |
| 2612.05645 | E2Mem | semantic boundaries + RL memory construction |

## Tier C - fetched and screened, not used (70)

These were downloaded from the pool as adjacent work and screened by title and
abstract; they did not contribute to a finding. Grouped by theme:

- **Memory OS / frameworks:** 2602.03036 LatentMem, 2602.08369 MemAdapter,
  2609.32521 MemAgent, 2609.34385 Just-in-Time Agent Memory, 2610.00872 MemFit,
  2610.33015 SLICE-Mem, 2610.39790 curation+consolidation, 2611.12068 MIRIX-2.0,
  2611.33124 SAG-Mem, 2612.29028 MemDirector, 2609.21533 MACE, 2607.25992 MemLens,
  2608.01742 MemSIF, 2608.03463 LeanMem, 2609.34160 RoutePrism, 2609.32584 EMIR2,
  2609.34545 MemDream, 2610.29467 PreCoMem, 2611.21478 Jetriever, 2611.41270 WMem.
- **Retrieval / structure:** 2608.17911 CABLE, 2609.11951 MemRetriever,
  2609.37443 missing-evidence retrieval, 2609.36435 MemFold, 2610.15715 linear
  attention replay, 2610.32752 (used), 2610.12561 embodied memory modality,
  2610.17928 GUI memory modality, 2612.10320 MemRx, 2609.12399 OneLA.
- **Benchmarks / evaluation:** 2605.18421 EvoMemBench, 2606.17328 MemTrace,
  2608.29528 MedCache, 2609.04438 ICM-Bench, 2609.22231 EvalMem,
  2609.24971 DolphinBench (read), 2611.28231 Memanto on DolphinBench,
  2612.13756 SeaMem, 2608.00009 (used).
- **Learning / training:** 2609.23449 PSD, 2609.32391 SCLATE, 2609.38809
  StateTree, 2610.15715, 2611.30230 (read), 2610.15715.
- **Safety / privacy / multi-agent:** 2605.09033 ShadowMerge (not fetched),
  2605.09330 trap of trajectory, 2607.06595 (used), 2609.35233 EP-Mem,
  2609.25787 traffic camouflage (off-topic), 2604.05719 AutoPT SoK (off-topic).
- **Misc / adjacent:** 2512.12856 Forgetful but Faithful, 2608.04746 Scrub Jay
  principles, 2609.04852 KVMem, 2609.09835 HyperTrace, 2610.12561,
  2609.34160, 2610.15715.

## Screening pool only (not fetched)

The remaining ~216 records of the 347-item pool were screened at title/abstract
level from the arXiv search results and not fetched. They span memory
benchmarks, memory-augmented recommendation, multimodal memory, KV-cache
systems, memory security and adjacent agent work. The 20 most recent
memory-relevant titles were inspected directly when choosing what to fetch.

## Search queries used (arXiv API)

`abs:"agent memory" OR abs:"memory agent"`, `abs:"long-term memory" AND
abs:"LLM"`, `abs:"memory" AND abs:"agent" AND abs:"benchmark"`,
`abs:"LongMemEval"`, `abs:"LoCoMo"`, `abs:"MemoryAgentBench"`,
`abs:"PersonaMem"`, `abs:"MemBench"`, `abs:"BEAM" AND abs:"memory"`,
`abs:"memory OS" OR abs:"memory operating system"`, plus HTTP fetches of the
LongMemOS, survey, benchmark and system PDFs named above. Later queries were
throttled by the arXiv API (HTTP 429) and the scan continued with the collected
pool and targeted PDFs.
