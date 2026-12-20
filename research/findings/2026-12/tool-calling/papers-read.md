# Papers read - tool calling scan (2026-12-19)

Method: 40 arXiv API queries (date-bounded 2025-09-01..2026-12-19) produced 1,671 unique candidates; 78 metadata records were pulled for the reading list; 54 papers were read as full text (abstract + results, ablation and conclusion sections) via pdftotext. All IDs were verified to exist via the API. Dates below are the first-submitted date.

## Read in depth (full text sections)

| ID | Date | Title | Role in this scan |
|---|---|---|---|
| 2510.07248 | 2025-10-08 | Don't Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models | 02 schema alignment |
| 2610.21571 | 2026-10-15 | Rethinking the Role of Tool Graph Memory in Multi-Turn Tool Use | 05 memory negative result |
| 2611.16304 | 2026-11-12 | StateAlign: Internalizing State-Aware Decision-Making for Reliable Multi-Turn Tool Agents via RL | 03, 07 state decisions |
| 2611.20569 | 2026-11-16 | ToolGraph as a Q-Function for Test-Time Scaling of Tool-Use Agents | 05 graph as value, not prescription |
| 2609.29050 | 2026-09-24 | SLCA-GRPO: Resolving Cross-Segment Credit Misattribution in Tool-Calling RL | 08 segment credit |
| 2609.24985 | 2026-09-21 | Critical-State RL: Diagnosing Trainable States for Multi-Turn Tool Use | 08 critical states |
| 2612.11854 | 2026-12-07 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents | 08, 10, 07 null result + loops |
| 2609.02417 | 2026-09-02 | Coverage, Not Targeting: A Structural Regime in Multi-Turn Agent Credit Assignment | 08 dense vs targeted |
| 2612.28010 | 2026-12-17 | ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents | 07 step fusion |
| 2602.03025 | 2026-02-03 | RC-GRPO: Reward-Conditioned GRPO for Multi-Turn Tool Calling Agents | 08 reward conditioning |
| 2605.04107 | 2026-05-04 | TSCG: Deterministic Tool-Schema Compilation for Agentic LLM Deployments | 02 schema compilation |
| 2605.29676 | 2026-05-28 | Notation Matters: A Benchmark Study of Token-Optimized Formats in Agentic AI Systems | 02 format trade-offs |
| 2608.23078 | 2026-08-24 | AgentWeave: Routing Before Reasoning for Efficient Function Calling | 01 routing, 10 small model |
| 2605.19099 | 2026-05-18 | DecisionBench: A Benchmark for Emergent Delegation in Long-Horizon Agentic Workflows | 01 delivery channel |
| 2612.12523 | 2026-12-08 | Tool-Prune: Calibrated Schema Pruning and Confidence-Gated Tool Routing | 01, 02 schema volume |
| 2610.19068 | 2026-10-13 | Plan or Retrieve First? A Scale Study of Tool Discovery Architectures | 01 RtP vs PtR |
| 2612.15508 | 2026-08-22 | A List a Model May Read Is Not a Lookup | 04, 11 registry lookup |
| 2605.07990 | 2026-05-08 | Tool Calling is Linearly Readable and Steerable in Language Models | internal tool-choice signal |
| 2610.09624 | 2026-10-07 | How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression | internal call/no-call signal |
| 2609.30906 | 2026-09-25 | ToolSearcher: Optimizing Tool Selection at Scale via RL | 01 retrieval at scale |
| 2611.28349 | 2026-11-20 | Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step | 13 decoding |
| 2610.07086 | 2026-10-05 | SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding | 13 decoding |
| 2604.13519 | 2026-04-15 | ToolSpec: Accelerating Tool Calling via Schema-Aware Speculative Decoding | 13 decoding |
| 2611.41747 | 2026-11-30 | T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty | 04 withholding |
| 2605.17558 | 2026-05-17 | Firefly: Large-Scale Verified Tool-Call Data Generation from Real APIs | 09 synthesis |
| 2607.29250 | 2026-07-31 | Data Turnstile: A Scalable Open Framework for Function-Calling Data Generation | 09 synthesis |
| 2609.09072 | 2026-09-08 | ToolLoop: Closed-Loop Tool-Use Data Synthesis | 09 synthesis, leakage control |
| 2609.06124 | 2026-09-05 | SAP: State-Guided Data Synthesis with Argument Provenance | 03, 09 provenance |
| 2608.20314 | 2026-08-20 | MidTool: Mid-training Data Synthesis for Agentic Tool Use | 09 synthesis |
| 2510.24645 | 2025-10-28 | FunReason-MT: Advanced Data Synthesis for Real-world Multi-Turn Tool-use | 09 synthesis |
| 2611.02978 | 2026-11-02 | CAREFUL-Bench: Effect-Aware, Judge-Free Evaluation of Multi-Turn Function Calling | 03, 06, 11 effects |
| 2610.40444 | 2026-10-29 | Prefix Executability: Evaluating Tool-Using Agents Beyond Final Success | 06 process metrics |
| 2609.12345 | 2026-09-11 | ParaRecover: A Process-Level Benchmark for Parallel Tool-Use Agents | 07 parallel errors |
| 2509.18420 | 2025-09-22 | Instruction-Following Evaluation in Function Calling | 06 format compliance |
| 2611.18622 | 2026-09-17 | RGFC: Registry Grounded Function Calling with stage-decomposed evaluation | 01, 06 registry scale |
| 2512.15943 | 2025-12-17 | Small Language Models for Efficient Agentic Tool Calling | 10 small-model fine-tuning |
| 2612.22025 | 2026-12-14 | Nanbeige4.3-3B: Effective On-Policy Distillation for Compact Agents | 10 distillation |
| 2612.28037 | 2026-12-17 | How Much Can Small Language Models Learn on the Job? | 10 competence floor |
| 2609.07370 | 2026-09-07 | Beyond Fluent Generation: CPU Reliability Benchmark for MCP-Style Tool Calling in Sub-2B SLMs | 10 sub-2B reliability |
| 2612.15536 | 2026-08-30 | Scaling Enterprise Cloud Agents to Thousands of APIs | 01, 11 operation visibility |
| 2606.03892 | 2026-06-02 | Synthesize and Reward - RL for Multi-Step Tool Use in Live Environments | 09 live-env synthesis |
| 2605.18703 | 2026-05-18 | EnvFactory: Scaling Tool-Use Agents via Executable Environments Synthesis | 09 environment synthesis |
| 2610.35981 | 2026-10-26 | Small agents should know what their tools do | 11 effects, 09 contamination |
| 2612.17231 | 2026-12-10 | Typed Plans, Lightweight Judges | 12 reviewer |
| 2611.31586 | 2026-11-23 | SecondChance: Benchmarking Reliable Error Recovery in AI Agents | 03, 07 recovery |
| 2609.22218 | 2026-09-02 | Toollery: Scaling LLM Agents to Thousands of Skills and Tools | 01 registry scale |
| 2605.24660 | 2026-05-23 | How Many Tools Should an LLM Agent See? A Chance-Corrected Answer | 01 adaptive depth |
| 2604.21816 | 2026-04-23 | Tool Attention Is All You Need | 01 tools tax |
| 2604.27233 | 2026-04-29 | Reinforced Agent: Inference-Time Feedback for Tool-Calling Agents | 12 reviewer |
| 2612.11826 | 2026-12-04 | Orthogonal Scaling in Agentic AI (0.8B neuro-symbolic BFCL V4) | 04, 10 scaling vs abstention |
| 2609.11060 | 2026-09-10 | Grounding Agent Memory: Environment-Probing Curation | 05 probeable memory |
| 2601.10955 | 2026-01-16 | Beyond Max Tokens: Resource Amplification via Tool Calling Chains | 07 cost/DoS risk |
| 2510.25320 | 2025-10-29 | GAP: Graph-Based Agent Planning with Parallel Tool Use and RL | 07 parallel planning |
| 2611.38108 | 2026-11-27 | StateForge: Synthesizing Verifiable Long-Horizon Data via State-Change Supervision | 03 state-diff verification |

## Metadata-only (abstract screened, not read in full)

The remaining records from the 78-ID reading list and the ranked 1,671-candidate pool were screened by title/abstract only. They informed the ranking but are not cited as evidence in any finding. Examples of near-misses deliberately not cited: 2605.30738 (MAVEN generalization), 2609.03966 (interface-induced censoring), 2601.15625 (Fission-GRPO), 2511.09148 (LoopTool), 2606.00510 (selective skill invocation), 2610.41040 (capability-grounded planning).

## Query coverage

Queries spanned: tool/function calling, BFCL, tool retrieval, multi-turn and parallel tool use, constrained decoding, API-Bank, tau-bench, ToolBench, ToolAlpaca, Gorilla, MCP, data synthesis, schema grounding, argument binding, irrelevance, agent benchmarks, tool RL and distillation, tool results/feedback, tool selection/orchestration, small-model agentic use, live APIs, evaluation, tool graph, tool hallucination and abstention. Seven queries were rate-limited (HTTP 429) and returned nothing (e.g. "tool learning", "API-Bank", "constrained decoding" on the first pass); the corresponding topics are still covered by overlapping queries and by the explicit reading list, but a repeat pass with slower pacing would close that gap.
