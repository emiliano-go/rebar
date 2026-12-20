# Papers read - BFCL breakthrough scan (2026-12-20)

Method: 16 arXiv API queries (date-bounded 2025-12-20..2026-12-20) produced 966
unique candidates. 34 were downloaded and read as abstract plus targeted
results/ablation sections via pdftotext; 8 were read more deeply (marked *).
Local data analysis used the bundled BFCL v3 data and `bfcl_eval` 2025.6.11.

| ID | Date | Title | Role in this scan |
|---|---|---|---|
| 2610.04429* | 2026-10-03 | Asking Earns Nothing: Scoring the Decision to Act in BFCL Multi-Turn | evaluator behavior, ask turns |
| 2608.22331* | 2026-08-23 | Noise Floor Audit for Agent Benchmarks | measurement noise |
| 2611.11216 | 2026-11-08 | Replay Fidelity in LLM Agent Evaluation | replay/hidden state |
| 2609.03966* | 2026-09-03 | Interface-Induced Trajectory Censoring | parser/adapter effects |
| 2610.40444 | 2026-10-29 | Prefix Executability | process metrics, multi-turn |
| 2611.02978* | 2026-11-02 | CAREFUL-Bench | effect-aware evaluation |
| 2611.16304 | 2026-11-12 | StateAlign | state-aware multi-turn RL |
| 2611.38108* | 2026-11-27 | StateForge | state-change synthesis, BFCL-v3 MT |
| 2609.26911 | 2026-09-22 | TwinCheck | execution-boundary repair |
| 2610.15993 | 2026-10-11 | Handoff Curves | multi-turn routing |
| 2612.07560 | 2026-12-04 | Learning an Independent Repair Agent from Counterfactual Rollouts | repair capability |
| 2602.07359 | 2026-02-07 | W&D: Scaling Parallel Tool Calling for Efficient Deep Research Agents | parallel width |
| 2605.20342 | 2026-05-19 | ParaVT | parallel tool RL |
| 2609.12345 | 2026-09-11 | ParaRecover | parallel error taxonomy |
| 2608.18171 | 2026-08-17 | Looped Language Models Improve Compositional Tool Calling | compositional tool use |
| 2608.13179 | 2026-08-13 | Teach the Magnitude, Not the Direction (CREST) | multi-turn credit assignment |
| 2606.16215 | 2026-06-15 | PACT | privileged trace co-training |
| 2610.28785 | 2026-10-20 | Measure First, Then Allocate | paired harness evaluation |
| 2610.19349 | 2026-10-14 | Where to Start, How to Move | GRPO curricula on BFCL |
| 2609.07247 | 2026-09-07 | Elastic Horizon | interaction horizon in agentic RL |
| 2605.12521* | 2026-04-03 | ToolWeave | multi-turn synthesis, provenance |
| 2611.26722 | 2026-11-19 | TOUMAII | TOUCAN-derived preference data |
| 2604.09813 | 2026-04-10 | Controllable and Verifiable Tool-Use Data Synthesis | oracle-preserving augmentation |
| 2610.16867* | 2026-10-12 | Davinci-Tool | executable environments, BFCL v4 MT |
| 2610.23342* | 2026-10-16 | Robust Function Calling Under Interface Drift | schema/interface repair |
| 2609.05736 | 2026-09-04 | Beyond Prompts: Measuring and Optimizing LLM Tool-Agent Harnesses | harness optimization |
| 2609.01736 | 2026-09-01 | Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives | harness, catalogue size |
| 2609.10962 | 2026-09-10 | What a Random Draw from the MCP Registry Contains... | MCP reality vs benchmarks |
| 2612.05225 | 2026-12-03 | SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits | planner head, continual BFCL |
| 2611.23239 | 2026-09-01 | ETA: Exit on Tool Arrival in Speculative Agent Loops | harness latency, wrong-state |
| 2610.07816 | 2026-10-06 | Do I Need the Cloud? Uncertainty-Aware Step-Level Handoff | small-model ceiling |
| 2610.18459 | 2026-10-13 | Teacher-Guided Tool Learning for Small Language Models | SLM distillation |
| 2612.11826 | 2026-12-04 | Orthogonal Scaling in Agentic AI (YPipe, 0.8B, BFCL V4) | scale vs abstention |
| 2612.28037 | 2026-12-17 | How Much Can Small Language Models Learn on the Job? | small-model competence floor |

## Metadata-only

The remaining 932 candidates were screened by title/abstract for relevance to
BFCL v3, multi-turn, parallel, live APIs, synthesis, RLVR, harness and
evaluator behavior. Near-misses deliberately not cited: engineering-only
inference/serving papers (KV cache, scheduling, speculative decoding) unless
they changed an evaluation conclusion; domain-specific agent papers (telecom,
browser, robotics, video) with no BFCL result.

## Query coverage

Queries spanned: BFCL; function calling; tool calling; multi-turn tool; parallel
tool/function; tool use + RL; tool-use data synthesis; TOUCAN; MCP + tool; live
API + agent; stateful + tool; agent harness; tool-call planning; argument + tool
calling; tool retrieval; agentic RL. Gaps: some relevant papers are indexed
under "agents" alone and may not use these phrases; the 966-candidate pool is
broad but not exhaustive.
