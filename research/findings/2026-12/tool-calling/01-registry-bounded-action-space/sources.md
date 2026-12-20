# Sources - 01 registry-bounded action space

## arXiv:2608.23078 - AgentWeave: Routing Before Reasoning for Efficient Function Calling in Tool-Rich Language Models (2026-08-24)
https://arxiv.org/abs/2608.23078
- "On 48 fresh BFCL V4 multiple-function tasks, AgentWeave achieves 6/48 (12.5%) native BFCL successes, whereas all-tools, deterministic random top-8, and semantic top-8 baselines each achieve 0/48." (Abstract)
- "The paired success difference is +12.5 percentage points with a 10,000-resample paired bootstrap 95% confidence interval of +4.17 to +22.92 points and exact McNemar p=0.03125." (Abstract)
- "Relative to all-tools exposure, AgentWeave presents 70.18% fewer tools, uses 61.70% fewer input tokens, and exhibits 50.95% lower mean local-model latency." (Abstract)

## arXiv:2605.24660 - How Many Tools Should an LLM Agent See? A Chance-Corrected Answer (2026-05-23)
https://arxiv.org/abs/2605.24660
- "On BFCL (370 tools), the learned policy nearly matches the coverage of showing 50 tools (90.3% vs 90.8%) while presenting only 7 on average." (Abstract)
- "On ToolBench (3,251 tools), a fixed shortlist of 5 tools achieves higher aggregate coverage (64.7% vs 61.9%) but finds nothing on hard queries (correct tool ranked 6th-20th). The BoR agent finds 16.7% on those same queries by searching deeper." (Abstract)
- "Downstream validation with Claude Sonnet 4.6 indicates that shorter adaptive lists also improve the LLM's ability to select the right tool: 93.1% versus 87.1% when always shown 5 tools, widening to 76.8% vs 60.9% on medium-difficulty queries where the correct tool is present but not ranked first." (Abstract)

## arXiv:2612.12523 - Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents (2026-12-08)
https://arxiv.org/abs/2612.12523
- "In our measurements on real Gorilla BFCL v3 parameter schemas, injecting 443 tools upfront consumes 124,534 tokens on the very first request." (Introduction)
- "Even on a modest 60-tool catalog, sending all schemas costs over 2,000 tokens per turn on stateless API calls and causes a 1B-parameter local model (Gemma 3 1B) to collapse to 15.2% routing accuracy." (Introduction)
- "Across all 200 single-target queries and 443 unique tools of Gorilla BFCL_v3_multiple, offline TurboQuant achieves 99.0% local distractor Top-1, 99.0% 100-tool Top-5 recall, and 96.5%-97.5% 443-tool Top-5 recall (outperforming identifier-split BM25 at 94.5% / 97.5% / 93.5%), while two-stage TypeSafe Jev reaches 99.5% / 100.0% / 99.5%." (Results)
- "Pruning lifts local Gemma 3 1B accuracy from 15.2% to 68.4% (TurboQuant), 87.3% (Jev Top-3)." (Results)

## arXiv:2610.19068 - Plan or Retrieve First? A Scale Study of Tool Discovery Architectures (2026-10-13)
https://arxiv.org/abs/2610.19068
- "Evaluating on ToolBench (46,984 unique API endpoints, 50 categories) across single-tool (G1), intra-category multi-tool (G2), and cross-category multi-tool (G3) query subsets, we find a clear complexity-dependent crossover: RtP outperforms PtR on single-tool queries while PtR outperforms RtP on multi-tool queries." (Abstract)
- "Tool selection divergence increases from 88% at 1k to 98% at 47k (Table 10), confirming the architecture choice is a structural property that becomes more consequential at scale." (Section 4)
- "Trajectory fidelity is at least 96% across all subsets: the planner almost always selects from the retrieved set, confirming retrieval is the binding constraint on what the agent can do." (Section 4)

## arXiv:2609.22218 - Toollery: Scaling LLM Agents to Thousands of Skills and Tools (2026-09-02)
https://arxiv.org/abs/2609.22218
- "We evaluate Toollery on the roughly 79K-capability SkillRouter benchmark, BFCL-V4 with over 440 atomic tools, and 3,396 proprietary smart-cockpit requests over 220 tools." (Abstract)
- "At the same time, the retrieved top-k sets achieve higher recall than ordinary specification retrieval; under the same top-10 candidate budget, Toollery improves final tool-set selection on the cockpit dataset while maintaining comparable BFCL AST Accuracy." (Section 1)

## arXiv:2612.15536 - Scaling Enterprise Cloud Agents to Thousands of APIs: An Empirical Study of Agent Architecture and MCP Tool Boundaries (2026-08-30)
https://arxiv.org/abs/2612.15536
- "On internal cloud-management benchmark tasks spanning 280+ SDK clients and ~8K operations, the proposed architecture improves full-success rate from 68% to 77% over the production-derived baseline, while reducing total token usage by 54.1%, median latency by 43.3%, LLM calls by 37.8%, and tool errors by 52.4%." (Abstract)
- "MCP tool-boundary design is a first-order factor: visible operation resolution improves task completion most in centralized ReAct settings, while parallel tool calling mainly improves efficiency." (Section 5)

## arXiv:2605.19099 - DecisionBench: A Benchmark for Emergent Delegation in Long-Horizon Agentic Workflows (2026-05-18)
https://arxiv.org/abs/2605.19099
- "(2) Delegation fidelity moves cleanly: on-demand tool access (aware-tool-only) more than doubles routing precision-at-1 over blind (14.2% -> 29.5%) at quality parity and lower mean cost; preloaded variants capture less than half of the gain (C2 20.8%, C3 15.5%; C1 7.5%, below blind)." (Section 5)

## arXiv:2604.21816 - Tool Attention Is All You Need: Dynamic Tool Gating and Lazy Schema Loading for Eliminating the MCP/Tools Tax (2026-04-23)
https://arxiv.org/abs/2604.21816
- "We evaluate on a simulated 120-tool, six-server benchmark whose per-server token counts are calibrated to public audits of real MCP deployments." (Abstract)
- "In this simulation, Tool Attention directly reduces measured per-turn tool tokens by 95.0% (47.3k -> 2.4k) and raises effective context utilization (a token-ratio quantity) from 24% to 91%." (Abstract)
- Print-only caveat: the benchmark is a simulation, not a live deployment.
