# Sources - 02 schema surface engineering

## arXiv:2510.07248 - Don't Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models (2025-10-08; ACL 2026 Main)
https://arxiv.org/abs/2510.07248
- "Experiments on MetaTool and RoTBench show improvements of up to 17%, with schema misalignment errors reduced by 80%." (Abstract)
- "The most substantial gains appear in Reliability (up to 17.0%, e.g., Llama3.2-3B: 43.6 -> 60.6%), where models must recognize when no suitable tool exists ... In Multi-tool, gains reach 9.6% (Llama3.1-8B: 78.7 -> 88.3%). Similar and Scenario tasks show improvements up to 10.7%." (Section 5 Main Results)
- "PA-Tool substantially reduces all error types, with particularly strong impact on Schema Misalignment (80.0% reduction) and meaningful improvements on Functional Confusion (24.0%) and Context Understanding (18.8%)." (Section 6.1)
- Table 2 ablation (RoTBench, single-turn tool selection): Llama3.2-3B Base 56.2, Tool-only 57.1, Param-only 58.1, Both 62.9; Llama3.1-8B Base 58.1, Tool-only 62.9, Param-only 56.2, Both 68.6.
- "Figure 4 shows that peakedness consistently increases with training epochs across all models, with gains up to +25.8% (Llama3.2-3B)." (Section 6.2)

## arXiv:2605.04107 - TSCG: Deterministic Tool-Schema Compilation for Agentic LLM Deployments (2026-05-04)
https://arxiv.org/abs/2605.04107
- "TSCG combines eight composable operators with a formal compression bound (>=51% on well-formed schemas)." (Abstract)
- "On TSCG-Agentic-Bench (~19,000 calls, 12 models, 5 scenarios), TSCG restores Phi-4 14B from 0% to 84.4% accuracy at 20 tools (90.3% at 50 tools) and achieves 108-181% Accuracy-Retained Ratio (ARR) across three models on BFCL." (Abstract)
- "Scaling experiments show accuracy advantages persisting on heavy production MCP schemas (+5.0 pp at ~10,500 input tokens) despite saturation on light synthetic catalogs, with 52-57% token savings throughout." (Abstract)
- "For Qwen3 14B, where balanced TSCG degrades accuracy (-5 to -9pp), conservative mode improves accuracy (mean Delta: +4.4pp, N3 re-run with corrected profile)." (Section 5)
- "Conservative outperforms balanced for Mistral 7B and Gemma 3 4B in 5/6 cases." (Section 5)
- Table 4 (BFCL external validation, Claude Sonnet 4, n=60, 3 runs): "TSCG improves accuracy by +7.5pp while saving 46.8% tokens."

## arXiv:2605.29676 - Notation Matters: A Benchmark Study of Token-Optimized Formats in Agentic AI Systems (2026-05-28)
https://arxiv.org/abs/2605.29676
- "Our results indicate that TRON reduces total tokens by up to 27% while keeping accuracy within 14 pp of the JSON baseline across all four benchmarks. TOON achieves up to 18% token reduction." (Abstract)
- Benchmarks: BFCL, MCPToolBenchPP, MCP-Universe, StableToolBench; five open-weight LLMs; input and output compression decoupled. (Abstract)

## arXiv:2612.12523 - Tool-Prune (2026-12-08)
https://arxiv.org/abs/2612.12523
- "In our measurements on real Gorilla BFCL v3 parameter schemas, injecting 443 tools upfront consumes 124,534 tokens on the very first request." (Introduction)
- "Even on a modest 60-tool catalog, sending all schemas costs over 2,000 tokens per turn on stateless API calls and causes a 1B-parameter local model (Gemma 3 1B) to collapse to 15.2% routing accuracy." (Introduction)
