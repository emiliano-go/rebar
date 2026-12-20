# Sources - interface fidelity and repair

| ID | Date | Title | What it establishes | Key number |
|---|---|---|---|---|
| 2609.03966 | 2026-09-03 | Interface-Induced Trajectory Censoring | Adapter changes alone move official BFCL scores; template and parser are complementary | 0.00 -> 0.96 simple; 0.00 -> 0.19 multi-turn |
| 2610.23342 | 2026-10-16 | Robust Function Calling for LLM Agents Under Interface Drift | Training-free validation + candidate-set retry + one-shot repair | BFCL-200 0.580 -> 0.805 |
| 2609.01736 | 2026-09-01 | Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives | Catalogue growth degrades accuracy; harness with planning/grounding/validation beats SFT models | 7-85% drop from 8K to 120K tokens |
| 2609.10962 | 2026-09-10 | What a Random Draw from the MCP Registry Contains, and What Tool-Use Benchmarks Contain Instead | Real MCP servers are noisy; BFCL tool docs have cross-task duplication | 48.8% handshake; 16.7% BFCL duplication |
| prior scan | 2026-12-19 | `tool-calling/02-schema-surface-engineering` | Schema compilation and format alignment transfer to small models | +1 to +7 pp estimate |
| data (local) | - | `BFCL_v3_simple/multiple/parallel*.json` | Schemas are small and gold names are lexically present | 500-1400 chars; 91-95% |

URLs: https://arxiv.org/abs/2609.03966, https://arxiv.org/abs/2610.23342,
https://arxiv.org/abs/2609.01736, https://arxiv.org/abs/2609.10962
