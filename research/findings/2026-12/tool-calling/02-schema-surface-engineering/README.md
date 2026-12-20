# 02 - The schema surface is a first-class organ: compile it, and name tools the model can pronounce

**Claim.** How tool names, descriptions and schemas are rendered changes small-model tool-calling accuracy as much as a small fine-tune does, and it is training-free. Two independent levers recur: (a) **rename tool components toward the model's pretrained/byte-level familiarity** rather than teaching the model new names, and (b) **compile JSON schemas into a compact, model-readable text form**, with the caveat that token savings alone can hurt accuracy. For Rebar, whose tokenizer is byte-level and whose registry is already text, this is the cheapest organ to build and the easiest to A/B.

## Cross-paper evidence

- **PA-Tool (2510.07248, 2025-10-08, ACL 2026).** Training-free schema renaming chosen by *peakedness* (the model's own distributional concentration over candidate names). On MetaTool and RoTBench across Qwen2.5-3B/7B, Llama3.1-8B and Llama3.2-3B: improvements up to **17%**, and schema-misalignment errors down **80.0%** (functional confusion -24.0%, context understanding -18.8%). Reliability gains reach **+17.0%** (Llama3.2-3B **43.6 -> 60.6%**), Multi-tool **+9.6%** (Llama3.1-8B **78.7 -> 88.3%**), Similar/Scenario up to **+10.7%**. Ablation (RoTBench tool selection): Llama3.2-3B **56.2 -> 62.9** with both renaming stages vs 57.1 (tool-only) and 58.1 (param-only); Llama3.1-8B **58.1 -> 68.6** vs 62.9 and 56.2. Peakedness rises with simulated pretraining exposure (+25.8% on Llama3.2-3B), supporting the mechanism.
- **TSCG (2605.04107, 2026-05-04).** A deterministic compiler from JSON schema to token-efficient structured text, no model access. On TSCG-Agentic-Bench (~19,000 calls, 12 models, 5 scenarios): **Phi-4 14B 0% -> 84.4%** at 20 tools (**90.3%** at 50 tools), **108-181% Accuracy-Retained Ratio** on BFCL, **52-57% token savings**, **+5.0 pp** on heavy production MCP schemas at ~10,500 input tokens. A formal compression bound of >=51% is proven for well-formed schemas.
- **Notation Matters (2605.29676, 2026-05-28).** Token-optimized notations do compress: **TRON up to 27% token reduction** while staying **within 14 pp** of JSON accuracy across four agentic benchmarks (BFCL, MCPToolBenchPP, MCP-Universe, StableToolBench) and five open-weight LLMs; **TOON up to 18%**. The "within 14 pp" qualifier is the point: compression is not free.
- **Tool-Prune (2612.12523, 2026-12-08).** 443 BFCL v3 tool schemas cost **124,534 tokens** on the first request, and 60 tools already collapse a 1B model to **15.2%** routing accuracy. Schema volume is the shared cause behind the routing and format findings.

## Contradictions and failure modes

- **Compression can hurt.** TSCG's own balanced profile **degrades Qwen3 14B by 5-9 pp**, while its conservative profile gains +4.4 pp; conservative beats balanced for Mistral 7B and Gemma 3 4B in 5/6 cases. TSCG also reports BFCL gains on Claude Sonnet 4 (+7.5 pp accuracy, 46.8% tokens saved, n=60, 3 runs) - a different model family than the one that regressed.
- **Naming is not free either.** PA-Tool's gains are model-dependent; greedy renaming sometimes underperforms the original schema (Llama3.2-3B Reliability 39.8% vs 43.6%).
- **Token counts are not quality.** Notation Matters shows a 14 pp accuracy band at up to 27% compression; a byte-level model can be more sensitive, not less, because every byte is a decoding step.

## Applicability to Rebar

Two deterministic organs, both trainable-free and byte-native:

1. **`schema_compile` (Rust organ).** Render the registry as compact text: `tool [required_fields] vocabulary` with deduplicated vocab, no JSON punctuation, shortest unambiguous names. Rebar's byte tokenizer means each removed byte is a removed decoding step. This is the same transform TSCG validates and the one measured below on Rebar's own registry.
2. **`schema_align` (Rust rule + model score).** For each tool, generate 8-16 candidate names (synonyms, singular/plural, verb-first vs noun-first, hyphen vs underscore) and score each by the frozen model's byte-level logprob on a small set of paraphrase prompts; pick the highest. This is PA-Tool with Rebar's own model as the peakedness oracle, no training, fully cacheable. Important: the *canonical* name stays in the registry; the aligned name is a presentation alias, so user-facing provenance is unchanged.

Risk controls: alias mapping must be recorded in the trace; never rename a tool to a name that collides with another tool; run per-category regression before enabling.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| simple | 50% | +2 pp | +6 pp | PA-Tool Similar/Scenario +10.7 |
| multiple | 39.5% | +4 pp | +10 pp | PA-Tool Multi-tool +9.6 |
| irrelevance | 94% | 0 | +2 pp | PA-Tool Reliability +17 at low base |
| live/multi-turn | low/0 | +1 pp | +4 pp | TSCG ARR 108-181% |
| **overall** | **23.96%** | **+1 to +3 pp** | **+5 to +7 pp** | sections |

## Risk

- A format change that helps 7 of 12 models can hurt the one Rebar runs on (TSCG's Qwen3 14B regression). Always A/B per category, never ship on average alone.
- Renaming can create ambiguity between similar tools; a collision check is mandatory.
- Byte-level effects may differ from subword results: verify on Rebar, do not transfer the numbers.
