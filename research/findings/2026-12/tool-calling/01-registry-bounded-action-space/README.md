# 01 - Bound the action space before the model sees it

**Claim.** For a small tool-calling model, the largest cheap win is not a bigger model or a better prompt: it is a deterministic layer that shrinks the tool registry to a small, high-recall candidate set before inference, and keeps operation lookup, schema inspection and validation visible as explicit steps. Across the papers below, pre-inference routing/pruning is the only intervention that turns 0% into non-zero selection for a 1.5B model on BFCL-derived tasks, and it is where the biggest token/latency savings live.

## Cross-paper evidence

- **AgentWeave (2608.23078, 2026-08-24).** A deterministic pre-inference routing layer (eligibility, requirement, capability, routing signals) on 48 fresh BFCL V4 multiple-function tasks with Hammer2.1-1.5B: **6/48 (12.5%) native BFCL successes vs 0/48** for all-tools, random top-8 and semantic top-8. Paired difference +12.5 pp (95% bootstrap CI +4.17 to +22.92), McNemar p=0.03125. It presents **70.18% fewer tools, 61.70% fewer input tokens, 50.95% lower mean latency**. Small n, but the only arm that worked was the structured one.
- **Chance-corrected adaptive depth (2605.24660, 2026-05-23).** On BFCL (370 tools) a learned policy that decides how many tools to show nearly matches the coverage of always showing 50 tools (**90.3% vs 90.8%**) while showing **7 on average**; on ToolBench (3,251 tools) a fixed shortlist of 5 gets higher aggregate coverage (64.7% vs 61.9%) but finds nothing on hard queries, where the adaptive agent finds **16.7%** by searching deeper. Downstream, shorter adaptive lists improve actual selection: **93.1% vs 87.1%** when always shown 5 tools, widening to **76.8% vs 60.9%** on medium-difficulty queries where the right tool is present but not ranked first.
- **Tool-Prune (2612.12523, 2026-12-08).** Injecting 443 tools upfront costs **124,534 tokens on the first request**; a 60-tool catalog collapses Gemma 3 1B to **15.2% routing accuracy**. Offline quantized retrieval reaches **99.0% local distractor Top-1**, **99.0% 100-tool Top-5 recall**, **96.5-97.5% 443-tool Top-5 recall** (BM25: 94.5/97.5/93.5), and pruning lifts Gemma 3 1B from **15.2% to 68.4%** (TurboQuant) / **87.3%** (Jev Top-3) on a 60-tool catalog. Engineering preprint, not a controlled benchmark, but the direction is consistent with AgentWeave.
- **Plan-then-Retrieve vs Retrieve-then-Plan (2610.19068, 2026-10-13).** On ToolBench (46,984 endpoints) there is a complexity-dependent crossover: RtP wins single-tool queries, PtR wins multi-tool queries; tool-selection divergence between architectures rises from 88% at 1k tools to 98% at 47k. Retrieval quality upper-bounds planning (trajectory fidelity >=96%: the planner almost always picks from the retrieved set).
- **Toollery (2609.22218, 2026-09-02).** At a fixed top-10 budget over registries from hundreds of tools to ~79K capabilities, retrieval keeps LLM selection bounded and improves final tool-set selection on a proprietary cockpit dataset while maintaining comparable BFCL-V4 AST accuracy.
- **Operation-Visible Agent Architecture (2612.15536, 2026-08-30).** On an enterprise cloud benchmark (280+ SDK clients, ~8K operations), keeping operation search, schema inspection, validation feedback and invocation visible to a centralized ReAct loop through a deterministic Operation-Resolver MCP improves full-success from **68% to 77%** while cutting tokens **54.1%**, median latency **43.3%**, LLM calls **37.8%** and tool errors **52.4%** versus a production-derived baseline.
- **Delivery channel beats description content (2605.19099, 2026-05-18).** Across GAIA, tau-bench and BFCL multi-turn with 11 peer models, quality is flat across awareness conditions, but on-demand tool access more than doubles routing precision-at-1 over blind (**14.2% -> 29.5%**) while preloaded descriptions capture less than half of the gain.

## Contradictions and failure modes

- **Routing is necessary but not sufficient.** In AgentWeave even the best arm succeeds on only 12.5% of tasks; Tool-Prune's 68-87% is routing accuracy (does the right tool appear in the shortlist), not end-task success.
- **Retrieval can silently drop the right tool.** Fixed top-5 on ToolBench found nothing on hard queries (2605.24660); the fix is adaptive depth, not a smaller fixed k.
- **More context can make things worse.** Tool Attention (2604.21816) reports a simulated 120-tool MCP catalog at 47.3k tool tokens per turn, 95.0% of which is removable (47.3k -> 2.4k), with context utilization 24% -> 91%. Tool overload is a real regime, not a hypothetical.
- **Architecture choice depends on query complexity.** RtP vs PtR is not a universal winner; a single retrieval policy leaves one of the two regimes on the table.

## Applicability to Rebar

Rebar is already a rules-first system: the deterministic layer routes by grammar and vocabulary and only the residual reaches the 3.08M byte-level network. The natural organ is therefore a **registry resolver** in Rust, not a learned router:

1. **Candidate-set resolver (organ: `tool_registry_resolve`).** Input: user utterance + full registry (name, keywords, strong nouns, required fields, capability tags). Output: bounded candidate list (k adaptive, default 5-8) plus a `no_tool_fits` decision. Deterministic scoring (exact/stem match on strong nouns, verb-class compatibility, required-field satisfiability, category prior). Emits the exact reason `tool_ambiguous` / `no_tool_fits` when it cannot decide.
2. **Plan-then-Retrieve for multi-intent requests.** When the request contains more than one verb or a conjunction, first emit abstract stubs (`<tool>.<action>(<field>=?)`) from the grammar, then resolve each stub against the registry (PtR). For a single clear intent, resolve directly (RtP).
3. **Schema inspection as an explicit step.** Do not dump the whole catalog into the window; expose `describe(tool)` as a tool the agent can call when the candidate set is ambiguous. This is the Operation-Visible pattern and matches Rebar's "name the step that stopped it" philosophy.
4. **Adaptive depth with a hard cap.** If the top candidate is below a confidence floor, expand k once (5 -> 20) before asking the user; never expand to the whole catalog.

## Expected effect (BFCL v3, official aggregation)

Rebar's harness uses the official v3 formula: `overall = mean(non_live, live, multi_turn)`; non-live and multi-turn are unweighted means of their categories, live is count-weighted. A +10 pp move in one section is +3.33 pp overall.

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| multiple (non-live) | 39.5% | +4 pp | +10 pp | AgentWeave, adaptive depth |
| live_* | low | +3 pp | +8 pp | Tool-Prune, enterprise |
| multi_turn (all four) | 0% | +5 pp | +15 pp | prerequisite for multi-call state |
| **overall** | **23.96%** | **+2 to +5 pp** | **+8 to +12 pp** | section means |

The routing organ alone will not move the headline far, because Rebar's route accuracy on the local 400-case official subset is already 97.0% (see experiments.md). Its value is as a prerequisite and cost reducer for 07 (multi-call) and 03 (state), and as protection when the registry grows past ~50 tools.

## Risk

- **Over-pruning.** A shortlist that misses the right tool caps the ceiling; must log recall against the full registry on every run (see experiments).
- **Over-refusal.** An aggressive `no_tool_fits` gate can cost simple-category points; Rebar's irrelevance is already 95.4% on the local subset, so gate calibration matters more than gate strength.
- **Determinism drift.** Routing rules that depend on the network's repair output become hard to audit; keep the resolver purely deterministic and let the network rank, not filter.
