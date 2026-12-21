# Papers cross-referenced - super-gap BFCL arguments/live/schema/parallel

Date: 2026-12-20. Method: the program's existing scans under
`../breakthrough-bfcl`, `../tool-calling` and `../novel-tool-systems` were read
first as context (their metadata-only lists are the screening pool), and new
discovery this session used the arXiv API through `web_fetch` (the web-search
engines were unresponsive). Four new queries were run and their abstracts read:

```
all:"parallel tool calling"
all:"argument grounding" AND all:"tool"
all:"function calling" AND all:"schema"
all:"argument extraction" AND all:"function calling"
```

The union screens well over 200 unique titles/abstracts across the program; the
papers below are the ones actually read at abstract level or deeper and used in
the report. Prior-scan papers marked * were read deep into their mechanism or
results sections by an earlier scan in this program; this report re-read their
stored notes and, where cited, their findings text.

## Read this session (new abstracts via arXiv API)

| ID | Title | What it contributes here |
|---|---|---|
| 2610.37995 | QMUL_AK at AISA-ArabicFC: Schema-Constrained Function Calling with ALLaM | function accuracy 0.9982 vs argument EM 0.8920; "argument extraction remains the main source of error" - independent evidence that selection saturates |
| 2611.10977 | DM-Call: Decision-Model-Guided Function Calling with Cumulative Verification Feedback | separates function-selection verification from argument verification; syntactically valid calls can be semantically wrong |
| 2611.18622 | RGFC: Registry Grounded Function Calling with stage-decomposed evaluation | TAAG decomposes registry conformance / structural completeness / argument grounding; feedback barely moves grounding |
| 2612.09790 | FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration | function-call schemas compiled to tokenizer-aware DFAs; 100% schema-valid outputs - grounding as an output-space property |
| 2611.41768 | Nothing Is Harder Than Nothing, Until You Write It Down: Absence Conventions in Stateful Tool Use | omitted-field semantics: 76.2% vs 49.5% when the convention flips; 26.7-point gap from an unstated rule |
| 2612.20687 | MSFC: Utility-Aware Context Selection for Tool Calling | demonstration reranking aligned to function-name correctness and argument grounding rather than surface similarity |
| 2609.30717 | RecToolBench: Benchmarking Recommendation-Specific Tool Orchestration under Fuzzy User Intent | parallel/sequential/hybrid orchestration; "syntactically valid tool calls do not guarantee successful recommendations", semantic parameter grounding is the bottleneck |
| 2609.29251 | Policy as Code: A Coroutine-Bridge Harness for Fast-Reasoning Reliability on CAR-bench | batching parallel calls vs dependent chains: one model call per round of results |
| 2609.12533 | Earth-Agent-Pro: Towards Real-World Full-Chain Earth Observation with Agents | separates planner workflow composition from executor tool-argument grounding |
| 2605.11633 | Can LLM Agents Respond to Disasters? DORA benchmark | gold tool-order hints improve only 1.08-4.40%; agents are doubly bottlenecked by tool selection and argument grounding |
| 2606.14066 | FastContext: Training Efficient Repository Explorer for Coding Agents | parallel tool calls as an exploration primitive; token savings, not accuracy |
| 2602.14295 | Machine Learning as a Tool (MLAT) | parallel tool calls in a research agent; framework rather than measurement |
| 2511.07426 | Network and Systems Performance Characterization of MCP-Enabled LLM Agents | parallel tool calls as a cost/latency lever |
| 2510.17995 | FABRIC: Framework for Agent-Based Realistic Intelligence Creation | argument-grounded calls plus execution traces as synthesis schema |
| 2610.34594 | NovaFabric: A Black-Box Recorder for AI Agents | replay/diff infrastructure for paired evaluation |

## Cross-referenced from the program's scans (read or deep-read earlier)

| ID | Title | Role in this report |
|---|---|---|
| 2610.23342* | Robust Function Calling for LLM Agents Under Interface Drift | schema validation + candidate-set retry + one-shot repair; BFCL-200 0.580 -> 0.805 |
| 2612.09018* | SpaDAG: Planning and Learning with Checkable Task Graphs | node contracts at boundaries; checkable plan graphs |
| 2610.41040* | Capability-Grounded Agentic Planning (CGAP) | PDDL compilation of the catalogue; cited argument sources; deterministic rejection |
| 2611.38108* | StateForge: Synthesizing Verifiable Long-Horizon Data via State-Change Supervision | state-change targets as synthesis filter and reward; BFCL-v3 MT 27.25 at 4B |
| 2611.16304* | StateAlign: Internalizing State-Aware Decision-Making | task state + state-contrastive RL; fewer-calls-than-required is the residual failure |
| 2611.02978* | CAREFUL-Bench: Effect-Aware, Judge-Free Evaluation | the official multi-turn checker compares final state only; destructive calls unconfirmed |
| 2610.40444* | Prefix Executability | process metrics over plans; executability can fall while success rises |
| 2610.07086 | SchemaFill: Slot-Parallel Speculative Decoding for Tool Calling | parallel slots verified under the real output prefix |
| 2605.29676 | Notation Matters: Token-Optimized Formats in Agentic AI | TOON/TRON compression; parallel tool-call output collapses for most models |
| 2605.04107 | TSCG schema-to-text compiler | deterministic schema compilation, token savings with accuracy trade-offs |
| 2510.07248 | PA-Tool schema renaming | naming toward model familiarity; up to +17% on tool benchmarks |
| 2602.07359 | W&D: Scaling Parallel Tool Calling for Deep Research Agents | width as a first-class scaling axis |
| 2605.20342 | ParaVT: parallel tool RL | tool-prior paradox under parallel SFT |
| 2609.12345 | ParaRecover | 14-error parallel taxonomy, 10,626 instances; process-level recovery |
| 2611.28349 | Grammar-as-a-Drafter | grammar-forced tokens as speculative drafts |
| 2611.41747 | T-Lens: Explainable Tool-Call Withholding | withholding from uncertainty plus applicability |
| 2612.05225 | SHARK: Sequential Head for Agentic Roadmaps | planner head over evolving toolkits; continual BFCL AULC +7.74 |
| 2609.10962 | What a Random Draw from the MCP Registry Contains | 48.8% of servers complete an initialize handshake; tool-level omission 58.8% |
| 2609.01736 | HEART: Harness Engineering via Reusable Tool Primitives | 7-85% accuracy drop from 8K to 120K tool tokens |
| 2612.11826 | Orthogonal Scaling in Agentic AI (YPipe) | parameter scaling and precondition safety are orthogonal |
| 2612.28037 | How Much Can Small Language Models Learn on the Job? | 0.8-1.7B models: notes/retrieval teach MT little; fine-tuning helps most |
| 2609.26911 | TwinCheck | execution-boundary repair with trace-grounded negative twins |
| 2612.07560 | Learning an Independent Repair Agent from Counterfactual Rollouts | repair as an independent capability |
| 2611.01446 | I-PTC: Interactive Programmatic Tool Calling | stateful notebook-cell tool calling |
| 2611.36974 | Lightweight Tool Probing | probe tools once, retrieve <= 3 excerpts per step; BFCL 41.75 -> 49.75 |
| 2610.35981* | EffectWorld: Small agents should know what their tools do | effect-typed tools and replay verification |
| 2610.16867* | Davinci-Tool | executable environments with restorable state; BFCL v4 MT |
| 2612.12523 | Tool-Prune | calibrated tool pruning; 443 BFCL schemas = 124,534 tokens |
| 2612.28010 | ODFuse | observation-dependency step fusion; 27-78% fewer steps, 86% fewer over-fusions |
| 2611.31586 | SecondChance | error recovery is rare (16% unaided, 27% guided) |
| 2612.11854 | When the Loop Closes: RLVR for small tool-use agents | 2B SFT anchor completes 4.3% of trajectories; 70.9% redundant reloads |
| 2601.10955 | Resource amplification in tool-calling chains | 658x cost, 100-560x energy for chained calls |
| 2510.25320 | GAP: graph-based parallel tool planning | 33.4% fewer turns, only 0.9% accuracy gain |
| 2612.15536 | Scaling Enterprise Cloud Agents to Thousands of APIs | operation-visible architecture; parallel calling improves efficiency, not success |
| 2608.22331 | BASM: Boundary-Aware Skill Memory | unconditional skill retrieval raises wrong-tool margin 47% |
| 2610.28785 | Measure First, Then Allocate | paired exact inference with decision-preserving early stopping |
| 2612.03557 | LotAGuard: MCP-to-Kernel Capability Boundaries | capability boundary enforcement |
| 2611.16661 | Reducing Batch Makespan for LLM Agent Workloads | scheduling parallel batches |
| 2609.40027 | Who Verifies the Graph? | one omitted edge -> 15.3% false executions with internally valid certificates |

## Metadata-only screening

Hundreds of further candidates were screened by title/abstract in the three
prior scans (966 + 368 + 1,671 raw candidates) and this session's query feeds;
off-theme items (vision, robotics, medical, serving-infrastructure papers with
no function-calling result) were dropped. No claim is made that the pool is
exhaustive: arXiv indexes many relevant papers only under "agents", and the
web-search engines in this environment were unresponsive, so discovery relied
on the arXiv API alone.
