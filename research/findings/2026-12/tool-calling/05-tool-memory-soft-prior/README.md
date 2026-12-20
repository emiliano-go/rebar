# 05 - Tool memory works as a soft prior (insights, probeable facts), not as a prescription of the next tool

**Claim.** Storing past tool experience as a graph that prescribes the next tool does not reliably improve multi-turn agents, and its apparent gains often come from extra computation rather than the memory. Storing the same experience as retrievable textual insights, or as environment facts the agent can probe, is the better mechanism. For Rebar - whose runtime-learning story is central - this is a design constraint: memories should be priors and facts, never hard next-action prescriptions.

## Cross-paper evidence

- **Tool graph memory re-examined (2610.21571, 2026-10-15).** Nine models, two benchmarks (ToolSandbox and the BFCL-v4 multi-turn subset, 800 tasks over eight APIs). "Neither ToolNet nor H-EPM consistently improves over Base"; ToolNet underperforms Base in most cases, including **all nine models on BFCL-v4**, with a significant gap in 12 (p<0.05). H-EPM on average uses **2.72x as many LLM calls and 2.21x as many tokens**. In the scenarios it improves, the suggestion is correct in only **30%** of decisive turns; random or no guidance retains most of the gain; and an oracle next-tool suggestion still leaves many failures (call necessity, dependency, argument). **Insight memory** (textual summaries of the same experience) beats both graph memories with almost no extra calls.
- **ToolGraph as a Q-function (2611.20569, 2026-11-16).** A directed weighted dependency graph over a catalog (parameter matching + interventional probes) can supply a value, but only if the estimator reads concrete state: an LLM estimator over the graph beats personalized PageRank by **8.3 points on average** in all six benchmark-backbone settings, while purely structural estimators (PageRank, embeddings) fall below it, "because a value defined over tool types cannot separate a correct tool called with a wrong argument". Graph-guided retrieval (TG-PPR) helps in 5/6 settings (mean 60.9 -> 62.7) yet stays 0.9 points below native tool exposure (63.6).
- **Environment-probing memory (2609.11060, 2026-09-10).** An asynchronous curator writes memory from trajectories while the task agent gets only least-privilege, read-only world tools to probe. On CLBench this raises pass rate **39% -> 73%**, reward **8.60 -> 22.60**, cuts queries **8.8 -> 4.7** and cost **$3.38 -> $1.68**; across six APEX worlds all **18/18** memory-vs-baseline reward comparisons are positive and task-agent tool calls fall **16-75%**.

## Contradictions and failure modes

- **The graph's guidance is often wrong** (70% of decisive turns in improved scenarios) and agents sometimes ignore it and succeed anyway.
- **Cost is hidden.** A memory that doubles calls can look better on success rate while being worse per unit compute; the fair comparison is at matched LLM calls.
- **Structure without state is not enough.** 2611.20569's structural estimators lose to a state-reading estimator; a graph of tool *types* cannot check arguments.
- **Memory can be a distraction.** Prescriptive memory turns a soft hint into a commitment, and the oracle ablation shows selection errors are only one of four failure modes.

## Applicability to Rebar

Rebar learns at runtime by storing names, repairs, routines and memories as data. The evidence says:

1. **`insight_memory` (data store + retrieval).** Store short textual lessons keyed by (task kind, tool, failure mode) with provenance to the episode. Retrieve 1-3 as *context*, never as a forced next action.
2. **`env_facts` (probeable facts).** Store verified facts about tools and entities (preconditions, postconditions, id formats, access scopes) and expose a read-only `probe(tool, entity)` operation. This is the part that improved both reward and cost in 2609.11060.
3. **No next-tool graph as a controller.** If a transition graph is kept, it may only re-rank or explain, and it must be ablated against random guidance at matched call budget.
4. **Cost accounting.** Every memory read/write counts as a step; report success per 1k bytes and per call, not only success.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| multi_turn | 0% | +2 pp | +8 pp | insight/probe memory |
| multiple | 39.5% | +0 | +3 pp | prior re-ranking |
| live | low | +0 | +2 pp | environment facts |
| **overall** | **23.96%** | **+0.5 to +2 pp** | **+3 to +5 pp** | sections |

Confidence is lower than for 01-04: the evidence is mixed and the effect is compute-sensitive.

## Risk

- Memory can encode wrong or stale experience and compound errors; expiry and provenance are mandatory.
- Extra retrieval calls can exceed the value; cap at 3 items and measure break-even.
- For a 3.08M model, long insight text may crowd the 128-2,048 byte attention window; keep insights short and structured.
