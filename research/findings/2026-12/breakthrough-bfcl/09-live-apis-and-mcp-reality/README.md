# "Live API" difficulty is registry size and relevance judgment, not network semantics

**Claim.** The live section is 86% `live_multiple` plus `live_irrelevance`. Both
are primarily retrieval and relevance problems: live_multiple offers 4 tools per
query (max 37, mean schema 3.5KB), and live_irrelevance offers tools but expects
no call. A deterministic lexical ranker already puts the gold tool in the top 3
for 96.8% of live_multiple items and top 1 for 73.1%. The MCP ecosystem studies
confirm that real registries are noisy and that benchmarks are cleaner than
reality; at Rebar's scale the actionable part is pruning and a relevance gate.

## Mechanism

- Tool retrieval: rank offered tools by overlap between the utterance and
  name/description/parameters, cap the candidate set, keep the schema compact.
- Relevance gate: decide call vs no-call. In BFCL, irrelevance items are binary
  (score 0 or 1) and are aggregated as a full category.
- Live tools are real APIs, but the evaluator only checks the AST against the
  recorded ground truth; no network semantics are required to score.

## Evidence

Measured from the official data (`/tmp/bfcl_scan/live.py`, `/tmp/bfcl_scan/extra.py`):

| Category | n | funcs/query (median/max) | schema chars mean | gold tool top-1 | top-3 |
|---|---|---|---|---|---|
| live_simple | 258 | 1 / 1 | 778 | 100% | 100% |
| live_multiple | 1053 | 4 / 37 | 3484 | 73.1% | 96.8% |
| live_parallel | 16 | 1.1 / 2 | 756 | - | - |
| live_parallel_multiple | 24 | 4 / 9 | 3145 | - | - |

Token-overlap between utterance and any offered tool: 35.4% on non-live
irrelevance, 39.1% on live_irrelevance, 94.4% on live_relevance (18 cases).
Overlap alone is a weak gate in both directions.

Paper evidence:

- [2609.10962] MCP registry census: 48.8% of a random 400-server draw complete
  an initialize handshake (66.7% curated), 37.5% never start, tool-level
  omission is 58.8%; BFCL v4 tool docs show 16.7% near-duplication.
- [2609.01736] HEART: accuracy falls 7-85% as the catalogue grows from 8K to
  120K tokens; retrieval-bounded primitives keep context small.
- [2612.05225] SHARK: an executor-grounded planner roadmap over evolving
  toolkits improves continual BFCL AULC by 7.74 points without replay.
- Prior scan: Tool-Prune [2612.12523] calibrated pruning and confidence-gated
  routing; AgentWeave routing-before-reasoning; adaptive depth; Toollery
  registry scale; T-Lens withholding.

## Why it matters for Rebar

- live_multiple is the single highest-weight category in the whole benchmark
  (1.56 overall pp per +10). A top-3 pruner preserves 96.8% of gold tools, so
  retrieval is not where the loss is - the loss is argument binding after
  selection.
- live_irrelevance (882 cases, 1.31 pp per +10) is a binary gate. A heuristic
  based on token overlap is not enough; the gate needs a notion of "is there an
  action the tool can perform on the entities in the request".
- live_parallel is 16 cases: ignore it.
- Non-live irrelevance (240) uses the same gate and has the same weight as any
  other non-live aggregate member.

## What transfers to 3M Rebar+rules, what does not

- Transfers: lexical/type pruning, a candidate cap, a relevance gate built from
  action-verb and entity-type matching, compact schema rendering.
- Transfers: treating relevance as a separate binary decision with its own
  threshold, not as "no tool matched".
- Does not transfer: dynamic MCP discovery, embedding retrieval at scale,
  parallel live dispatch, server-health handling. At 3M the registry is static
  and small.

**Confidence:** high for the measurements, medium for the gate design.
**Effort:** S-M.
