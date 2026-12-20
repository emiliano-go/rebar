# 08 - Multi-hop and aggregation are the frontier; retrieval of anchors is not enough

- **Date:** 2026-12-19
- **Confidence:** high that this is the hardest remaining failure
- **Promise for Rebar:** medium-high (large headroom, but no simple fix)

## Claim

Across systems, the failure that survives every improvement is composition: the
first hop (an anchor entity, a first fact) is retrieved, but the second hop -
often the *updated* version of a fact, or a fact linked through a bridge entity -
is not, or is retrieved without the relation that makes it usable. This is
distinct from single-hop conflict resolution, which a deterministic last-write
rule already solves. More retrieval budget does not fix it; explicit hop
decomposition, path-preserving evidence and state-aware traversal help partially.

## Cross-paper evidence

1. **Single-hop solved, multi-hop not (2612.04831, LongMemOS).** CR-SH **91.00%**
   vs CR-MH **10.00%** (10/100). Of the 90 failures, 30 dossiers contained a
   qualifying literal reference-answer match and 60 did not; "hop-level
   availability (first-hop bridge vs. second-hop updated evidence) and the
   respective causal contributions of retrieval, synthesis, and version
   propagation remain unmeasured."

2. **A third of multi-hop items are unreachable from the last-write graph
   (2610.09193).** 67 items have a released gold that the last-write graph cannot
   reach but overwritten statements would; long-context models score
   **84.7%/82.6%** on rule-solvable items and **10.4%/11.9%** on those 67, and the
   BM25 agent 41.6% vs 6.0%.

3. **Values without paths (2610.30755, RAW-RAG).** Path coverage conditional on
   result coverage: RAW-RAG **62.34%**, MemMachine 56.70%, MemOS 24.03%, MemU
   **9.62%**. "Systems that retrieve answer values can still differ substantially
   in preserving their supporting relations."

4. **Demand-evidence misalignment (2611.32088, MemPath/BiDE-Mem).** Interventional
   tracing across the memory lifecycle shows failures arise from insufficient
   access, incomplete demand coverage, or ineffective evidence utilization.
   Representing questions as typed demands and organizing evidence accordingly
   improves LoCoMo by **6.23 points** and reaches **91.80%** on LongMemEval.

5. **More history can hurt tracking (2611.10683, TransMem).** Track Evolution
   accuracy is 23.60% at 32k and **21.05%** at 128k (Qwen3-8B), 12.26% ->
   **10.18%** (27B): the category that needs chained state is the one that
   degrades as history grows.

6. **Validity tracking is not chain tracking (2608.07429, TEPA).** "Boundary tests
   on multi-hop and very long-context MemoryAgentBench settings expose
   retrieval-chain and context-selection bottlenecks beyond fact-level validity
   tracking."

7. **Relations help (2609.03201, MemoryLACE).** Explicit merge/supersession/
   contradiction relations and query-time expansion improve multi-hop reasoning
   (55.3 vs 50.3 overall at 9B; multi-hop category among the concentrated gains),
   suggesting the mechanism is not hopeless - it needs the relation layer.

## Recurring mechanism

- **Decompose** the question into sub-needs and intermediate entities
  (bridge discovery).
- **Hop-wise retrieval** with a per-hop budget and a check that the hop's
  evidence is current at the hop's time.
- **Path assembly** and path-aware packing: include the turns that establish the
  relation, not only the endpoint values.
- **Aggregation** (count, compare, max/min, order) over the assembled set, with
  an explicit aggregation step rather than hoping the reader does it.

## Contradictions and failure modes

- Multi-hop benchmarks are partly broken (unreachable gold, parser-scope
  residuals), so improvements can be measured against a moving construct; report
  per-item reachability (2610.09193).
- Hop decomposition can amplify errors: a wrong bridge sends every later hop in
  the wrong direction.
- Graph memory is not automatically better: TAGGRAPH measured BM25 at 0.867 MRR
  vs AdaptiveGraph 0.844 on LongMemEval-S, and AgentMemBench found graph-episodic
  retrieval near-zero on long-range recall (see finding 04).

## Applicability to Rebar

Rebar's deterministic rules can implement a transparent hop planner:

1. **`hop_planner` organ:** classify the question (single fact, bridge, compare,
   count, temporal order, state at time t). For bridge/compare, emit sub-queries
   with expected types (person -> employer -> city).
2. **`bridge_resolver`:** after hop 1, resolve candidate bridge entities and
   re-query with them, carrying the time constraint.
3. **`path_packer`:** pack each hop's turns with a relation label
   (`hop1: A --born in--> B`, `hop2: B --capital--> C`) so the reader sees the
   chain.
4. **`aggregator`:** a deterministic step for count/order/max/min over the
   assembled set, emitting its own arithmetic trace.
5. **Rules:** if a hop returns nothing, abstain or ask for clarification rather
   than answering from the first hop.

## Expected gain and risk

- **Expected gain:** multi-hop is a small fraction of LongMemEval but a large
  fraction of errors in the hardest suites; on MAB CR-MH a system at 10% has
  room for +10 to +30 points. For Rebar's overall LME number, expect a modest
  aggregate gain (1-3 EM) but a large relative gain on multi-hop slices.
- **Risk:** extra hops cost latency and can add distractors; bridge errors
  cascade. Bound hops at 3 and require the path check before packing.
- **Measure:** per-type accuracy, path coverage, and hop-level availability
  (which hop's evidence was missing), not just the final answer.
