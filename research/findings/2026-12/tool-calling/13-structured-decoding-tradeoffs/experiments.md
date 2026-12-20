# Experiments - 13 structured decoding trade-offs

## E1 (CPU-only, feasible now): how much of a tool call is grammar-forced?
Take 100 rendered tool calls from Rebar's own traces (or generate them from the registry) and parse each against the registry grammar. For every byte, mark whether the grammar automaton has out-degree 1 (forced) at that point. Metric: forced share of bytes, and the number of model steps saved if forced runs count as one draft.

Quick approximation from the registry:

`python3 -c "import json; d=json.load(open('tool_system/fixtures/vocab.json'))['tools']; print(len(d), sum(len(k)+len(v['name']) for k,v in d.items()))"`

Expected: syntax + keys + enums are the majority of a typical call's bytes, so the saving is meaningful. A full DFA pass (`tool_system/grammar.py`) would replace this approximation.

## E2 (CPU-only, feasible now): argument dependency graph
For each tool, label arguments as (a) user-supplied, (b) derived from another argument, (c) derived from a prior tool result. Count how many fields are safe to fill in parallel within one call: only (a) fields with no dependency. Deliverable: per-tool "parallel-safe slots" count. Prediction: most calls have <=30% parallel-safe slots, which bounds the benefit of slot-parallel decoding for Rebar.

## E3 (harness, needs Rebar model): decoding ablation
Arms: (a) plain autoregressive, (b) grammar-forced drafting only, (c) + speculative slot filling with verification, (d) + speculative without verification (negative control).
Metrics: AST accuracy, arg exact-match, tokens/step, latency. Controls: same cases, same grammar; per-example comparison, not only aggregate.
Prediction: (b) is a pure latency win; (c) roughly matches (a) with less latency; (d) loses argument accuracy, reproducing SchemaFill's AR deviation.
