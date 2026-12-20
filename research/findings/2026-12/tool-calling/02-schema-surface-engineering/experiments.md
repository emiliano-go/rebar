# Experiments - 02 schema surface engineering

## E1 (CPU-only, run now): byte cost of Rebar's routing schema under four renderings
Because Rebar is byte-level, bytes are the decoding-step budget. Script (`/tmp/tcscan/exp_schema.py`) loads `tool_system/fixtures/vocab.json` (33 tools) and compares:

```
python3 /tmp/tcscan/exp_schema.py
```

Result (2026-12-19):

```
tools=33
A JSON pretty (today)          13624 bytes   0.0% saved vs A-pretty
A JSON compact                 9171 bytes  32.7% saved vs A-pretty
C JSON slim (dedup vocab)       4863 bytes  64.3% saved vs A-pretty
B compiled text                3579 bytes  73.7% saved vs A-pretty
```

Compiled text sample: `approvals [title] approval approvals approve sign-off signoff authorization authorisation request`

Interpretation: a full compile saves **73.7%** of schema bytes on Rebar's real registry, above TSCG's >=51% bound. This is a compute/latency win and a precondition for the routing organ; it is not yet evidence of accuracy gain.

## E2 (CPU-only, run now): confirm the compiled form is lossless for routing
Render each tool both ways, then check that the deterministic matcher (strong nouns + keywords + required fields) produces identical candidate rankings for a sample of 500 utterances built from the registry vocabulary. Metric: rank-1 agreement, top-5 set agreement. Pass criterion: 100% top-5 agreement and no required-field loss. Any disagreement is a compiler bug, not a model effect.

## E3 (harness, needs Rebar model): rename scoring with the frozen model
For each tool: 12 candidate aliases x 20 paraphrase prompts. Score = mean byte logprob of the alias under Rebar. Pick the best alias, keep the canonical name in provenance. Evaluate on BFCL v3 non-live (400 cases) with (a) canonical names, (b) aligned aliases, (c) aligned aliases + compiled schema. Metrics: route/action/args, irrelevance FPR.
Controls: same cases, same decoder settings, paired bootstrap; a collision check that rejects any alias equal to another tool's canonical name.
Prediction from PA-Tool: gains concentrate in `multiple` and in no-tool/irrelevance cases; the `simple` category may be flat.

## E4 (harness): format ablation with a guard
Compare JSON compact vs compiled text vs compiled+aligned on all BFCL v3 categories. Pre-register the guard from TSCG's Qwen3-14B regression: revert the format if any category drops by more than 3 pp, even if the average improves. Report per-category deltas, not just overall.
