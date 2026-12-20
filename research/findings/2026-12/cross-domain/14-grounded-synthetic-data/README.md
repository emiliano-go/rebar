# Let deterministic environments generate the reasoning data

Status: synthesis of 3 papers.
Themes: RL/distillation/self-play/synthetic data, planning/search, verification.

## Cross-paper findings

1. **Executable environments turn search into structured reasoning data.**
   `2609.30936` (SPSD) runs MuZero-like self-play on board games and converts each
   search record into a chain-of-thought containing the preferred decision,
   plausible alternatives, plausible opponent replies and value estimates. Trained
   only on self-play search records, Qwen3-4B-Base rises from 24.1 to 36.6 mean on
   six math benchmarks and from 15% to 45% held-out-game win rate. The transfer
   from games to math is the point: grounded decision records teach a general
   reasoning policy.
2. **Self-generated data is only as good as its filter.** `2605.26132` samples many
   candidates and accepts only those passing a three-stage cascade (cycle-consistency,
   factuality, correctness) with unanimous judge votes. More samples and a larger
   verification budget improve the curated set. Gains: +16.7 math, +11.1 science,
   +8.3 coding held-out pass@1 for Qwen3-4B; naive self-training can hurt.
3. **Search efficiency needs a novelty signal.** `2605.06040` imports width-based
   novelty from classical planning into tree-of-thought: novelty measures how
   unique a new node is relative to the search tree, prunes branches, and reduces
   total token cost despite extra prompts per state.

## Candidate mechanism for Rebar

**Deterministic data factory.**
- Rebar's Rust organs are executable environments: parsing, type checking,
  arithmetic, graph queries, JSON/schema validation, unit tests. Each run can emit
  a record `{state, chosen action, alternatives with values, outcome, cost}`.
- Convert records into reasoning traces with explicit alternatives and value
  estimates (the SPSD format), not just final answers.
- Filter with a unanimous cascade whose final stages are deterministic checks
  (does it type-check? does the test pass? is the answer consistent under
  re-execution?) and whose earlier stages are cheap learned checks.
- Diversify with novelty-based selection over the record states to avoid a
  dataset of near-duplicates.
- Keep the environment's own verifier as ground truth; never train on a trace that
  fails re-execution.

Expected effect: **training positive** for tool use (BFCL) and multi-step
reasoning, at a data cost of zero external labels. Risks: the model learns the
environment's idiosyncrasies (train/test environment leakage), and self-generated
data amplifies existing mistakes if the filter is weak. Mitigate by holding out
entire environments and by requiring deterministic re-execution.

## Experiments

See experiments.md: a small data-factory prototype over Rebar's JSON/schema tools,
with a held-out environment split.
