# Experiments

## Test plan
1. Measure the per-layer time share of prefill and decode first. If attention plus FFN is spread evenly over 8 layers, a single skip is worth at most 12.5%.
2. Prototype prefill-only FFN narrowing at 25/37.5/50% in a standalone harness that shares weights with the full path, then run the battery on each. This mirrors SlimPrefill without touching product code.
3. For decode, use Rebar's existing confidence output as the exit signal and measure acceptance versus skipping the last 1-2 layers. Do not batch divergent paths until the acceptance is known.
4. Compare against simply batching more requests, which uses the same weight read without any quality risk.

## Lightweight CPU experiment (not run in this scan)
Layer skipping needs a code path that the bench binary does not expose, so no honest number can be produced by flags alone. The relevant existing measurement is the thread-scaling table in finding 03: it shows the per-thread work is small enough that routing overhead is a plausible fraction of any saved layer. Expected outcome: prefill 1.15-1.35x at 37.5% FFN narrowing if the FFN dominates, decode near 1.0x or worse at batch 1.
