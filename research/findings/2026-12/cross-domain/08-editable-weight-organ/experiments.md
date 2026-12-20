# Experiments

## Hypothesis
A null-space-projected edit bank with an explicit capacity budget can absorb a
small number of benchmark facts without damaging general ability, and its capacity
cliff is predictable from the number of stored directions.

## Test plan on Rebar
- Datasets: LME knowledge-update subset; a synthetic fact set with 10/50/100/200
  edits; a general-ability probe (held-out text perplexity + 3 small tasks).
- Arms: (a) no edits; (b) naive closed-form edits; (c) +null-space projection;
  (d) +collateral-damage rejection; (e) +capacity eviction.
- Metrics: edit success (exact and paraphrase), generalization to rephrasings,
  locality (neighbour facts unchanged), general-ability delta, and edits until the
  first capability drop > 2%.
- Controls: same adapter rank across arms; edits applied in a fixed order;
  held-out probe set never used for the write.
- Leakage: edit facts are disjoint from the general-ability probe.
- Expected: (d) trades a little edit success for much better locality; the cliff
  appears at tens, not hundreds, of edits at 3M parameters.

## Feasible CPU experiment (not yet run)
Toy MLP capacity sweep in numpy:
1. Generate a 2-layer MLP (d=64, hidden 128) fitted to a synthetic regression
   `y = f(x)` with 20 latent "facts" (x regions with distinct outputs).
2. Sequentially edit facts with the closed-form least-squares write, with and
   without null-space projection.
3. Measure edited-fact accuracy, neighbouring-fact drift, and global MSE every
   10 edits; find the cliff and compare to the theoretical rank budget
   (`hidden / rank` directions).
4. Runtime: seconds. This isolates capacity from tokenizer and data effects.
