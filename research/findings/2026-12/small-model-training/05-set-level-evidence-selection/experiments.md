# Experiments for 05-set-level-evidence-selection

## Goal
Test whether chain-level (set-level) selection beats independent top-k span selection at equal budget on Rebar's evidence pipeline, before any learned scorer.

## Design
- Factor: selector `S in {independent_topk, chain_greedy, chain_ilp}`.
- Factor: budget `K in {6, 12, 24}` spans.
- Fixed: the same span scorer (the existing organ RRF score), same documents, same questions.
- Primary: complete-chain coverage; secondary: LME EM/F1 after the reader sees only the selected spans.

## Procedure
1. Take LME multi-hop items whose gold evidence requires >=2 spans.
2. Build candidate spans with the organ; build chains by slot typing (entity -> relation -> entity).
3. Select sets with each policy at each budget; feed the selected spans to the reader.
4. Report coverage and end-task score with bootstrap CIs; ablate removing one link.

## Controls and leakage checks
- Same scorer for all three policies (isolates the selection rule).
- Random-span set at the same budget as a floor; full-context as a ceiling.
- No gold chain labels at selection time; labels only for evaluation.
- Evaluate with the official LME harness.

## Cheap CPU pre-check (run now)
A numpy simulation with 60 spans, 8 chains of length 3, chain members given a mild score bonus,
2000 trials per budget:

| budget | complete-chain coverage, independent | chain-composed |
|---|---|---|
| 6 | 0.023 | 0.259 |
| 12 | 0.078 | 0.567 |
| 24 | 0.248 | 1.000 |

The set-level policy is 5-11x better at small budgets and reaches full coverage at a budget where
independent selection still misses three quarters of the chains. This replicates the direction of
ProofKV's 27.0 -> 46.0 without any learned components.

## Expected outcome
Chain-greedy should dominate independent selection at small budgets; the gap should shrink as the budget
approaches the number of spans. If the real organ spans are not correlated within chains, the gain will
be smaller than the toy - that is the main empirical risk.
