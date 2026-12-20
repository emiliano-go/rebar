# 12 - Search width is not the lever: count the right thing, branch where it matters, allocate by uncertainty

**Confidence:** medium-high (controlled search studies + a routing stress test + a budgeted-search analysis)
**Promise for Rebar:** high - it maps onto the plan loop's bounded retry budget

## Claim

When search over reasoning is budgeted, the gains come from *bookkeeping and allocation*, not from widening the tree: sharing exploration counts across semantically equivalent branches, expanding only where sibling dispersion predicts downstream redundancy, branching at steps whose counterfactual replacement actually moves the answer, and scoring prefixes with verifier-backed completions. Search over a base model can reproduce much of what RL training buys, which reframes RL as internalized search.

## Cross-paper evidence

- **MCTS Is Counting the Wrong Thing (2611.22301)** - UCT gives independent visit counts to textual branches, so paraphrases of one strategy each look novel ("count fragmentation"), which increases regret. LPC-MCTS replaces counts with pseudo-counts from a Coin-Flipping Network head on the policy's hidden states, changing only the exploration statistic. Across five math and seven search benchmarks it beats strong MCTS baselines; with the trained policy fixed, swapping counts at inference alone improves mean@16 by 3.79 points on Qwen2.5-7B and 2.71 on Qwen3-4B, and train+inference gains are 4.96 and 4.37.
- **Uncertainty-Aware Budget Allocation (2610.22858)** - across search algorithms, continuations from one intermediate state are largely duplicates (pairwise cosine >0.95), and sibling semantic dispersion predicts downstream redundancy, so a subtree's budget can be fixed before expansion. Value decides *which* candidates, dispersion decides *how many*. It reduces tokens by up to 90% and latency by up to 9x at comparable accuracy across four tree-search algorithms and open and closed models.
- **Circuit (2612.21581)** - routes compute by counterfactual influence: replace a step with an admissible alternative, run a short probe, and measure the Jensen-Shannon divergence between the resulting answer distributions - no verifier needed. In a controlled stress test with five expansion slots on twenty-step traces it recovers 98.6% of pivotal steps versus 38.5% for entropy routing. At a 16x token budget it is best on all four suites and raises macro accuracy from 76.5 (GUARD) to 77.5 (paired 95% CI [+0.1,+1.9]), with family aggregation preventing duplicated descendants from dominating the vote.
- **Inference Scaling (2612.27736)** - stages prefix exploration, scores prefixes by base completions, prunes mid-way and keeps one complete response; it beats Best-of-N, Beam Search and Suffix MH on accuracy and compute across seven benchmarks and 1.5B-35B models, matches same-start RL without weight updates, and gains up to 18.3 points on competition math from internal signals alone.
- **From Base Rollouts to RL Reasoning (2609.01274)** - RL default-policy curves are often recoverable as budgeted search paths over the base model, N_Base ~ alpha N_RL^beta, with 3.41 points transfer error on Qwen2.5-7B. The qualified reading is that much of RL's gain is sampling efficiency toward what base search can already reach.

## Synthesis

The four mechanisms are complementary layers of one policy: *what to count* (semantic coverage, not text branches), *where to expand* (high dispersion, high counterfactual influence), *how to score* (complete-the-prefix with the verifier), and *when to stop* (family-robust confidence). Each paper reports a large efficiency gain and a smaller accuracy gain, which is the signature of a better allocation rather than a better generator. The budgeted-search analysis ties it back to training: if search and RL move the same operating curve, then better search is a cheaper substitute for RL - especially for a model too small to RL.

## Applicability to Rebar

Rebar's plan loop is already a bounded search over tool calls (max 3 chain steps, max 4-8 fact hops). The transferable pieces, in order:
1. **Dedupe by semantic state, not by text** (2611.22301): two plans that resolve the same question with different phrasing should share a retry count. Rebar's plan ledger can key on (goal, resolved slots, pending slots).
2. **Branch by counterfactual influence** (2612.21581): when a step fails, retry the step whose alternative changes the answer distribution most, not the most recent or the most uncertain one. With deterministic tools this is measurable by replay.
3. **Allocate by dispersion** (2610.22858): if several candidate calls from a state are near-identical, one expansion is enough; spend the saved budget on a different state.
4. **Score prefixes by completion** (2612.27736): the plan compiler's resolved-fraction is a prefix score; use it to prune before executing a whole branch.

## Expected gain / risk

- Gain: medium - fewer wasted retries and calls; the accuracy gain is likely small but the work gain is real.
- Risk: these methods are designed for large models with many samples; at 3M the candidate diversity may be too low for dispersion to be informative (all siblings identical).
- Risk: counterfactual probing costs extra calls; cap it at the existing retry budget.
- Risk: MCTS-style machinery is overkill for a 3-step plan; take the bookkeeping ideas, not the tree.

## Open questions

- What is the semantic-state duplication rate among Rebar's retried plans?
- Does counterfactual influence at a failed step predict which retry succeeds?
- Can the plan compiler score a partial plan well enough to prune before execution?
