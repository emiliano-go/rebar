# 01 - Spend reasoning compute on selection and allocation, not on more votes

**Confidence:** high (multiple controlled studies plus theory)
**Promise for Rebar:** high - it decides how the reasoning organ should spend its steps

## Claim

When the policy is weak, additional test-time compute pays off through *how candidates are chosen and where
compute goes*, not through a fixed number of samples. Plain majority voting is not a safe default: it can be
worse than a single sample, its optimal stopping point is far earlier than the usual fixed budget, and its
threshold for set-valued outputs is not one half. Verifier-guided selection, adaptive stopping and marginal-gain
allocation each recover most of the benefit at a fraction of the cost.

## Cross-paper evidence

- **Verification Beats Voting, If the Verifier Is Stronger (2611.38395)** - the best of four sampled answers
  already beats majority vote by 6/12/18 points on GSM8K/MATH-500/JEEBench for small open models; a checker-based
  selection adds +5.0/+5.9/+3.5 over maj@4. The checker, not the aggregation rule, is what pays.
- **First-to-Repeat Sampling (2612.08857)** - stopping at the first repeated answer needs no threshold, confidence
  or training. Across 15 benchmarks and 8 models (4B-120B) it stops after 2.64 rollouts and recovers 79.5% of the
  gain of 64-vote majority at 4% of its cost; majority with three rollouts captures only 48%, because F2R
  reallocates samples from settled questions to unsettled ones. Stopping at the 5th repeat matches 64-vote
  majority with 11% of the rollouts.
- **When can repeated queries dominate a single query? (2612.29194)** - with only average competence across
  questions, separate majority votes can amplify errors and do worse than one query per question. A procedure
  dominates the single-query baseline iff its expected predictions scale the unknown response means by a common
  factor of at least one. Under fixed odd caps a closed-form randomized aggregation is uniformly optimal among
  dominating rules; under a total budget no dominating procedure improves for B<=2n, and a two-stage allocation to
  the most consistent questions is near-optimal.
- **Where Should the Next Sample Go? (2612.10487)** - a three-feature marginal-gain predictor (sample count, vote
  margin, whether the latest answer agrees) plus a token-cost forecast reaches matched accuracy with 29.8% fewer
  tokens than uniform sampling and 12.7-24.9% fewer than five adaptive baselines across 24 transfer targets. A
  ten-feature predictor with *lower squared error* needs more tokens at 20 of 24 targets: prediction error is the
  wrong criterion for an allocator.
- **Sample Frequencies Are Not Probabilities (2612.13423)** - for set-valued outputs the usual 1/2 frequency
  threshold is wrong: the F1-optimal threshold is below one half in 192 of 246 model-dataset cells, because sample
  frequency is not correctness probability. A label-free self-consistent threshold beats a grid search on ten
  labelled examples by +0.013 F1; aggregation buys precision, not recall (precision rose in 170 of 174 NER cells
  and all 89 real-world cells while recall stayed flat).
- **Inference Scaling (2612.27736)** - staged prefix exploration scored by base completions, pruned mid-way and
  keeping one complete response, beats Best-of-N, Beam Search and Suffix MH on accuracy and compute across seven
  benchmarks and 1.5B-35B models, matches same-start RL without weight updates, and gains up to 18.3 points on
  competition math from internal signals alone.
- **One Model, Two Verdicts (2612.19439)** - with answer-only outputs GRPO collapses to one answer per problem
  (pass@1 .025->.117) while the base wins from k=18; with a reasoning prompt the same recipe lifts the whole curve
  (pass@1 .166->.422, pass@1024 .743->.862). What differs is how a sample is spent: the reasoning policy searches
  within a sample and answers after a verified hit.
- **Budget-Distribution RL (2612.18022)** - GRPO improves pass@1 in all nine math pairs but can lower large-budget
  coverage (Qwen3-4B BeyondAIME: pass@1 4.0->9.4, pass@4096 65.0->55.0). The deployed budget, not pass@1, is the
  quantity to optimize and report.

## Synthesis

The results line up into a spending order. First, stop early when the answer distribution is settled - the first
repeat is nearly free and captures most of a 64-vote budget. Second, when it is not settled, spend the next sample
where its expected *signed* contribution is highest, not where the vote is closest. Third, use the strongest
available verifier to decide among candidates, because four verified samples can beat sixty-four votes. Fourth,
never assume that more samples dominate: they do so only under conditions on the unknown correctness
probabilities that a weak policy does not satisfy.

## Applicability to Rebar

- Rebar already measured this on the composed probe: self-consistency voting added +0 to +2 over argmax (81/133
  vs 79/133 on arm2; 85 vs 83 on arm4b) and stayed opt-in. The literature explains the null: a 3M byte arm is
  sharply peaked, so the first repeat arrives immediately (F2R would stop at 2), and the vote mostly duplicates
  the same wrong answer.
- The reasoning organ should therefore expose (a) a *stop* decision, (b) a *verify* decision and (c) a *retry with
  a different call* decision - the shape the checked plan policy already has - rather than a sample-count knob.
- For set-valued outputs (facts, lists of files, selected evidence), do not use 1/2 as the keep threshold. The
  label-free threshold of 2612.13423 is directly implementable and improves precision.
- Allocate retries by *plan unresolved fraction*, not by vote margin: the margin is computable only after samples
  exist, while the plan score is available before.
- Evaluate at the deployed budget (1-5 attempts) and report pass@k as well; a pass@1 gain that lowers coverage is
  a regression for an agent that retries.

## Expected gain / risk

- Gain: moderate on accuracy, large on work (fewer decoder calls and tool turns for the same answers).
- Risk: early stopping locks in a wrong first repeat. Gate the stop on the verifier, not on agreement alone.
- Risk: an allocation predictor can look better by squared error and allocate worse; evaluate the allocation, not
  the predictor.
- Risk: at 3M the sample distribution may be so peaked that no selector has anything to choose; measure pass@N
  first to know whether selection is even possible.

## Open questions

- What is Rebar's pass@16 on the composed probe and BFCL subset, per slice? If pass@16 is close to pass@1, no
  selector can help.
- How many distinct answers does the arm produce across 16 samples (the peakedness F2R relies on)?
- Does a verifier-gated first-repeat rule beat both greedy and 5-vote majority on the 133-case probe?
