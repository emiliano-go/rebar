# Guide with an imperfect verifier stochastically, never deterministically

Status: synthesis of 3 papers + 1 CPU toy experiment.
Themes: planning/search/verification/self-consistency, RL/distillation/self-training.

## Cross-paper findings

1. **Neither generator nor verifier should be optimized alone.** `2611.06606`
   formalizes the tension: verifier-weighted voting keeps diversity but cannot
   steer generation; beam-style verifier search steers but over-concentrates and
   amplifies verifier errors. Its VGSC samples candidate steps from the base model
   and accepts/resamples with two signals (step correctness and future-outcome
   prediction), keeping multiple trajectories for final self-consistency.
   Average accuracy 63.1%, versus 60.7 for the strongest non-VGSC baseline
   (BS+SC-Future) and 59.4 for weighted self-consistency at a similar budget.
2. **Both verifier signals matter.** Removing either step-level or future-outcome
   guidance lowers average accuracy; aggregation choice (product/min/mean) has only
   a small effect. Over-aggressive pruning with a noisy verifier can be worse than
   no pruning - a finding that also appears in `2605.06040`, where novelty-based
   pruning reduces the tree and token cost but needs a reliable novelty estimate.
3. **Multi-stage unanimous verification makes self-generated data usable.**
   `2605.26132` filters self-generated solutions through cycle-consistency,
   factuality and correctness stages, accepting only unanimous judge votes. For
   Qwen3-4B: +16.7 points math (AIME26, HMMT), +11.1 science (GPQA Diamond, HLE),
   +8.3 coding (LCBv5/v6) held-out pass@1; gains also at 0.6B and 8B. Naive
   self-training can hurt; stronger verification beats a simpler correctness prompt.
4. **Search records are training data.** `2609.30936` turns MuZero-like self-play
   search on board games into chains-of-thought containing the preferred decision,
   plausible alternatives, opponent replies and value estimates. Trained only on
   self-play search records, Qwen3-4B-Base rises from 24.1 to 36.6 mean over six
   math benchmarks and from 15% to 45% held-out-game win rate.

## Candidate mechanism for Rebar

**Verifier organ with bounded stochastic acceptance.**

- Two heads: a step verifier (is this step well-formed/correct so far) and a
  future-outcome head (will this prefix admit a successful continuation).
- Combine by rejection-resampling with a bounded acceptance ratio, keeping K
  trajectories; final answer by self-consistency. Do not use deterministic beam
  pruning as the default.
- Cascade: cheap deterministic checks first (Rust type/schema checks, prefix
  executability per `05-retrieve-vs-think-controller`), then the learned heads,
  with unanimous acceptance for data generation.
- Train the verifier on search records from Rebar's own deterministic environments
  (rules, simulators, unit tests), not on model preferences.

Expected effect: **BFCL positive** (argument validity and multi-step plans),
**LME small positive** (answer selection), **risk of over-optimization** if the
verifier is trusted too much. The toy below shows the crossover.

## Executed CPU experiment (E4)

`e4_verifier.py`: 4000 problems, 4 answer identities, generator p(correct)=0.45 and
0.1833 for each distractor; 8 candidates sampled per problem; verifier score is
`1[correct] + N(0, sigma)`; strategies are beam (argmax verifier), weighted vote,
majority (self-consistency), and stochastic resampling with alpha in {2, 5, 10}
then majority.

| verifier noise sigma | beam | w-vote | majority | stoch a=2 | stoch a=5 | stoch a=10 |
|---|---|---|---|---|---|---|
| 0.00 | 0.992 | 0.941 | 0.772 | 0.980 | 0.992 | 0.992 |
| 0.25 | 0.991 | 0.945 | 0.772 | 0.965 | 0.989 | 0.992 |
| 0.50 | 0.936 | 0.913 | 0.772 | 0.929 | 0.942 | 0.941 |
| 0.75 | 0.855 | 0.890 | 0.772 | 0.878 | 0.869 | 0.863 |
| 1.00 | 0.783 | 0.835 | 0.772 | 0.810 | 0.796 | 0.792 |
| 1.50 | 0.673 | 0.731 | 0.772 | 0.710 | 0.685 | 0.678 |
| 2.00 | 0.625 | 0.663 | 0.772 | 0.650 | 0.636 | 0.629 |

Read: with a good verifier, guidance is worth ~+20 points over plain majority; the
crossover is around sigma ~ 0.9, after which plain self-consistency wins. Weighted
vote and moderate stochastic guidance degrade more gracefully than beam. This is
exactly the over-optimization risk the paper warns about, and it argues for
calibrating the verifier before trusting it.
