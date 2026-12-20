# 08 - Revising and stopping are small learned policies, and imitation teaches them better than outcome RL

**Confidence:** medium-high (large multi-lineage study + two frozen-backbone head methods + probe study)
**Promise for Rebar:** high - these are exactly the heads a 3M model can afford

## Claim

Whether to continue, revise, redirect or stop is a decision policy that can be separated from generation, attached
to a frozen model, and trained with a very small head. What teaches the *when* is imitation of state-dependent
choices; outcome-reward RL mostly shifts how often the model revises, not whether it revises when it pays. A
linear stop probe on latent states and a decision-token head over a few operators are enough to cut compute with
bounded accuracy loss.

## Cross-paper evidence

- **Do Reasoning Models Learn When to Revise, or Only How Often? (2612.21468)** - 45 stage evaluations over six
  lineages up to 32B. Decomposing revision log-odds into shift (rate), sharpen (scale) and split (separating flawed
  from sound states), only a split is learning *when*. Every imitation stage (SFT or distillation) produces a
  substantial split, raising error discrimination by 1.4-3.7x. Preference optimization does not further separate
  silent errors the text leaves unflagged. Outcome-reward stages reach at most 1.28x and trail imitation on every
  lineage that includes both; RL from a base model moves the propensity toward high-value states a tenth as far as
  SFT. The explanation is habit: after imitation a skipped check is caught later, so outcome reward no longer
  carries a signal about *when*. Adjustments that read no new state information cannot beat the best constant
  revision rate.
- **SteerNavy (2612.21529)** - pairs a fixed LLM executor with a small (2B) navigator that reads the visible history
  and outputs either Accept or Repair plus guidance. A verifier labels outcomes as correct stop, repair success,
  false stop or missed stop, and an adaptive data loop upweights the dominant failure. It beats prompting,
  refinement, test-time search and workflow-learning baselines on math, code and tool use, with a better
  performance-inference cost trade-off, and transfers across executor models.
- **SeDER (2612.00480)** - a decision-token head selectively intervenes at uncertain reasoning transitions, trained
  on counterfactual alternatives derived from the base model's own successful rollouts (compatibility with a
  successful continuation plus stability under short stochastic rollouts), plus a stopping head. The base model
  stays frozen and there is no stronger teacher, separate PRM or RL. On R1-Distill-Qwen-1.5B/7B it has the
  highest accuracy across benchmarks while substantially reducing reasoning length.
- **LiTe (2612.12575)** - a logistic probe with d+1 parameters on a frozen latent-CoT model cuts 30% of latent
  steps on average (up to 73%) with 0.31 points average accuracy loss across 20 models, beating methods that
  retrain the backbone in tens of GPU-hours.
- **SC2SE (2612.03069)** - with the model frozen and no ground-truth feedback, four agents turn stepwise
  correction experience into a reusable skill library; mean initial accuracy is 4.0 points higher and after
  correction 11.2 points above the best baseline across four LLMs and five math datasets.
- **Kerf (2612.19764)** - a paired evaluation of early stopping on R1-Distill-Qwen-7B: stopping turned 10 wrong
  answers into right ones and 2 right into wrong (correct 68 -> 76), and latency fell from 41.90 s to 32.74 s. But
  swapping the proposed stops between two traces of the same question showed each trace's own stop was 0.78 points
  *worse* on average than the swapped assignment (95% CI [-3.91, 2.34]): the detector's per-trace assignment carries
  little information. Separate choices beat the best shared assignment by 1 (observed budget) to 8 (original
  budgets) correct answers, and the answer limit was reached in 1,042 of 1,055 records.

## Synthesis

The consistent picture is that revision is a *state-dependent classification*, and its bottleneck is the quality of the state representation and the labels, not the size of the policy. Imitation supplies labels that separate flawed from sound states; outcome reward supplies only a rate. That is why a d+1 probe or a small decision head can match or beat trained backbones - they are trained on the right labels. Kerf's negative assignment result is the caution: a detector that fires at plausible times is not the same as one that fires at the *right* times, and only the paired swap design can tell.

## Applicability to Rebar

- Rebar's plan loop already has accept/repair/stop decisions in rules form. The evidence supports adding a tiny learned head only where the rules cannot separate states, and training it by imitation on logged turns (accept, repair with a different call, stop with a question), not by RL.
- A d+1 linear stop probe on the decoder hidden state is the cheapest possible head; it is worth trying on the trace arm before any recurrent depth.
- The four outcome labels (correct stop, repair success, false stop, missed stop) are computable deterministically from Rebar's tool results, so the navigator's training signal needs no judge.
- Keep the generator frozen and the head interpretable; a decision head that can only select among typed actions is auditable.

## Expected gain / risk

- Gain: medium on accuracy, high on latency/work; a stop head is low risk.
- Risk: a stop head trained on reference step counts learns to mimic the reference's length, not the model's readiness; validate on a held-out split of problems with different reference lengths.
- Risk: at 3M the hidden state may not linearly encode readiness at all (LiTe is on 1B-3B models). The null is cheap to measure and should be reported.
- Risk: false stops - gate the head with the exact verifier before it can terminate a turn.

## Open questions

- Does Rebar's decoder hidden state linearly predict "answer is final" at 3M parameters?
- Can the accept/repair/stop head be trained from the plan ledger's own logs without new labels?
- Does per-turn stop assignment matter more than the shared budget, as Kerf suggests?

## Note on the tiny CPU experiment

The arithmetic run in this scan separates a direct-answer arm from a CoT arm and measures greedy, pass@16, majority@16
and verifier@16. It is a coarse version of the same question - whether a selection/stopping policy can extract
value that the generator alone does not - and treats the verifier as an oracle head. Its table and caveats are in
finding 01's `experiments.md`.
