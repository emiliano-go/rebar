# 05 - Tool-use RL only works on multi-turn rollouts

**Confidence:** high (one fully instrumented null result + one scaling law across 1.3M-85M models + one small-model study)
**Promise for Rebar:** very high for BFCL - it says where the BFCL points are *not*.

## Claim

Single-turn RL with verifiable rewards on tool-use agents is a no-op for small models: the reward only
sees the final answer of one call, while the failures that dominate evaluation are multi-turn
trajectory pathologies (redundant reload loops, wrong state, turn-budget exhaustion). Executing the
whole tool loop inside the rollout - so the same reward observes complete trajectories - is what moves
the number. Complementarily, outcome-reward RL can only reinforce behaviors the policy already samples
successfully, so the pre-RL policy must be good enough to succeed sometimes.

## Cross-paper evidence

- **When the Loop Closes (2612.11854)** - controlled null result across seven RLVR objective
  formulations (token-, sequence-, chunk-, multi-objective-level ratios) sharing one anchor checkpoint,
  reward stack and budget: "no formulation improves over its SFT initialization beyond seed noise."
  Diagnostics: on-policy importance ratios degenerate to unity; within-group reward variance collapses
  early; the dominant eval failures never occur inside single-turn rollouts, so the reward is blind
  to them. Raising rollout entropy extends the gradient-alive window but changes nothing - "the
  bottleneck is information, not exploration." Executing the tool loop during rollout repairs it:
  the 2B SFT anchor goes from 4.3% to 58.7% completed trajectories under multi-turn GRPO
  (p=4.5e-129, n=3 seeds), matching a 4B SFT agent at half the parameters; grounded finals rise
  3.7% -> 56.0%. Gains concentrate pre-saturation: 48 of 52 points land by step 25, and
  post-saturation steps "neither help nor preserve the peak". Per-turn vs per-trajectory credit is
  secondary (p=.086). Two infrastructure issues each moved scores 10-14 points before forensics.
- **RL Can Only Reinforce What It Sees Succeed (2611.26084)** - in a controlled puzzle world with a
  Bayesian player, whether a run learns a rare correct action is predicted *before training* by one
  count: the expected number of groups of attempts in which the action wins. About 35 such groups give
  even odds; the count holds for group sizes 4-256, across learning rates, optimizers, GRPO variants
  and model sizes 1.3M-85M parameters. "RL turns hedging into decisions ... But RL can only reinforce
  what it sees succeed."
- **How Much Can SLMs Learn on the Job (2612.28037)** - on 1,200 multi-turn BFCL-tool tasks, continual
  LoRA gave the largest gains (practice +29 to +49 points; probe +34 to +56), but gains shrank sharply on
  BFCL itself (a few points; multi-turn base +4.5 to +9 under judging, often not significant after
  correction). Fine-tuning on expert answers taught every model to call tools when none fits and cost
  a reasoning model other skills. A model that can already succeed gained no less on BFCL multi-turn
  from its own successes than from expert answers.

## Synthesis

Three papers say the same thing from different sides: the learning signal must cover the object you
care about (whole trajectories, not single calls), and it can only amplify what is already reachable.
For a small model, the practical order is: (1) SFT on complete multi-turn trajectories until success
is non-negligible, (2) multi-turn rollout RL with outcome rewards, (3) stop at saturation.

## Applicability to Rebar

- BFCL v3 overall 23.96% is dominated by multi-turn and irrelevance categories. The evidence says:
  do not expect single-turn RLVR or more single-turn SFT to move it. Train and evaluate on complete
  multi-turn rollouts with the BFCL checker in the loop.
- The "35 winning groups" rule is a planning number for Rebar at 3.08M: before RL, measure how often
  the correct tool sequence is sampled at all; if it is rare, RL will not find it and SFT/rejection
  sampling is the only route.
- The 48/52-points-by-step-25 result argues for early stopping on a held-out BFCL slice, and the 10-14
  point infrastructure effects argue for forensics before believing any gain.
- The over-calling side effect (finding 06) must be monitored on BFCL irrelevance during any tool LoRA.

## Expected gain / risk

- Gain: large (tens of points) on multi-turn completion metrics when rollouts are multi-turn; a few
  points on BFCL proper.
- Risk: multi-turn rollout infrastructure is expensive (tool simulators, state checking); reward
  hacking can appear when the loop is executed; gains may saturate early.
- Risk: RL can only reinforce what it samples - with a 3.08M model, the success rate may be so low that
  no group ever wins. Then the bottleneck is SFT data quality, not RL.

## Open questions
- What is Rebar's expected number of winning groups on BFCL multi-turn before RL? (Needs measurement.)
- Does the 35-group threshold hold when the tool environment is stochastic (BFCL's simulated user)?
