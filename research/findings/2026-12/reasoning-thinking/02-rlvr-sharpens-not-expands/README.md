# 02 - RLVR sharpens what the base model can already sample; it does not reliably expand it

**Confidence:** high (multiple independent groups, exact baselines, large-sample pass@k)
**Promise for Rebar:** very high - it says not to expect reasoning to appear from an RL loop at 3M parameters

## Claim

Reinforcement learning from verifiable rewards raises pass@1 mostly by re-weighting the base policy's existing
samples toward correct ones. It can lower pass@k coverage at large k, its gains often correspond to a base model
spending more search, and it cannot fix behavior the base never samples: a group-relative learner receives no
gradient on a prompt until a rollout group is mixed. At small scale, run-to-run variance and zero-variance groups
dominate the reported mean.

## Cross-paper evidence

- **One Model, Two Verdicts (2612.19439)** - Qwen3-0.6B on Countdown with exact target-blind chance curves,
  n=2048, simultaneous bands and seeds as replicates. Answer-only GRPO: pass@1 .025->.117, but the base is certified
  ahead from k=18 in every seed and checkpoint. Reasoning-prompt GRPO: pass@1 .166->.422 and pass@1024 .743->.862,
  certified ahead at every k up to 1024. The difference is how a sample is spent (the reasoning policy searches
  inside a sample and answers after a verified hit), not more underlying capability.
- **Budget-Distribution RL (2612.18022)** - GRPO improves pass@1 in all nine math model-benchmark pairs yet solves
  fewer problems at the largest evaluated budget in some: Qwen3-4B BeyondAIME pass@1 4.0->9.4 while pass@4096
  65.0->55.0. A budget-aware objective reaches pass@1 9.6 and pass@4096 83.0.
- **From Base Rollouts to RL Reasoning (2609.01274)** - RL default-policy curves are often recoverable as budgeted
  search paths over the base model, N_Base ~ alpha N_RL^beta, with 3.41 points transfer error on Qwen2.5-7B
  (3.07 +/- 0.39 replicated) and 3.28-4.87 on ten models across four families. The qualified reading is that much
  of the RL gain is sampling efficiency toward operating points the base can already reach under search.
- **What Verified RL Cannot See (2612.11691)** - until a prompt's rollout group is mixed (some rewarded, some
  not), a group-relative learner's run is distributionally identical to one with no verifier on that prompt, true
  or wrong key. An answer of probability p that other prompts do not move needs about 1/p visits to recover,
  against log(1/p) for imitation. After distillation on wrong demonstrations, RL on true answers leaves the
  student 12.4 points behind a randomized control and 7.1-12.7 below the base model where the base always solved
  the prompt.
- **When the Loop Closes (2612.11854)** - seven single-turn RLVR formulations sharing one anchor, reward stack and
  budget: none improves over its SFT initialization beyond seed noise. Importance ratios degenerate to unity,
  within-group reward variance collapses early, and the dominant evaluation failures (multi-turn trajectory
  pathologies) never occur in single-turn rollouts. Executing the tool loop in the rollout lifts a 2B anchor from
  4.3% to 58.7% completed trajectories.
- **What Standard Evaluation Misses in Small-Model RLVR (2612.04560)** - 30 Countdown runs of Qwen2.5-1.5B across
  PPO/GRPO/DAPO: mean accuracy rose from below 5% to 36.9-40.4%, but runs of one method differed by up to 52
  points, 18 runs shortened early and averaged 26 points lower, and 22 of 30 checkpoints solved fewer MATH-500
  problems within 64 attempts than the base in any of five sampling runs. Strict GSM8K gains were formatting.
- **APEX offline RLVR (2612.28864)** - the recoverable offline target is the accuracy-optimal reference projection;
  the finite-sample bound scales as 1/[Nq(1-q)] and the strongest signal comes from rollout groups that contain
  both correct and incorrect responses - the same mixed-group condition.
- **Beyond Chance: Within-Task Forgetting (2612.11064)** - forgetting inside one RLVR run is real at the default
  learning rate, builds mostly after accuracy plateaus, and grows with update-noise variance; a KL penalty reduces
  it but reduces further learning as much.

## Synthesis

The papers converge on a two-regime picture. Below the base model's reachable set, RLVR is a no-op or a
sharpener that may shrink coverage; above it, RLVR can expand - but the evidence for expansion is confounded by
sampling efficiency and by formats. The practical implication for a small model is to first *measure* pass@k and
the mixed-group rate; only then decide between RL, SFT and search. The exact pass@k baselines are what make the
sharpening claim credible where earlier comparisons lacked them.

## Applicability to Rebar

- Measure pass@N on the composed probe and BFCL subset before any RL. Rebar's 3M arm is likely to sit in the
  sharpening regime: a small support and a very peaked distribution.
- GRPO at Rebar scale will mostly see all-fail groups. Compute the zero-variance group fraction on a pilot; if it
  is above ~50% (2612.22800 saw 70% at 1.5B), RL has almost no signal and SFT/verification is the better spend.
- Do not use RL to teach *when* to verify or revise: outcome reward mostly shifts revision rate, while imitation
  produces the discrimination (finding 08).
- Report pass@k and the deployed-budget number, not pass@1 alone; a pass@1 gain with lower coverage is a
  regression for an agent that retries.
- Within-run forgetting argues for short runs, early stopping at the plateau, and group-budget reallocation.

## Expected gain / risk

- Gain: high decision value; avoids a months-long RL detour.
- Risk: a small RL run can look positive on one seed and be noise (52-point spread at 1.5B); with 3M the spread
  is likely larger. Require >=5 seeds and paired tests.
- Risk: RLVR can make traces less reliable while task accuracy rises; gate with the battery and abstention suites.

## Open questions

- Rebar's pass@16 / pass@1 ratio per benchmark?
- Zero-variance group fraction at Rebar's group size?
- Is any Rebar failure mode absent from single-turn rollouts (multi-turn state, stale observations)?
