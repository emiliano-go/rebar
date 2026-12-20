# 09 - At tiny scale, baseline shape and seed variance are larger than architecture effects

**Confidence:** high (a 98-run three-seed re-examination, a 30-run RL study, a three-seed BabyLM study, a 935-run hyperparameter recalibration)
**Promise for Rebar:** very high for method - it changes how every Rebar ablation should be run and read.

## Claim

Below roughly 100M parameters, the choice of depth/width within a fixed parameter budget moves validation
loss more than the architecture being compared, random seeds move downstream accuracy more than the
method being compared, and hyperparameter scaling laws calibrated above 59M do not transfer. Most
single-seed "architecture X wins" claims at this scale are not identified. The correct protocol is:
parameter- and shape-matched baselines, at least three seeds, pre-registered metrics, and a report of
run-to-run spread.

## Cross-paper evidence

- **Baseline Shape Decides the Verdict (2609.29397)** - 98 byte-level runs, three seeds, 60K-944K
  parameters. At a 16M-byte budget, parameter-matched transformers span 2.835-3.477 nats/byte purely by
  depth/width choice, a 22.6% span "far larger than any architecture effect we measure at that budget";
  against the best-shaped transformer the routed ternary model's published 22% advantage disappears. At
  130M bytes the routed model does win by 22.2-24.0% over three transformer shapes, but a plain gated
  diagonal SSM beats it by a further 9.1%, and the router puts most of its weight on the recurrent
  pathway - so the gain does not require routing. The ternary penalty is +5.3% for the best transformer,
  +19.5% routed, +28.1% gated SSM, but the transformers keep 11-22% of parameters (positional embeddings)
  in full precision, so the comparison is confounded. A 90/10 full-precision-then-ternary schedule beats
  all-ternary only at a stage-2 learning rate about 10x the pretraining peak; at a conventional
  fine-tuning rate it looks 15.3% worse.
- **What Standard Evaluation Misses in Small-Model RLVR (2612.04560)** - 30 Countdown runs of
  Qwen2.5-1.5B (10 seeds each of PPO, GRPO, DAPO-style). Mean accuracy rises from below 5% to 36.9-40.4%,
  "but runs of one method differed by up to 52 points". 18 runs shortened early and averaged 26 points
  below the others. Strict GSM8K gains of 20-30 points were formatting: flexible accuracy did not rise,
  and a format instruction alone produced a similar strict gain in the base model. 22 of 30 checkpoints
  solved fewer MATH-500 problems within 64 attempts than the base model did in any of five sampling runs.
- **Loop Before You Leap (2611.06206)** - three seeds. The looped 12x4 model beats a 48-layer model by
  5.4 BLiMP at matched inference compute, but the gain over a parameter-matched 12-layer model is about
  one point and remains uncertain; the multimodal BLiMP drop (~3.8 points) is larger than the recurrence
  gain.
- **Does Step Law Transfer below 59M? (2609.27581)** - 29 (N,D) cells, 935 runs, N from 519K to 5M.
  Below 59M the Step Law exponents shift: the N exponent is significantly shallower and the batch-size
  exponent significantly steeper than the published values, while the structural claim that optimal
  batch size is independent of N still holds (p=0.87). The Step Law formula also overestimates the
  optimal learning rate at small scale. Single seed is a stated limitation.

## Synthesis

The four papers measure four different sources of variance - architecture shape, seed/run, multimodal
data change, hyperparameter law - and all four are large relative to the effects typically claimed. This
is not a counsel of despair: 2609.29397 also shows that at a larger budget the architecture effect can
reappear, and 2612.04560 gives a concrete evaluation recipe. It is a counsel of statistics. A 3M model is
squarely in this regime.

## Applicability to Rebar

- Every Rebar ablation (organs, attention, byte interface, loops) must be shape-matched and run with at
  least three seeds; report the per-seed spread and a pre-registered primary metric.
- Do not import Step Law (or any >=59M scaling-law) hyperparameters. Re-tune peak LR and batch at 3M, or
  use a width-invariant parameterization.
- Evaluate LME/BFCL with multiple prompts and pass@k, not one prompt. The RL study shows 66.5% vs 16.1%
  on the same checkpoint depending on prompt.
- Treat differences below ~2 sigma as null. The sibling finding on KD seed stability reaches the same
  conclusion from a different literature.

## Expected gain / risk

- Gain: avoids shipping noise as an improvement, and avoids rejecting real effects because a baseline was badly shaped.
- Risk: three seeds is still few for a 52-point RL spread; use five for RL-style comparisons if budget allows.

## Open questions / contradictions

- 2612.04560 is about RL on a 1.5B model, not pretraining at 3M; the variance magnitude may differ, but the direction (report spread) is general.
- 2609.29397's conclusion that "the routed model's advantage disappears" is budget-specific; at 130M bytes routing did win. Both statements are true and the lesson is that the verdict is budget-dependent.
