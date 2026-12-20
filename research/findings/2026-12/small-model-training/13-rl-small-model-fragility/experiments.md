# Experiments for 13-rl-small-model-fragility

## Goal
Decide whether any RL recipe improves Rebar's tool-call behavior beyond a format-only baseline, at 3M.

## Design
- Factor: objective `O in {none, outcome-only, process-only, format-only control}`.
- Factor: dataset difficulty `D in {easy-only, full}`.
- Fixed: SFT initialization, rollouts, seeds (>=5), evaluation items.
- Primary: BFCL v3 overall (official), pass@8.
- Secondary: JSON validity, argument exact match, response length, run-to-run spread.

## Procedure
1. SFT the base model to a fixed checkpoint.
2. Run the 8 arms (4 objectives x 2 difficulty) x 5 seeds.
3. Evaluate pass@1 and pass@8, plus a format-only control that gets the same token budget of format demonstrations without RL.
4. Report the distribution across seeds, not the best run; compute the minimum detectable effect.

## Controls and leakage checks
- The format-only control is mandatory: if it matches RL, the RL gain is formatting.
- Held-out tool schemas (not just held-out calls) to test schema generalization.
- Check for reward hacking: inspect samples with high reward and low validity.
- Same decoding for all arms.

## Cheap CPU pre-check (feasible now)
The evaluation critique can be reproduced with saved rollouts: compute pass@1 vs pass@8 on the base model and on any available RL checkpoint. If pass@1 rises while pass@8 falls, the checkpoint has narrowed rather than improved, which is the 2612.04560 pattern. This is arithmetic on existing logs, no training.

## Expected outcome
At 3M, expect the format-only control to capture most or all of the gain, and expect easy-only to match or beat full. A process-reward gain beyond format would be surprising and worth reporting; a null would redirect effort to grammar-constrained decoding and the verifier.
