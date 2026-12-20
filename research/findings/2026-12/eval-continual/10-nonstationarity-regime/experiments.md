# Experiments - Non-stationarity regime

## E1 (executed, CPU) - passive vs active shift with stale context

- Two-armed bandit with a change point every 40 steps. Passive arm: reward
  probabilities change independently of the agent. Active arm: the environment
  flips its preference against the agent's last choice with probability q.
- Policies: win-stay, change-detection (CUSUM-like), and an oracle that knows the
  change. Report cumulative regret over 2,000 steps, averaged over 500 seeds.
- Expected result (2612.16519): win-stay is competitive in the passive arm and
  loses to a simple reactive heuristic in the active arm; the ranking of policies
  flips between regimes.
- Decision rule: a continual organ must be reported on both arms; a win on the
  passive arm alone is not evidence for deployment.

## E2 (executed, CPU) - stale-context ablation

- A sequence model (or a simple context-window heuristic) solves a task that
  changes at a known point. Compare keeping the pre-change history versus
  deleting it after the change.
- Report the accuracy dip after the change and the recovery time.
- Decision rule: a nonzero dip is negative transfer; report it separately from
  end-state accuracy.

## E3 (plan) - memory rank monitor

- During a long ingestion stream, log the singular-value spectrum of the fast-
  weight state every 100 writes, plus write norm and forgetting gate.
- Flag collapse when effective rank falls below half its initial value while loss
  is flat.
- Decision rule (2612.29065): loss alone cannot certify health; rank is the
  cheap detector.
