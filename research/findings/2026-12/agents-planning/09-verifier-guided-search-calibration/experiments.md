# Experiments - 09 verifier-guided search

## E1 (CPU-only, run now): when does step-level beam beat plain sampling + outcome selection?

Goal: check the phase transition on a toy before trusting either search design.

Model: `L` steps per trajectory; each step has a true value ~ N(0,1); a verifier scores a prefix with the true cumulative value plus Gaussian noise `sv`; the final outcome verifier has noise `so`. Beam keeps the top `b` prefixes at each step. The flat baseline draws `n` complete trajectories and selects by the outcome verifier. Metric: probability of selecting the true best trajectory, over 1,500-3,000 trials.

```
python3 - <<'PY'
import random
random.seed(8)
def trial(L, sv, so, n, b, T=1500):
    beam_ok=flat_ok=0
    for _ in range(T):
        cands=[[random.gauss(0,1) for _ in range(L)] for _ in range(n)]
        totals=[sum(v) for v in cands]
        best=max(range(n), key=lambda i: totals[i])
        alive=list(range(n))
        for step in range(L):
            alive.sort(key=lambda i: -(sum(cands[i][:step+1]) + sum(random.gauss(0,sv) for _ in range(step+1))))
            if step<L-1: alive=alive[:b]
        beam_ok += max(alive, key=lambda i: totals[i]+random.gauss(0,so))==best
        flat_ok += max(range(n), key=lambda i: totals[i]+random.gauss(0,so))==best
    return beam_ok/T, flat_ok/T
for L,sv in ((2,0.5),(8,0.5)):
    print(f'L={L} sv={sv} n=8 b=2:', ['%.3f'%x for x in trial(L,sv,1.0,8,2)])
for sv,so in ((0.25,2.0),(1.0,1.0)):
    print(f'L=4 sv={sv} so={so} n=32 b=8:', ['%.3f'%x for x in trial(4,sv,so,32,8)])
PY
```

Observed output:

```
L=2 sv=0.5 n=8 b=2: ['0.499', '0.559']
L=8 sv=0.5 n=8 b=2: ['0.378', '0.730']
L=4 sv=0.25 so=2.0 n=32 b=8: ['0.333', '0.299']
L=4 sv=1.0 so=1.0 n=32 b=8: ['0.391', '0.552']
```

Reading: step-level beam loses to plain sampling at equal samples in almost every regime, and the loss grows with horizon (L=8: 0.378 vs 0.730). It wins only when the step verifier is much sharper than the outcome verifier *and* the beam is wide (0.333 vs 0.299). This is GRACE's phase transition in a toy: fine-grained verification pays only in the high-budget, high-step-accuracy regime. For Rebar, use beam only where a deterministic organ can score the step.

## E2 (harness, needs Rebar model): verifier-tier ablation

Data: LME + BFCL non-live/multi-turn.

Arms:
- A0: greedy / single sample.
- A1: self-consistency majority vote (n=8).
- A2: A1 + deterministic argument/schema checks as a hard filter.
- A3: A2 + calibrated model score as a soft tie-breaker.
- A4: stochastic verifier-guided resampling (VGSC-style) with the same budget.

Metrics: accuracy, pass@k, unique-answer rate (diversity), verifier calls, tokens, and calibration (Brier/ECE) of the model score.

Predictions: A2 is the free win; A3 helps only if calibration is decent; A4 should beat beam at equal budget if the learned verifier is noisy. If A3 hurts, the verifier is not calibrated enough and should stay a tie-breaker.

## E3 (analysis, CPU-only): verifier calibration from logged scores

Collect (score, correct) pairs from existing runs. Report reliability diagram, ECE, Brier, and AUC. If AUC < 0.6, do not use the score to prune; if 0.6-0.75, use it only for soft weighting; above 0.8, a two-threshold policy (When to Trust) is admissible. This decides the verifier tier without training anything.

## E4 (analysis): granularity audit

For each step type in Rebar's loop, mark whether a deterministic check exists (schema, types, required args, postcondition) or not. Fine-grained verification is only admissible on the marked steps. Report the fraction of steps that are checkable; that fraction is the ceiling on GRACE-style adaptive granularity.
