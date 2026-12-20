# Experiments - 13 world models for agent planning

## E1 (CPU-only, run now): point predictions vs calibrated uncertainty in search

Goal: check CALICO's mechanism on a toy before adding uncertainty plumbing.

Model: choose among K candidate plans. True returns ~ N(0,1). Each candidate's predictor has its own error scale drawn from {0.5, 1.0, 2.0} (heterogeneous experts). The point policy picks the highest predicted mean; the calibrated policy picks the highest lower-confidence score `mean - lambda * sigma` with `lambda=1`. Report regret against the true best and the rate at which the selected plan has negative true return (a failure). 8,000 trials.

```
python3 - <<'PY'
import random
random.seed(9)
def run(K, lam, T=8000):
    rp=rc=fp=fc=0
    for _ in range(T):
        sig=[random.choice([0.5,1.0,2.0]) for _ in range(K)]
        v=[random.gauss(0,1) for _ in range(K)]
        m=[v[i]+random.gauss(0,sig[i]) for i in range(K)]
        best=max(v)
        ip=max(range(K), key=lambda i: m[i])
        ic=max(range(K), key=lambda i: m[i]-lam*sig[i])
        rp+=best-v[ip]; rc+=best-v[ic]
        fp+= v[ip]<0; fc+= v[ic]<0
    return rp/T, rc/T, fp/T, fc/T
for K in (8,16,64):
    a,b,fa,fb=run(K,1.0)
    print(f'K={K:2d}: regret point {a:.3f} risk-aware {b:.3f} | failure point {fa:.3f} risk-aware {fb:.3f}')
PY
```

Observed output:

```
K= 8: regret point 0.569 risk-aware 0.454 | failure point 0.169 risk-aware 0.120
K=16: regret point 0.807 risk-aware 0.582 | failure point 0.159 risk-aware 0.087
K=64: regret point 1.305 risk-aware 0.947 | failure point 0.149 risk-aware 0.083
```

Reading: with heterogeneous uncertainty, penalising uncertain candidates cuts regret by 20-28% and the failure rate by 29-47%, and the gain grows with K. With *homoscedastic* noise the same penalty changes nothing (the penalty is constant across candidates), which is the honest boundary: calibration matters when candidates differ in uncertainty, exactly CALICO's composed-experts setting.

## E2 (harness, needs Rebar model): decision-effect judge

Train or rule-code a classifier for plan steps: CRITICAL (changes external state, irreversible), EXPLORATORY (read-only, informative), NOISY (low expected information). Measure agreement with human labels on 200 steps, then use it to gate actions (require confirmation for CRITICAL, allow cheap parallelism for EXPLORATORY, skip/re-route NOISY). Metrics: BFCL, LME, wasted calls, turns. Prediction from AEWM: fewer turns and higher success when NOISY steps are skipped.

## E3 (harness, needs Rebar model): selective imagination budget

On a small candidate-plan task, sweep the number of imagined candidates (0, 2, 8, 32) with a fixed total token budget, comparing imagination against simply sampling more real candidates. Prediction from Tiresias: a shortlist-then-imagine allocation beats uniform imagination, and imagination saturates. If real sampling catches up at equal cost, do not build the predictor.

## E4 (analysis, CPU-only): calibration audit of organ predictions

For each organ that predicts anything (match score, confidence, expected value), bin predictions and plot observed correctness. Report ECE and the optimism at the top bin. If the top bin is overconfident, any search over organ scores needs the CALICO correction before it can be trusted.
