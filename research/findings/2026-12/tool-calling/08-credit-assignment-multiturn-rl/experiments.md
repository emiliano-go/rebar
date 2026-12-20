# Experiments - 08 credit assignment for multi-turn tool RL

## E1 (CPU-only, run now): power analysis - how many BFCL cases are needed?
Using the normal approximation for a two-sided 5% test with 80% power:

```
python3 - <<'PY'
import math
def n_for(p,d):
    return math.ceil(2*(1.959964+0.841621)**2*p*(1-p)/d**2)
for p in (0.24,0.5):
    for d in (0.01,0.02,0.05,0.10):
        print(p,d,n_for(p,d))
PY
```

Results: at p=0.24, detecting +1 pp needs ~28,633 cases/arm, +2 pp ~7,159, +5 pp ~1,146, +10 pp ~287. At n=400 the Wilson 95% interval for p=0.24 is [0.201,0.284] - an **8.3 pp** width.

Implication: most 1-3 pp claims in this literature (and most Rebar A/B tests at n=400) are underpowered. Use paired designs, many seeds, or full official splits; do not interpret a 2 pp move from 400 cases.

## E2 (CPU-only, feasible now): segment credit decomposition
On saved multi-turn logs, tag each token span as `tool_call` vs `summary_text` (Rebar's renderer already separates them) and compute the share of the trajectory reward that would be broadcast to tool tokens under a trajectory-level advantage. Metric: gradient mass on tool decisions vs summary tokens. Baseline prediction from 2609.29050: summary spans dominate by length, so the tool-decision gradient is diluted. This is a measurement, not a training run.

## E3 (harness, needs training): multi-turn vs single-turn rollout ablation
If Rebar trains any adapter: two arms with identical data and budget, single-turn rollouts vs multi-turn rollouts with segment-locked advantages. Metrics: BFCL multi-turn, tau2 pass^1, loop-terminated tasks, abstention regression suite (finding 04). Controls: same anchor, seed count >=3, environment fingerprint per run, paired statistics.
Prediction from 2612.11854: single-turn RLVR moves nothing; multi-turn rollouts are what close the loop.

## E4 (harness): critical-state selection
Instrument multi-turn runs, label turns where the action (ask/execute/retrieve/decline) flips the outcome, and compare training at selected vs random turns. Prediction from 2609.24985: selected turns gain ~14 pp on missing-function, random turns flat.
