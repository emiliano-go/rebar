# Experiments - 10 budget as signal and confound

## E1 (CPU-only, run now): break-even deployment mix and accuracy per realised token

Goal: turn the two budget papers into decisions.

(a) A model trained at a cap gains `g` at that budget and loses `l` beyond it. It is worth deploying only if the share `x` of traffic at the training budget satisfies `x*g > (1-x)*l`, i.e. `x > l/(g+l)`. With the reported numbers:

```
python3 - <<'PY'
for name,gain,loss in (('4k-trained',34.8,30.2),('8k-trained',42.4,24.6)):
    print(name,'break-even share at training budget =',round(loss/(gain+loss),3))
rows=[('low advisory 4k',50.13,7485),('low strict 8k',46.96,7940),('high advisory 4k',61.58,18729),
      ('high strict 16k',47.21,16000),('high strict 32k',62.00,31867)]
for n,a,t in rows:
    print(f'{n:18s} {a:5.2f}% / {t/1000:5.2f}k = {a/(t/1000):4.2f} acc per 1k tokens')
PY
```

Observed output:

```
4k-trained break-even share at training budget = 0.465
8k-trained break-even share at training budget = 0.367
low advisory 4k    50.13% /  7.49k = 6.70 acc per 1k tokens
low strict 8k      46.96% /  7.94k = 5.91 acc per 1k tokens
high advisory 4k   61.58% / 18.73k = 3.29 acc per 1k tokens
high strict 16k    47.21% / 16.00k = 2.95 acc per 1k tokens
high strict 32k    62.00% / 31.87k = 1.95 acc per 1k tokens
```

Reading: the 4k-trained model must serve more than 46.5% of traffic at ~4K tokens to beat the base model overall; a Rebar deployment with mostly short tool calls can clear that bar, a long multi-turn deployment cannot. Advisory finishing is 13-17% more accurate per realised token than strict stopping in both archives. These are arithmetic on the papers' reported numbers, not Rebar measurements.

## E2 (harness, needs Rebar model): three-budget evaluation

Run the same checkpoint and cases at 1k, 4k and 16k token budgets. Report accuracy, realised tokens, abstention and truncation for each. Success criterion: no operating point is worse than the base model at the largest budget. This directly catches budget internalization.

## E3 (harness, needs Rebar model): stopping-head calibration

Implement the two-threshold policy in the step guard: stop-confident, stop-hopeless, continue. Calibrate on a validation set for target risks (e.g. 2% false-stop, 5% false-continue). Compare against a fixed cap at matched mean cost. Metrics: accuracy, mean tokens, risk violations, and the fraction of runs that hit the hopeless threshold.

## E4 (analysis, CPU-only): confound audit of existing results

For every reported gain, recompute with problem difficulty controlled: fit difficulty from question-only features (length, category, required tools) and report the residual gain. Following 2609.03436, if the residual is near zero, the "reasoning improvement" was difficulty. This is a regression on logged data, no model.

## E5 (analysis): budget ledger schema

Add to the eval JSON: `nominal_cap`, `realized_tokens`, `eligible_candidates`, `stopping_rule`, `selector`, `abstained`. Audit that every table in the project's docs reports all six. This is the cheapest durable fix from the cluster.
