# Experiments - 03 retrieve-vs-think boundary

## E1 (CPU-only, run now): when is think-first cheaper than retrieve-first?

Goal: turn the qualitative advice into a threshold that can be implemented in the boundary controller.

Model: one decision. THINK costs `ct` and solves with probability `pt`. If it fails, RETRIEVE costs `cr` and solves with probability `pr` of the remainder. Retrieve-first costs `cr` and solves with `pr`. Think-first is better in cost exactly when `ct < pt * cr` (the expected saved retrieval cost exceeds the think cost), and it is always at least as accurate.

```
python3 - <<'PY'
ct=100
print('break-even pt = ct/cr')
for cr in (150,200,300,400):
    print('cr',cr,'break-even pt',round(ct/cr,3))
print()
print('policy comparison at pt=0.3, pr=0.7')
pt,pr=0.3,0.7
for cr in (150,200,300,400):
    think_first_cost=ct+(1-pt)*cr
    think_first_acc=pt+(1-pt)*pr
    print(f'cr={cr}: think-first cost={think_first_cost:.0f} acc={think_first_acc:.2f} | retrieve-first cost={cr} acc={pr:.2f}')
PY
```

Observed output:

```
break-even pt = ct/cr
cr 150 break-even pt 0.667
cr 200 break-even pt 0.5
cr 300 break-even pt 0.333
cr 400 break-even pt 0.25

policy comparison at pt=0.3, pr=0.7
cr=150: think-first cost=205 acc=0.79 | retrieve-first cost=150 acc=0.70
cr=200: think-first cost=240 acc=0.79 | retrieve-first cost=200 acc=0.70
cr=300: think-first cost=310 acc=0.79 | retrieve-first cost=300 acc=0.70
cr=400: think-first cost=380 acc=0.79 | retrieve-first cost=400 acc=0.70
```

Reading: with a cheap local organ call (`cr` small), retrieve-first is usually the right policy; think-first only pays when the model's unaided success `pt` is high relative to the cost ratio. This matches 2602.07213's observation that the benefit of adaptive retrieval comes mostly from selective *non*-retrieval on easy problems.

## E2 (harness, needs Rebar model): gate ablation

Data: LME multi-hop subset + BFCL live/multi-turn cases.

Arms:
- A0: always retrieve before answering.
- A1: never retrieve (internal only).
- A2: gate on coverage only (retrieve if the evidence set does not cover the query).
- A3: A2 + conflict signal (verify or ask when evidence conflicts).
- A4: A3 + hard cap on consecutive THINK steps and a refusal action.

Metrics: accuracy (EM/F1 for LME; official BFCL metrics), organ calls per case, tokens per case, retrieval-failure attribution (calls that returned nothing relevant), and abstention rate.

Predictions: A2 >= A0 in accuracy at lower cost; A3 improves multi-hop and irrelevance categories; A4 reduces loops without losing accuracy. If A2 is worse than A0, the coverage estimator is the problem, not the policy.

## E3 (analysis, CPU-only): replay logged retrieval decisions

From existing runs, build a table of `(state features, action, outcome)`. Fit a shallow decision tree (or logistic regression) to predict "retrieval improved the answer". Report:
- calibration of the coverage/conflict signals (reliability diagram, Brier score);
- the fraction of retrieval calls that were followed by an answer change (wasted-call rate);
- the fraction of failures where retrieval was available but not invoked (missed-retrieval rate).

This needs no model and decides whether a learned gate is worth training or a hand-set threshold is enough.

## E4 (analysis): retriever vs reasoner attribution

Following BRIDGE: for each failed QA case with retrieval, recompute the answer with the *gold* evidence supplied. If the answer becomes correct, the failure was retrieval; if not, it was reasoning. Report the split. For Rebar this is cheap because the organs are deterministic and evidence refs are typed; it should be part of every multi-hop eval.
