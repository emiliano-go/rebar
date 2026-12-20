# Experiments - 12 inference-time reviewer

## E1 (CPU-only, run now): how much of Rebar's failure is verifier-addressable?
Using the stable local ladder (n=400): wrong_args 184, right_route_no_action 57, right_route_wrong_action 55, no_route 7, wrong_route 5.

```
python3 - <<'PY'
l={'wrong_args':184,'right_route_no_action':57,'right_route_wrong_action':55,'no_route':7,'wrong_route':5}
tot=sum(l.values())
det=l['wrong_args']+l['right_route_no_action']   # provenance/completeness checks
sem=l['right_route_wrong_action']+l['wrong_route'] # semantic choice
print('deterministic-addressable', det, f'{100*det/tot:.1f}%')
print('semantic-review-addressable', sem, f'{100*sem/tot:.1f}%')
print('routing', l['no_route'], f'{100*l["no_route"]/tot:.1f}%')
PY
```

Result: `deterministic-addressable 241 81.4%`, `semantic-review-addressable 60 20.3%`, `routing 7 2.4%`.

Implication: a deterministic verifier that checks argument provenance and call completeness targets ~81% of failures; a model reviewer is only needed for ~20%. This justifies the tiered design and argues against an always-on reviewer.

## E2 (CPU-only, feasible now): verdict taxonomy and harm accounting
Define the reviewer's output alphabet (`apply`, `reject_wrong_tool`, `reject_wrong_args`, `reject_missing_arg`, `ask_user`, `abstain`) and a confusion matrix against the deterministic oracle on 200 saved cases. Metric: help rate, harm rate, coverage. Pass: harm <= 2% and help:harm >= 5:1 before enabling model review.

## E3 (harness, needs Rebar model): reviewer budget ablation
Arms: (a) no reviewer, (b) always-on reviewer, (c) reviewer only on ambiguous/irreversible calls (cap 2/task), (d) deterministic verifier only.
Metrics: BFCL per category, calls/task, tokens/task, harm rate. Controls: same cases/decoding; paired bootstrap; log every reviewer verdict with its outcome.
Prediction from 2604.27233/2612.17231: (d) best cost-adjusted, (c) best accuracy-adjusted, (b) highest harm.
