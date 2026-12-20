# Experiments - 08 scoped, gated test-time adaptation

## E1 (CPU-only, run now): is a shift gate worth it?

Goal: decide whether to adapt unconditionally or only when a shift is detected, as a function of how often shifts occur.

Model: adaptation gains 10 points when a shift is real and loses 3 when it is not; each adaptation costs 1 unit. A gate has sensitivity 0.8 and specificity 0.8. Compare always-adapt with gated adaptation across shift base rates.

```
python3 - <<'PY'
gain=10; harm=3; cost=1; sens=0.8; spec=0.8
for q in (0.05,0.1,0.2,0.4,0.6,0.8):
    always=q*gain-(1-q)*harm-cost
    gated=q*(sens*gain+(1-sens)*(-harm)) + (1-q)*((1-spec)*(-harm)) - cost*(q*sens+(1-q)*(1-spec))
    print(f'shift prob {q:.2f}: always {always:+.2f} | gated {gated:+.2f}')
PY
```

Observed output:

```
shift prob 0.05: always -3.35 | gated -0.43
shift prob 0.10: always -2.70 | gated -0.06
shift prob 0.20: always -1.40 | gated +0.68
shift prob 0.40: always +1.20 | gated +2.16
shift prob 0.60: always +3.80 | gated +3.64
shift prob 0.80: always +6.40 | gated +5.12
```

Reading: with a mediocre gate, gating wins when shifts are uncommon to moderate (q=0.1-0.4) and loses when nearly every task is shifted. In Rebar most tasks are *not* shifted relative to the trained distribution, so a gate is the right default; but the gate must be calibrated, because a bad gate at low base rate is still negative. Re-run with `sens=spec=0.95` to see the gated policy dominate everywhere below q=0.8.

## E2 (harness, needs Rebar model): component-scope ablation

Data: a base task suite plus a shifted suite (new tool schema, unseen entity type, changed output format).

Arms:
- A0: frozen.
- A1: adapt a small task adapter on the plan ledger.
- A2: adapt a fast-weight memory head.
- A3: adapt the harness (dispatch/template rules).
- A4: adapt the full model (upper bound / danger case).

Metrics: task accuracy on base and shifted, adaptation compute, forgetting (base accuracy after adaptation), and collateral damage to frozen components (e.g. calibration, abstention).

Predictions: A1-A3 gain on shifted with little base loss; A4 gains most on shifted but loses most on base. If A4 is the only winner, the shift is too large for a small surface and the right move is retrieval or escalation, not adaptation.

## E3 (analysis, CPU-only): price adaptation against search

For each adaptation opportunity, estimate (a) the expected accuracy gain from adapting and (b) the expected gain from spending the same tokens on additional search samples or verification. The Agentic-TTT compute-penalty result predicts adaptation should win only on tasks where the skill is reusable. Report the crossover; it sets the gate's cost term.

## E4 (analysis): shift taxonomy from Rebar's own error logs

Classify every failure as (i) in-distribution capability, (ii) new schema/format, (iii) new knowledge, (iv) new tool/effect, (v) environment fault. Only (ii) and (iv) are plausible TTT targets; (iii) is retrieval and (v) is recovery. The size of each bucket decides whether TTT is worth building at all.
