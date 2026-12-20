# The verifier's strength and independence decide selection; the rule's shape does not

## Claim

When several candidate answers exist, selecting among them pays off only if the
checker is stronger or more independent than the generator. Self-verification by
the same model loses accuracy. Given a strong checker, a plain free-form
adjudication beats an elaborate structured verification rule; what the structure
adds is an interpretable failure label, not accuracy. When validity is
decidable, a symbolic checker beats voting, reward models and LLM judges at
negligible cost.

## Mechanism

- Selection is a two-sided bet: repairing a wrong candidate vs breaking a
  correct one. A weak checker cannot tell which.
- A disagreement gate stops early when candidates agree, so verification is
  paid only where the answer can change.
- Checker identity (model capability or a different access path) is the
  dominant variable; prompt form and accept rule are second-order.
- For decidable properties (graph criteria, date arithmetic, JSON schema,
  type/enum constraints) a deterministic checker has no calibration problem.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.38395 ESV | Best answer among 4 samples beats maj@4 by 6/12/18 points (GSM8K/MATH-500/JEEBench). With gpt-oss-120b checker ESV +5.0/+5.9/+3.5 (93.5/62.3/27.5 vs 88.5/56.4/24.0). With the solver as checker: -3.3/-2.3/-2.2 (85.1/54.1/21.8). Free-form judge-select with the same strong checker: 94.1/66.0/36.7 (+0.6/+3.7/+9.2 over ESV). Disagreement gate cuts overhead from 168% to 43.6% extra tokens. |
| 2608.03506 CALVER | CLEAR find-one-valid (multiple valid answers): CALVER 42.1% vs ~30% for plurality, reward model, LLM judge, and confidence on identical pools; scaling the judge to 72B does not close the gap; 11/21 audited graph-valid selections differ from the benchmark key yet satisfy the predicate; milliseconds per candidate on CPU. |
| 2610.07570 ProbeGuard | MedQA: 13.4% of unanimous votes wrong and no agreement signal flags them; process features reach 0.696 AUROC; certified rule answers 6/10 unanimous questions at 9.0% selective risk, 9/10 with in-domain calibration. |
| 2610.08814 RVV | Exact-set voting 74.6 -> adaptive 77.3 -> multi-model 79.4; 179-248 of 1,000 questions differ across runs while parseability is nearly constant. |
| 2608.30005 SLM judges | Probe readout macro-F1 0.835 vs generative 0.443 / logprob 0.449 at 1.7B; as RL reward, probe policy 0.643 vs 8B generative 0.594 at 10.7x less judge time. |
| 2611.00491 VoirDire | Intervention-calibrated judge aggregation: MAE -26.8% max, +5.3 pp RewardBench 2, +5.1 pp Chatbot Arena. |

## Recurring pattern and effect sizes

- Strong checker vs self-check: +8 to +15 points swing (sign reversal).
- Structured vs free-form under the same checker: structured loses 0.6-9.2.
- Symbolic vs generic judge: +12 points on multi-valid-answer tasks.
- Disagreement gating: ~4x token reduction with no accuracy loss.

## Contradictions and limits

- ESV's structured form is not harmful everywhere (it ties on GSM8K); the claim
  is that it adds nothing beyond the checker's verdict.
- CALVER's advantage depends on having the causal graph; without it the
  symbolic check is unavailable.
- Probe judges are evaluated on rubric-like criteria; their advantage over
  generative judges may shrink for open-ended criteria that need explanation.

## Transfer to Rebar

**Organ:** a `verifier` head with three tiers: (1) deterministic validators
(schema/type/enum/date arithmetic for BFCL and temporal answers), (2) a probe
head on hidden states for support/sufficiency, (3) a stronger external checker
for free-form adjudication behind a disagreement gate.

**Expected LME effect:** selection repairs on multi-sample readers; +2-6 pp if
the checker is genuinely stronger, 0 or negative if it is the same model.
**BFCL:** the schema/type validator should directly raise argument accuracy;
this is the most promising BFCL organ in the scan.

**Risks:** verifier overconfidence on unanimous-wrong cases; cost of a stronger
checker; reward saturation if used in RL.
