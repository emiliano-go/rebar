# Abstention is a selective-risk decision, not an agreement threshold

## Claim

Answer agreement is a fragile abstention signal: systems can be unanimously
wrong, and broader retrieval makes abstention worse. Learned abstention
policies beat confidence filters only modestly and do not transfer across
datasets, sometimes remaining below the always-abstain baseline. What works
better is a calibrated decision over *process* signals (retrieval saturation,
minority persistence, rationale entropy) plus an active counter-evidence
probe, certified with a distribution-free selective-risk bound.

## Mechanism

- Agreement reads only the final state of consensus, not how it was reached.
- Process features distinguish consensus resolved by evidence from consensus
  inherited from a shared misconception.
- A counter-evidence probe tests whether the consensus survives contradictory
  retrieved evidence.
- Learn-then-Test / conformal calibration converts scores into a bound on
  selective risk at a chosen coverage, giving an operational guarantee.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.07570 ProbeGuard | MedQA: 13.4% of unanimous votes wrong, unfindable by agreement; process signals 0.696 AUROC; certified rule answers 6/10 unanimous questions at 9.0% observed selective risk; 9/10 after in-domain calibration. |
| 2610.13821 Learn to Abstain | Qwen3-14B: selector raises TriviaQA coverage 20.2% -> 30.9% and lowers pooled error 23.0% -> 14.5% vs calibrated confidence filter; RL inconsistent; on NQ-Open the selector beats the filter but stays below always abstaining. |
| 2602.04755 Silence | SFT induces overconfidence and harms reliability; RL improves accuracy but carries similar calibration risk; a binary answerability classifier baseline performs poorly. |
| 2610.36991 SpectRAG | Null/abstention accuracy 83.1 vs Hybrid 87.4 and vector baselines 89.7: broader retrieval surfaces evidence even for unanswerables and hurts abstention. |
| 2611.40954 Vernier | Abstention accuracy 93.3% for both Rerank-TopK and Vernier (ceiling); k_min=2 shrinks abstention prompts to 359 tokens while preserving recall. |

## Recurring pattern and effect sizes

- Agreement-based abstention cannot see unanimous errors (13.4% of unanimous
  MedQA votes).
- Learned selectors: +10.7 coverage at fixed error (one dataset), no transfer
  to another; process features add a large AUROC jump from chance to 0.696.
- Broader retrieval costs 4-7 points of abstention accuracy.
- Calibration data volume is what moves coverage 6/10 -> 9/10.

## Contradictions and limits

- Vernier finds abstention already at ceiling on LME-S, so abstention organs may
  have little headroom there; the medical probe benchmark is harder.
- Certified bounds are only as good as the exchangeability assumption and the
  calibration set.
- A selector that abstains more can look better on error rate while being less
  useful; always report utility vs the always-abstain and always-answer
  baselines.

## Transfer to Rebar

**Organ:** an abstain head over process features + probe, with a conformal
threshold per category, and a counter-evidence retrieval step. Use it to fix the
4 evidence-present abstains and the abstention category; keep k_min context so
the reader sees why it abstains.

**Expected LME effect:** abstention category is 30 questions; even perfect
abstention is ~+6 pp overall at Rebar's current 23.83%. The larger value is
avoiding wrong answers on unanswerable/temporal cases.

**Risks:** over-abstention, miscalibration across categories, and conflating
"not in memory" with "not answerable".
