# Cascade judges with abstention bands; do not average a panel

## Claim

Judge aggregation should be a cascade, not a committee. Spend the cheapest evidence first (deterministic normalization and exact checks), then a small calibrated head, and call a generative judge only on the band where the cheap stages are uncertain. Averaging several generative judges hides subpopulation failures and multiplies cost; a cascade concentrates the expensive judge on the cases where it changes the decision. This matters for Rebar because the local judge is precise but conservative (precision .977, recall .729 in the 120-case probe): the missing recall is exactly an abstention band problem.

## Mechanism

- Most memory judgments are small yes/no decisions about records; a small decision model can answer them in parallel and calibrated, while the LLM plans and composes. A decision model reached AUC 0.942 vs 0.900 and 0.853 for two LLMs and was 3-11x faster (sibling `memory-organs/07`).
- When a gate decides among N candidates, its false-alarm rate is a multiple-testing problem: a threshold tuned at N=8 reaches 84-100% false alarms at N=2048. The per-item false-positive rate is about `-ln(1-alpha)/N`, so the gate's operating point must be set globally, not per item.
- Cascade in practice: a classifier-judge cascade achieved macro F1 0.79 while cutting LLM-judge calls by 97.1% relative to direct judging (2611.06806).
- Panels are not automatically better: majority-vote judge panels can trail one calibrated judge, and aggregate agreement hides subpopulation failures (sibling `eval-continual/04`).
- Judge identity and prompt move scores 2-9 points (finding 07); repeating a single judge 11 times is what stabilizes a verdict, not adding a different judge once.
- Under imperfect verifiers, budget allocation between sampling and verification has an exact planning formula; more judge calls can lower precision (2610.23255).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| Sibling `memory-organs/07` | Decision model AUC 0.942 vs 0.900 and 0.853 for LLMs, 3-11x faster; multiple-testing bound `-ln(1-alpha)/N`; 5% false alarms at N=8 becomes 84-100% at N=2048; conformal gate keeps 3-6% false alarms on LME. |
| 2611.06806 | Classifier-judge cascade: macro precision 0.86, recall 0.76, F1 0.79; 97.1% fewer judge calls on WildChat. |
| Sibling `eval-continual/04` | Majority-vote panels can trail one calibrated judge; aggregate agreement hides subpopulation failures. |
| 2606.13685 Coin Flip | Pairwise flips 13.6%; 11 trials needed for a 95% majority verdict. |
| 2610.23255 SPLIT | Exact allocation formula; fixed rules lose >= 2.5 points somewhere; more judges can lower precision. |
| Local probe, finding 01 | Local judge precision .977, recall .729; Lambda 0.02. |

## Recurring pattern and effect sizes

- Cascade cost: -97% judge calls at usable F1.
- Small decision model: +0.04 AUC and an order of magnitude faster.
- Panel: no guaranteed gain, sometimes a loss.
- Repeat-one-judge: needed for stability (11 trials), but expensive; a cascade buys repeats only where they matter.

## Contradictions and limits

- Cascades depend on a calibrated cheap stage; if the small head is miscalibrated, the abstention band is wrong and the expensive judge is wasted.
- The 97.1% cost reduction is from a safety domain with a trained classifier; Rebar's cheap stage is deterministic and may have a different band.
- Multiple-testing corrections can make the gate so conservative that recall collapses; the conformal variant is the remedy.
- The local judge's 120-case sample has no human labels.

## Transfer to Rebar

**Organ:** `judge_cascade(q, answer, evidence)`:

1. T1 deterministic: normalized exact, number/unit/date, containment, negation check. Output yes/no/uncertain.
2. T2 small calibrated head: a logistic model over cheap features (T1 tier, type match, support views, authority, conflict). Output yes/no/uncertain with calibrated probability.
3. T3 generative judge: only for the uncertain band, with bidirectional anchors and a fixed budget of repeats.

Set the T2 threshold by conformal calibration on a held-out set so that the false-accept rate in the auto-approved region is controlled. Report selective risk (error at coverage), not aggregate accuracy.

**Expected outcome:** keeps the local judge's precision while recovering part of its 27-point recall gap, at a fraction of full-judge cost. This is a measurement organ, so the benefit is decision quality rather than LME points.

**Risks:** a miscalibrated T2 silently admits errors; audit the auto-approved region, not just the overall agreement.
