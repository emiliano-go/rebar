# 02 - Validate the evaluator before optimizing against it

- **Date:** 2026-12-19
- **Confidence:** high (four papers, three with explicit human-calibrated meta-evaluation)
- **Promise for Rebar:** high (prevents false optimization, not a direct accuracy gain)

## Claim

An automated evaluator is a measurement instrument and must be validated against a
human-adjudicated reference before its scores are used to select mechanisms. The
default instruments are not validated: on the same 300 items, three RAG evaluators
agreed with a human-calibrated judge on 90.7%, 66.3% and 46.0% of verdicts. Worse,
an unvalidated evaluator can be anti-correlated with the construct it is supposed to
measure (AUC 0.35 for a "hallucination" diagnostic). The cheapest validation is a
small blinded, human-labelled sample plus a per-class error audit; the cheapest
correction is a per-class sensitivity/specificity correction of the reported pass
rate, which can move a result across a deployment threshold and widen the interval
several-fold.

## Cross-paper evidence

1. **Three RAG evaluators, same items, three very different accuracies (2612.19492).**
   On 300 QA pairs across five scenarios, evaluator correctness against a
   human-calibrated judge was 90.7% (RAGLynx), 66.3% (RAGChecker) and 46.0%
   (RAGAS); RAGAS collapsed on unanswerable (11.7%) and multiple-choice (16.7%)
   items, RAGChecker on abstention (33.3%). A semantic-lexical divergence signal
   that looked like a hallucination detector had AUC 0.35 against judge-defined
   errors - it was tracking format and length. Diagnosis-guided intervention beat
   the best fixed intervention (+0.961 vs +0.314 utility) but not random selection,
   and the frozen optimized pipeline transferred only partially (53.3% -> 72.0%
   held out; 65.0% cross-repository).

2. **Answer-only accuracy measures a different construct (2612.02543).** On
   olympiad problems every tested model produced correct final answers more often
   than valid derivations. The per-problem verification gap (answer-only minus
   graded solution correctness) on a filtered benchmark was roughly half the
   same-model AIME baseline, replicated across two disjoint runs. The triple-judge
   grader was calibrated against human-graded examples with substantial agreement.
   The lesson is general: EM/F1 is an assumption linking a protocol to a construct,
   and the assumption is testable.

3. **Judge-based assurance numbers are biased and overconfident (2612.25066).**
   Raw judge pass rates with a confidence interval that treats the judge as
   error-free are biased in an unknown direction, and omit the uncertainty of the
   judge's own error rates - which dominates when calibration data are scarce. In a
   worked example the per-class correction moves the result across a deployment
   threshold and widens the interval nearly sixfold. Reanalysing JailbreakBench:
   the judge-reported 34.0% attack success rate corrects to 27.0% (95% CI 15.1-39.0),
   and the overall agreement rate alone would have been consistent with corrected
   values from 22.6% to 45.6%. Of seven published judge-based evaluations, most do
   not report the per-class error rates needed to reproduce the correction.

4. **Coverage-style scoring credits generic output (2612.23106).** A fixed 20-item
   STRIDE checklist, scored like a model, was ranked first of ten by one judge and
   eighth by another, within 0.08 of every model. After swap-discounting (score
   against another system's expert list), all nine models beat the checklist by
   0.43-0.68 on 20 systems - but deterministic templates that merely name the
   system's components reproduced most of that margin (59-73% and 41-64% removed),
   and the model margin over the better template was only 0.11-0.24. The strict
   judge agreed with adjudicated human labels at only kappa 0.44-0.57.

## Recurring mechanism

The evaluator's errors are structured, not random: they have a direction (favour
training, favour verbosity, favour format), and that direction is exactly what a
mechanism-selection loop will exploit. Human calibration must therefore be
blinded, stratified, and reported per class, and the corrected estimate - not the
raw one - should be the headline.

## Contradictions and limits

- 2612.19492's own evaluator is calibrated against an LLM judge that was itself
  calibrated on humans; the 90.7% is not a human agreement number.
- 2612.23106's strict judge is only moderately human-aligned, so its "models beat
  templates" margin is a lower bound of unknown tightness.
- 2612.02543's absolute gap numbers are partly stripped from the HTML rendering;
  the direction and the roughly-half-of-AIME ratio are stated in the text.

## Implication for Rebar

Rebar's local judge at 31.7% should not be used for promotion decisions until it
has a per-class error audit on a blinded human sample. Report corrected estimates
with intervals, not raw pass rates. For LME, report EM/F1 and a judge-corrected
number side by side, and treat a disagreement between them as a finding about the
construct, not noise.

