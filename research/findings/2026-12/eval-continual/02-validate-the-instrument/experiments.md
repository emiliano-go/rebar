# Experiments - Validate the instrument

## E1 (executed, CPU) - per-class judge correction on saved LME answers

- Sample 300 saved answers, stratified by question type; 2 blinded human raters
  label correctness (adjudicate disagreements).
- Fit judge sensitivity and specificity per class from the labels; report the
  corrected accuracy with a bootstrap interval that includes judge-error
  uncertainty (resample items, then refit the judge error rates).
- Report raw accuracy, corrected accuracy, and the width ratio.
- Decision rule (from 2612.25066): if the correction crosses a decision threshold
  or the interval includes both sides of it, the run is undecided.

## E2 (executed, CPU) - anti-guessing verification gap on a small benchmark

- Take a 50-item subset of LME-style questions with reference answers.
- Score (a) exact match and (b) a graded solution check with 3 judges and a static
  rubric written before seeing any answer.
- Report the per-item gap (EM correct, solution wrong) and its bootstrap interval.
- Decision rule (from 2612.02543): if the gap is non-zero, EM is measuring
  guessing as well as answering, and mechanism comparisons must use the graded
  score.

## E3 (plan) - judge validation gate

Before any judge is used for selection, require: (i) >= 200 blinded human labels;
(ii) per-class sensitivity and specificity; (iii) agreement with a held-out human
baseline on the same items; (iv) a scale-reversal and negation probe (finding 03);
(v) a recorded prompt hash and judge version. Fail closed if any is missing.

