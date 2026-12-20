# Experiments

## Prototype: rubric-satisfaction audit of saved preference answers

**Purpose.** Check whether the 20 saved preference answers satisfy the rubric
criteria they are supposed to, and classify why not.

**Design.**

1. Use the 20 preference rows with rubric fields in `per_case_pass1.csv`
   (`rubric_pass`, `rubric_coverage`, `rubric_criteria_hit/total`,
   `rubric_violations`, `rubric_answers_question`).
2. For each row, classify the answer shape: bare quotation, fragment with a
   recommendation, direct recommendation, refusal.
3. Cross-tabulate shape against judge label and rubric pass.
4. For rubric-fail rows, record the first unmet criterion and whether the answer
   at least mentions the relevant preference item.

**Metrics.** Share by shape; judge acceptance and rubric pass per shape; mean
coverage; how many failures are "right preference, wrong form" vs "wrong
preference".

**Controls.** Two annotators (rules) on the same rows; report disagreement.

**Leakage.** None: this reads saved answers and gold rubrics for scoring only.

**Falsifiable prediction.** Most rubric failures are form failures (no
recommendation sentence, no negative-criterion check), not preference selection
failures. If so, a template-level composer fixes more than a better selector.

## Prototype: hypothesis-then-rubric pipeline

**Purpose.** Measure the gain from making the hypothesis and the criterion plan
explicit, without a generative model.

**Design.**

1. For each preference case, mine profile items from the history (existing
   `preference_profile`).
2. Write the applicability tuple (setting, topic, target, goal) by rule and drop
   non-applicable items.
3. Build a rubric: positive criteria from the applicable items, negative
   criteria from superseded or disliked items, each tagged with its source.
4. Compose by template: "For <setting>, I would <recommendation>, because
   <positive criterion>; avoid <negative criterion>." Fill the recommendation
   from the top applicable item.
5. Score with the existing rubric proxy and with the independent judge if the
   case is in the 120 sample.

**Metrics.** Rubric pass rate vs the saved answer; judge yes rate; EM with
normalized matching; how often the negative criterion is violated.

**Controls.** Same selector without applicability filtering; template with no
negative criterion.

**Falsifiable prediction.** Rubric pass rises from .60 to >= .80 and judge yes
does not fall, mostly by eliminating negative-criterion violations. If the
template raises rubric pass but not judge yes, the proxy is rewarding form
without content and the composer needs grounded content, not a better template.
