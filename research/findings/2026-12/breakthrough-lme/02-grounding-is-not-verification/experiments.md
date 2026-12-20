# Experiments

## Executed probe: is grounding in cited evidence a correctness signal?

**Purpose.** Separate "the answer is in the evidence" from "the answer is
supported". If grounding were a verifier, prediction-in-evidence should
separate right from wrong answers.

**Data.** 241 of the 500 rows in `research/lme_llm_judge/qa_bench_main_full_local.json`
carry `result.evidence` spans (doc_id, start, end, section, text). 67 of the 241
fall in the 120-case independent judge sample (`per_case_pass1.csv`).

**Method.** Normalize to lowercase alphanumerics; gold-in and pred-in are
token-containment matches against the concatenated cited spans (short answers
may match as a token subset). Cross-tabulate against EM and against the
independent judge.

**Command.** `python3 probe.py` (from this folder).

**Results.**

| Measure | Value |
|---|---|
| Gold answer in cited evidence | 83/241 = 34.4% |
| Prediction in cited evidence | 170/241 = 70.5% |
| EM | 56/241 = 23.2% |
| Judge subset error, gold-in vs gold-out | 22.7% (n=22) vs 60.0% (n=45) |
| Judge subset error, pred-in vs pred-out | 55.3% (n=38) vs 37.9% (n=29) |
| EM, gold-in and pred-in | .630 (n=73) |
| EM, gold-in only / pred-in only / neither | 0 (n=10) / 0 (n=97) / .164 (n=61) |

Gate simulation on the 67 judged rows (base precision .522, 35 correct):

| Gate | Kept | Precision | Correct kept |
|---|---|---|---|
| gold-in | 22 | .773 | 17/35 |
| gold-in and pred-in | 19 | .895 | 17/35 |
| gold-in or pred-in | 41 | .415 | 17/35 |

**Reading.** Grounding is near-universal and, on its own, anti-informative for
correctness: a prediction copied into a cited span is often a plausible wrong
value. The joint condition is a high-precision filter, but it keeps only half
of the correct answers, so the missing half needs a repair path rather than a
weaker gate.

**Limits.** Cited spans only, not all retrieved context; 67 judged rows; EM
and lexical containment are crude; one run.

## Prototype: two-view support feature in the saved-row evaluator

**Purpose.** Test whether requiring two independent representations of a value
keeps the precision of the joint gate while recovering more correct answers.

**Design.** For every saved row with evidence spans, compute for the emitted
answer `a`:

- `span_support(a)`: `a` occurs in a cited verbatim span;
- `ledger_support(a)`: `a` occurs in a fused ledger/claim record;
- `session_support(a)`: `a` occurs in the cited session text outside the span;
- `type_match(a, q)`: the answer has the type demanded by the question (date,
  count, duration, entity, preference clause);
- `conflict(a)`: another retrieved record gives a different value for the same
  slot.

Score `support_views = span + ledger + session` and compare the gates
`>=1`, `>=2`, `>=2 and type_match and not conflict` on precision, recall and
F1 against the independent judge.

**Metrics.** Precision/recall/F1 of each gate; error rate of the accepted set;
coverage of correct answers.

**Controls.** Shuffle the support labels across rows to show the gain is not a
tier-size artifact. Evaluate on held-out types (leave-one-type-out).

**Leakage.** Thresholds fixed on a development half; report on the other half.

**Falsifiable prediction.** `>=2` recovers at least 60% of the correct answers
at precision >= .85, while `>=1` falls below .60 precision. If `>=2` recovers no
more than the joint gold-in/pred-in gate, the two views are still correlated and
the second view must change representation, not retrieval channel.
