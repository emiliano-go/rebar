# Experiments

## Executed probe: are Rebar's existing signals decorrelated?

**Purpose.** Test DGMA's criterion on Rebar's saved LongMemEval rows: which
label-free signals actually separate errors from successes, and does combining
them stratify risk?

**Data.** `research/lme_llm_judge/qa_bench_main_full_local.json` (500 rows, one
run at commit b3f1463c) joined to `per_case_pass1.csv` (120 cases with an
independent LLM judge label, type-stratified, 20 per type, seed 0).

**Signals.** Exact match; the repo's local judge; gold answer substring in the
prediction; gold answer session id present in the result record; fused
candidate agreement (all candidate values equal); any date-like candidate;
fused-answer verified count > 0; multi-session history (>10 sessions).

**Metric.** `Lambda = P(signal=1 | judge-no) / P(signal=1 | judge-yes)`;
admissible when outside `[0.5, 2]`. Conditional error rates for the tier map.

**Command.** `python3 probe.py` (from this folder).

**Results (n=120, base error 50.8%).**

| Signal | P(1 | err) | P(1 | ok) | Lambda | Verdict |
|---|---|---|---|---|
| Exact match | .000 | .508 | 0.00 | admissible |
| Local judge | .016 | .729 | 0.02 | admissible, conservative |
| Gold in prediction | .000 | .542 | 0.00 | admissible |
| Gold session retrieved | .689 | .814 | 0.85 | flat |
| Candidate values agree | .672 | .627 | 1.07 | flat |
| Any date-like candidate | .311 | .322 | 0.97 | flat |
| Fused answer verified | .082 | .102 | 0.81 | flat |

Tier map, local judge x coverage: error 2.8% (both, n=36), 0% (judge only,
n=8), 75.9% (coverage only, n=54), 86.4% (neither, n=22).

**Reading.** Retrieval coverage does not stratify error, and neither does the
candidate set: Rebar's fused candidates are one reading, not a second opinion.
The only admissible cheap signal is the conservative local judge (precision
.977, recall .729). The 54 covered-but-unjudged cases at 75.9% error are the
repair target.

**Limits.** One judge, 120 cases, no human adjudication, one run. The sample
includes 7 abstention rows (all judged no).

## Prototype: three-view second opinion over existing organs

**Purpose.** Build genuinely decorrelated views without new models and measure
whether disagreement predicts error better than the candidate set does.

**Design.**

1. Views: (a) episodic verbatim span reader, (b) structured fact/claim ledger
   answer, (c) whole-session reading of the top retrieved session. Each returns
   an answer plus cited evidence ids, or abstains.
2. On 150 saved cases, run all three views offline from the stored evidence.
3. Compute pairwise `Lambda` for each view pair and the tier error rates
   (agree / exactly one / joint failure).
4. Simulate the policy: lock agreement, repair disagreement with the cheapest
   gated action, abstain on joint failure unless a grounded rescue exists.

**Metrics.** Pairwise `Lambda`; error per tier; precision/recall of the gate;
final accuracy vs the best single view; cost in extra reads.

**Controls.** Same store, same question, same answer normalization. Shuffle the
view agreement labels to show the tier ordering is not an artifact of tier size.

**Leakage.** View selection and tier thresholds are fixed on a development
split; the reported rates come from held-out cases.

**Falsifiable prediction.** Two views from different representations (verbatim
vs structured) have `Lambda > 2` or `< 0.5`, while two candidate-set views stay
flat near 1. The agree tier stays below 5% error and the joint-failure tier
above 60%. If the best pair is flat, the utilization ceiling is in the reader
itself, not in the view set, and finding 03 (influence) takes precedence.
