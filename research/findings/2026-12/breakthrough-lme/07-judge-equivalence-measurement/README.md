# EM under-reports and one judge over-reports

## Claim

Rebar's numbers - EM .2511, F1 .3445, local judge .3532, independent judge
51.3% - are not three estimates of one quantity. EM is a lower bound that
punishes valid paraphrase; a single generative judge is a noisy upper bound with
position, scale and style biases; semantic equivalence is a spectrum, not a
boolean. Any claim of a few points on LME must state which instrument moved and
must not compare across instruments.

## Mechanism

- Judge instability is large: repeated identical pairwise evaluations flip
  13.6% of the time on average, 28% of questions exceed a 20% flip rate, and a
  majority verdict needs about 11 trials to match the 50-trial reference with
  95% probability (Coin Flip Judge).
- Judges follow numeric anchors: inverting score anchors while keeping rubric
  text changes verdicts in 34/35 judge-benchmark cells; raw reversal agreement
  misranks judges until it is floor-normalized (2611.25588).
- Semantically equivalent prompt templates change majority outcomes in 25% of
  tested cases, and cross-judge agreement is only 76% (kappa .51).
- Semantics-preserving rewrites are enough to move a judge's score: D-Judge uses
  them to derail an attack loop, BITE to inflate scores 1-2 points on a 9-point
  scale with >65% success.
- EM failures are often valid paraphrases: SAGE-QA separates reference-based
  semantic equivalence from passage-based re-validation; a fine-tuned
  open-weight model reaches 94.24 EM where the best frontier zero-shot is
  ~86.7.
- A quality judge and a binary equivalence judge disagree asymmetrically
  (r = .644, Type-II rate 8.0%): high quality scores are least trustworthy when
  the input is degraded (dual-judge protocol).
- Formal equivalence can be certified where the domain permits: bidirectional
  provability fingerprints detect 89.6% of drifted formalizations at 3.0% false
  positives vs 63.3% for an LLM judge (BPF).
- Rubric-based evaluation is more reliable when the rubric is fixed, judgments
  are evidence-grounded, and scores are calibrated to human boundaries
  (Rulers); clustering by semantic equivalence before distillation reduces label
  noise (stratified consistency distillation).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2606.13685 Coin Flip | Pairwise flips 13.6%; 28% of questions >20%; one at 56%; first-position bias 72% A-majority (p=.024); cross-judge 76% (kappa .51); 11 trials for 95% majority recovery, 15 for high-variance questions. |
| 2611.25588 Scale-direction | 7 judges x 5 benchmarks: 35 cells, 34 positive reversal deficits, 30 above 0.02; floor normalization moves Gemma-4-31B from second to sixth; bidirectional anchor averaging. |
| 2611.16300 SAGE-QA | Frontier zero-shot EM 85.21 (Claude Opus 4.6) and 86.66 (Gemini 3.1 Pro); fine-tuned open-weight 90.94 / 87.47 / 94.24; dataset-wide SES 92.81 / 91.67, hybrid RVS 97.96 / 98.02. |
| 2608.24258 Dual judge | Quality vs equivalence judges: point-biserial r = .644; asymmetric Type-II pattern in 8.0% of 4,680 evaluations; conditional Type-II 54-63% under heavy occlusion. |
| 2606.02640 D-Judge | Semantics-preserving output rewriting changes judge harmfulness feedback enough to break multi-turn attack refinement. |
| 2605.26156 BITE | >65% attack success; +1-2 points on a 9-point scale while preserving semantic equivalence. |
| 2606.16541 BPF | 89.6% drift detection at 3.0% false positive vs 41.2% typecheck and 63.3% LLM judge; faithfulness-guided decoding cuts drifted formalizations by 47%. |
| Local audit (29 judge-yes, EM-no) | Gold/pred containment 10; number overlap 2; F1 >= .5 1; other 16. |

## Recurring pattern and effect sizes

- Single-judge variance: 2-9 points, comparable to the deltas systems report.
- EM vs semantic judge: 10-20 points on generative QA.
- Equivalence certification: 89.6% vs 63.3% detection for a symbolic check
  where available.
- Rebar's own gap: EM .2511 vs independent judge .513; of 29 judge-yes/EM-no
  cases only 13 are explained by lexical containment or number overlap, so most
  of the judge's leniency is not paraphrase - it accepts partial or related
  answers.

## Contradictions and limits

- Judges are not uniformly bad: unanimous verdicts matched humans 29/30 in one
  audit, and a tri-judge protocol reached kappa .89-.93. Protocol discipline
  matters.
- EM is not useless: deterministic, cheap, and a lower bound. It is the right
  instrument for exact fields (dates, counts, units) once normalized.
- The local audit is 29 cases, one judge, no human adjudication.
- Equivalence by LLM judge can be gamed by style; equivalence by symbolic
  fingerprint only exists in formal domains.

## Transfer to Rebar

**Organ:** a three-tier answer scorer replacing the single local judge as the
headline internal instrument.

- T1 exact: case/whitespace normalization, article stripping.
- T2 canonical: date and number-word normalization, unit conversion, list
  order-insensitive matching, gold/pred containment, numeric agreement.
- T3 semantic: judge only the residual, with a fixed prompt, bidirectional
  anchors (score both anchor directions and average), 3-11 repeats, and an
  explicit `uncertain` label.

Report all three tiers plus EM. For preference questions, score criteria
positively and negatively (finding 10) rather than as one holistic judge call.

**Expected effect:** moves a share of the 29 judge-yes/EM-no cases into T2,
shrinks the judge's unexplained leniency, and gives a stable internal number
that does not move 2-9 points when the judge is swapped.

**Risks:** more machinery per evaluation; T3 still inherits judge bias; keep the
official LME protocol for comparability and use the tiers for decisions.
