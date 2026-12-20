# Sources

## 2612.19492 - Validate the Evaluator Before You Optimize (RAGLynx)
- Date: 2026-12-11 (arXiv:2612.19492)
- URL: https://arxiv.org/abs/2612.19492
- Depth: full text
- Numbers: 300 QA pairs (5 scenarios); evaluator correctness 90.7% RAGLynx, 66.3%
  RAGChecker, 46.0% RAGAS; RAGAS 11.7% on unanswerable, 16.7% on multiple-choice;
  RAGChecker 90.0% structured selection but 33.3% abstention; semantic-lexical
  divergence AUC 0.35; intervention utility +0.129 semantic chunking; diagnosis-
  guided +0.961 vs best fixed +0.314 (advantage over random not significant);
  held-out SE 53.3% -> 72.0%, confident hallucinations 12.7% -> 5.3%, cross-repo
  65.0%.
- Quoted: "evaluators used to assess these systems are rarely validated
  themselves"; "semantic-lexical divergence primarily reflects response-format and
  length mismatches rather than hallucination".

## 2612.02543 - Answer-Only Accuracy Measures the Wrong Construct
- Date: 2026-12-01 (arXiv:2612.02543)
- URL: https://arxiv.org/abs/2612.02543
- Depth: full text
- Numbers: Numina-HARD-guess 881 problems; relative verification gap roughly half
  the same-model AIME 1983-2024 baseline, replicated across two disjoint runs; triple
  judge validated on IMO-GradingBench with aggregate Pearson and substantial Cohen
  kappa (Landis-Koch) and high Fleiss kappa at the binary cutoff.
- Quoted: "a model can produce the correct final answer without any valid
  derivation, so answer-match scores reasoning it never performed".

## 2612.25066 - From Judge Scores to Assurance Evidence
- Date: 2026-12-15 (arXiv:2612.25066)
- URL: https://arxiv.org/abs/2612.25066
- Depth: full text
- Numbers: correction widens a worked-example CI nearly sixfold and crosses a
  deployment threshold; JailbreakBench GPT-4 judge 34.0% -> corrected 27.0%
  (95% CI 15.1-39.0); agreement-only range 22.6-45.6%; 7 published evaluations
  sampled, most missing per-class error rates.
- Quoted: "That raw rate is biased in a direction that is unknown without
  calibration, and the confidence interval omits the uncertainty in estimating the
  judge's error rates".

## 2612.23106 - Would It Say That About Any System? Swap Tests
- Date: 2026-12-14 (arXiv:2612.23106)
- URL: https://arxiv.org/abs/2612.23106
- Depth: full text
- Numbers: ACSE-Eval 100 AWS architectures, 618 expert threats; checklist ranked
  1st of 10 by one judge and 8th by another, within 0.08 of every model; strict
  judge kappa 0.44-0.57 against adjudicated humans; swap-discounted margin over
  checklist 0.43-0.68 (20 pilot systems); templates remove 59-73% (comp_stride) and
  41-64% (checklist_inst); model margin over better template 0.11-0.24 (100
  systems); at equal 20-threat cap 0.11-0.17 and 0.11-0.21, all CIs above zero;
  CNCF 10-project margin over component-named cloud-native checklist not
  significant after correction.
- Quoted: "would it say that about any system?"; "Judges rank models differently,
  so specificity should test models against baselines, not rank them."

