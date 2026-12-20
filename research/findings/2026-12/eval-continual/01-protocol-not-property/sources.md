# Sources

## 2611.39000 - Safety Benchmarks as Measurement Instruments
- Date: 2026-11-28 (arXiv:2611.39000)
- URL: https://arxiv.org/abs/2611.39000
- Depth: full text
- Design: fully crossed 5 benchmarks (HarmEval, HEx-PHI, JailbreakBench,
  StrongREJECT, ForbiddenQuestions) x 5 scorers x 13 open models; one generation per
  model-prompt reused across scorers.
- Numbers: scorer-swap variability exceeds prompt-swap for 8 of 13 models
  (Wilcoxon signed-rank, one-sided, effect size d); middle-ranked models rank SD
  1.30-2.57 vs <= 0.78 for the six most stable; MTMM convergent > discriminant in
  only 4 of 10 harm categories, all by margins below 0.01 except Fraud
  (0.842 vs 0.813); weakest: Privacy (0.290 vs 0.685), Political Campaigning
  (0.372 vs 0.759), Hate/Harassment/Violence (0.387 vs 0.719).
- Quoted: "benchmark scores are protocol-dependent measurements rather than
  intrinsic model properties"; "scorer-side protocols introduce more variation than
  prompt sets".

## 2612.11906 - LLM Evaluation Discrepancies and How to Prevent Them (EvalSpec)
- Date: 2026-12-07 (arXiv:2612.11906)
- URL: https://arxiv.org/abs/2612.11906
- Depth: full text
- Numbers: 46,559 records, 12 sources, 7,398 models, 1,954 benchmarks; 0.69% of
  model-benchmark pairs reported by more than one source, 58% of those differ by
  > 5 points; no source records scoring mode; none of 10 leaderboard interfaces
  identifies the harness; for 98% of disagreements above 1 point the harness is
  unknown; GSM8K prompt format explains 27% of variance, temperature < 1%.
- Quoted: "A benchmark score means little without the procedure that produced it";
  "No source records the scoring mode as a field"; Gemma-2-9B BBH 34.10 vs 68.20.

## 2611.23419 - LIC-Audit: How Comparable Are Reported Gains?
- Date: 2026-11-17 (arXiv:2611.23419)
- URL: https://arxiv.org/abs/2611.23419
- Depth: full text
- Numbers: 353 curves from 36 repositories, 198 quoted claims, 8 releases
  re-measured, 28,193 encode-decode records; reference runs differ by up to 3.56
  points; 10 of 55 CLIC Pro pairs reorder; 7 VTM versions named (5 in 2025 papers),
  23 claims name VVC without a version; GLIC 1.00% lead -> 1.43% deficit on
  Tecnick; padding alone reverses HPCM vs CMIC; optimistic variability calls 12.0%
  of null comparisons significant; cautious variability leaves 18 of 45 undecided
  while per-image shows 12 significant; planning floors 2.15% / 1.64% / 1.05%.
- Quoted: "a BD-rate is a comparison under one evaluation setup, not a property of
  a codec".

## 2612.09347 - Fine-Tuned or Just Prompted? Pitfalls in Evaluating Reasoning Compression
- Date: 2026-12-06 (arXiv:2612.09347)
- URL: https://arxiv.org/abs/2612.09347
- Depth: full text
- Design: 3 small models, 6,000 train examples, 4,462 held-out questions,
  pre-specified plan hash recorded before held-out runs (not publicly registered).
- Numbers: grader wrongly rejected up to 24.5-25% of untouched SmolLM3 answers and
  almost none of trained models; corrected grader agreed with 97.5% of 200 further
  blind labels; cost ratio 0.74 / 0.94 / 0.66 across three seeds vs CI half-width
  <= 0.03; per-request seeds cut cross-run accuracy range from 12.2 points to
  <= 1.7; Phi cost ratio 0.79 -> 0.30 after shuffling training order.
- Quoted: "After correcting for all three pitfalls, every pre-specified result still
  pointed the same way, but the sizes of several effects changed substantially."

