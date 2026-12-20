# Sources

## 2609.02899 - Contamination Inflates Scores but Rarely Reorders LLM Leaderboards
- Date: 2026-07-05 (arXiv:2609.02899)
- URL: https://arxiv.org/abs/2609.02899
- Depth: abstract only (no HTML full text available)
- Numbers: 47 released models + 74 fine-tuned with known dose; 4 benchmarks (ARC,
  GSM8K, HellaSwag, MMLU); +0.187 accuracy points per test-set leakage; negative
  control -0.012; rank correlation 0.997; 3 of 188 cases corroborated differential
  contamination.

## 2608.29463 - Benchmark Contamination: A Taxonomy Organized by Defeated Mitigation
- Date: 2026-08-29 (arXiv:2608.29463)
- URL: https://arxiv.org/abs/2608.29463
- Depth: abstract only
- Numbers: 5 types; 41 documents; per-variable kappa 0.00-0.35 (median 0.21) vs
  test-retest ceiling 0.84; elicitation budgets in 13%; no document addresses all
  five types.

## 2610.41732 - From Training Exposure to Membership Evidence: OLMo 2
- Date: 2026-10-30 (arXiv:2610.41732)
- URL: https://arxiv.org/abs/2610.41732
- Depth: abstract only
- Numbers: 7,814 matched pairs; AUC 0.767; 3.8% members caught at 1% FPR; 13 pairs
  give 80% power for collection-level detection; reference-free within 0.07 of
  chance; post-training leaves 89% of the effect.

## 2609.09865 - Keep Evaluation Fair: Membership Inference for Code Generation Benchmarks
- Date: 2026-09-09 (arXiv:2609.09865)
- URL: https://arxiv.org/abs/2609.09865
- Depth: abstract only
- Numbers: beats eight MIA methods on most of eight code benchmarks; detects known
  leaked APPS samples in StarCoder-7B.

## 2612.13256 - A Randomized Framework for Validating Benchmark Contamination Claims
- Date: 2026-12-09 (arXiv:2612.13256)
- URL: https://arxiv.org/abs/2612.13256
- Depth: full text (abstract and results)
- Numbers: parent/sibling pairs with re-randomized 95% intervals; SmolLM3-3B GSM8K
  +10.4 [+6.1, +14.6], +18.0 [+16.2, +19.8] at 64 exposures, MMLU-Pro +6.4
  [-1.4, +14.2]; Qwen3-4B +3.0 [+2.4, +3.6] GSM8K and +3.2 [+0.8, +5.6] MMLU-Pro;
  retention positive for every admitted model and setting.
- Quoted: "Retention is detected before inflation".

## 2611.37140 - The Resolution Blind Spot
- Date: 2026-11-27 (arXiv:2611.37140)
- URL: https://arxiv.org/abs/2611.37140
- Depth: full text
- Numbers: 1,359 uncontaminated C-Eval/CMMLU items; chained adapters lose to base
  with exact McNemar significance; fresh-start + verification gate eliminates the
  loss but is rejected by a 144-item judge as an exact tie.
- Quoted: generating error-correction data from evaluation misses "injects item
  overlap ... inflating apparent win rates".

