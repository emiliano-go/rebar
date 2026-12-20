# 05 - Contamination is several channels; retention is not inflation

- **Date:** 2026-12-19
- **Confidence:** high on the taxonomy, medium-high on the magnitude of ranking effects
- **Promise for Rebar:** high (protects BFCL/LME claims from being leakage artifacts)

## Claim

"Contaminated" is not one property. Leakage enters through at least five channels -
direct, derivative, temporal, distributional, and acquired during the evaluation
itself - and holding out a private test set closes only the first. A model can
retain item-specific information from exposure without that exposure changing its
accuracy, so detection must separate retention from inflation. When contamination
is uniform across models it inflates absolute scores but barely reorders a
leaderboard; ranking distortion requires differential contamination. Audits should
therefore be per channel, use matched controls and paraphrase-invariance, and
report a disclosure protocol in which "unknown" is a valid entry.

## Cross-paper evidence

1. **Contamination inflates but rarely reorders (2609.02899, abstract).** Framing
   contamination as a violation of anchor-item invariance and measuring it by the
   differential functioning of original vs semantically equivalent paraphrased
   items, across 47 released models plus 74 models fine-tuned with a known dose:
   the measure recovers injected dose (+0.187 accuracy points for test-set leakage)
   and does not flag a negative control (-0.012). The rank correlation between a
   standard and a paraphrase-controlled leaderboard is 0.997; only 3 of 188
   model-by-benchmark cases showed corroborated differential contamination. The
   recommendation is to report paraphrase-controlled rankings alongside intervals.

2. **A taxonomy organized by defeated mitigation (2608.29463, abstract).** Five
   types: direct, derivative, temporal, distributional, acquired. The fifth is a
   property of one run and must be recorded with the score, not the benchmark
   release. A pre-registered four-field disclosure protocol with "unknown" allowed
   was applied to 41 documents by two external coders: per-variable kappa 0.00-0.35
   (median 0.21) against a single-coder test-retest ceiling of 0.84; elicitation
   budgets are reported in 13% of documents; no document addresses all five types.

3. **Exposure rarely identifies membership (2610.41732, abstract).** Re-running
   OLMo 2 1B's official mid-training stage with 7,814 matched document pairs, one
   inserted and the other held out by coin flip, with the released run as
   counterfactual: one exposure raises likelihood but rarely identifies. The
   reference-ratio AUC is 0.767, yet at 1% false positive rate only 3.8% of members
   are caught. Thirteen matched pairs give 80% power to detect training on a
   collection. Reference-free attacks stay within 0.07 of chance pooled over
   domains; a different-seed reference recovers 92% of the AUC advantage; the full
   post-training recipe leaves 89% of the average effect.

4. **Task-specific membership inference for code (2609.09865, abstract).** CGMIA
   combines CodeBLEU, edit distance, test pass rate, perplexity and CodeBERT
   embeddings in a learned classifier trained on shadow members/non-members; it
   beats eight existing membership-inference methods on most of eight code
   benchmarks and detects known leaked APPS samples in StarCoder-7B's training data.

5. **Retention is detected before inflation (2612.13256).** In a controlled
   injection study with parent/sibling pairs and re-randomized intervals, retention
   is positive for every admitted model and setting, while inflation depends on
   dose: SmolLM3-3B gains +10.4 [+6.1, +14.6] points on exposed GSM8K items
   (+18.0 at 64 exposures) and +6.4 [-1.4, +14.2] on MMLU-Pro; Qwen3-4B gains
   +3.0 and +3.2. Item-specific trace therefore exists even where accuracy does not
   move, so a likelihood-based detector alone over-reports contamination harm.

6. **Self-generated correction data re-introduces leakage (2611.37140).** Error-
   correction data generated from evaluation misses injected item overlap and
   inflated apparent win rates by points relative to a strictly decontaminated
   out-of-domain test set. Contamination can also enter by the data you generate in
   response to your own failures.

## Recurring mechanism

Contamination is a property of the joint system (model, harness, elicitation
budget, sampled population, contamination status), not of the benchmark alone. The
measurement that catches it is a within-item contrast - original vs paraphrase,
parent vs exposed sibling, reference vs counterfactual - because that holds the
measured skill fixed. Cross-sectional "is it in the training set?" checks are too
coarse and too underpowered.

## Contradictions and limits

- Uniform contamination does not reorder (2609.02899), but differential
  contamination does; a leaderboard with a single contaminated model is a
  different problem from one where all models saw the data.
- One exposure is detectable in likelihood but not in accuracy at low dose
  (2610.41732, 2612.13256); dose-response matters.
- Membership inference is weakest exactly where it matters - complex or rare
  samples - and reference-free attacks are near chance (2610.41732).

## Implication for Rebar

Keep a contamination ledger per benchmark and per channel, with "unknown" allowed
and recorded. For LME and BFCL: (i) check dataset exposure in training data, (ii)
check evaluation-time retrieval of gold, (iii) check scaffold leakage of gold into
the prompt, (iv) check acquired leakage from error-driven data generation. Prefer
within-item paraphrase controls over cross-model comparisons. Report both the
retention measure and the accuracy-inflation measure; a positive retention with
zero inflation is a leakage note, not a score adjustment.

