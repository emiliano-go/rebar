# Experiments - Fast judge gate

## E1 (run, no training) - conformal cue-swap gate on Rebar's retrieval scores

**Setup.** For each query cue, collect similarity scores over the store plus a
reference pool of other cues' scores on the same store. Set the admission
threshold as the 1 - alpha quantile of reference scores (rank-based), alpha in
{0.01, 0.05, 0.1}.

**Measure.** Empirical false-alarm rate, hit rate, and hit rate at matched false
alarms vs a global threshold. Sweep store size N in {64, 256, 1024, 4096}.

**Prediction (2610.34507).** The global threshold's false-alarm rate grows with N;
the conformal gate stays near alpha.

## E2 (run, no training) - rules-only judge

Predicates over metadata and text: `p_current`, `p_date_match`, `p_entity_match`,
`p_lexical_overlap`, `p_duplicate`. Combine with a hand-set logistic score,
calibrate the threshold on a dev split of LongMemEval-S. Compare top-k vs
rules-gate vs rules-gate + authority filter on coverage, utilization, EM/F1, and
tokens.

## E3 (plan) - train a tiny judge

- **Labels from the store, not from benchmark gold:** needed, current, duplicate,
  conflict.
- **Model:** 2-layer classifier over frozen byte embeddings, or a LoRA head on the
  3.08M transformer.
- **Split by user/session**, not by turn.
- **Calibration:** reliability diagram, ECE, per-N false-alarm curve.
- **Guard:** reject if false-alarm rate at N=2048 exceeds 2x alpha.

## E4 (plan) - judge vs LLM gating cost/accuracy

Same candidate sets judged by the tiny judge, the local LLM, and the conformal
rule. Measure AUC for gold-evidence separation, latency per 100 candidates, and
downstream accuracy after packing. Mnemon's 0.942 vs 0.900/0.853 at 3-11x lower
latency is the reference point.
