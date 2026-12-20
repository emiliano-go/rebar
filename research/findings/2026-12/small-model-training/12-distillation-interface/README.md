# 12 - Distillation is an interface problem before it is a loss problem

**Confidence:** medium-high (four independent studies; different tasks and scales, consistent mechanism)
**Promise for Rebar:** medium-high - Rebar's byte-level student and any token-level teacher or data source must be aligned at the interface, and its 3M capacity makes data quality decisive.

## Claim

Most distillation failures attributed to the loss or the teacher are really interface mismatches: the
student and teacher tokenize the same text differently, or the teacher's target is computed for a
different generation process (left prefix vs bidirectional context), or the synthetic data was generated
in the wrong direction. Fix the interface and the same loss works much better. After that, the remaining
decision is budget allocation: spend generation tokens where the marginal value is highest, not
uniformly.

## Cross-paper evidence

- **Dual-Vocabulary LM for cross-tokenizer distillation (2609.33816)** - when teacher and student
  tokenizers differ (vocab overlap 83.8% and 59.5% in the two students), matching same-text spans or
  converting to bytes loses information. DVLM keeps the teacher backbone but adds a student-vocabulary
  projection head and feeds a parallel-tokenized sequence with hybrid-prefix attention so that
  re-tokenized groups are restricted to their corresponding teacher prefix. It beats ALM, GOLD, BPM and
  the tokenizer-transfer method TokAlign across six reasoning benchmarks; TokAlign degrades reasoning
  because replacing the teacher's input interface creates a pretraining-adaptation mismatch.
- **CrossDLM (2612.03006)** - distilling an autoregressive teacher into a diffusion student, causal-prefix
  supervision ignores the student's bidirectional reconstruction. Scoring candidate tokens with the
  teacher's sequence-level score in the context of subsequent text (suffix-aware) improves over OPDLM on
  all 12 benchmarks at 4B: MMLU 71.4% -> 78.5%, GSM8K 85.8% -> 92.5%, MATH-500 68.2% -> 78.8%, with only
  4.1% training-time overhead (90.73 h vs 87.15 h) and 0.10B rollout tokens.
- **Reverse-Verify-then-Forward (2612.24101)** - generating intermediate clinical-note states forward
  from a conversation vs peeling them back from a complete note: backward notes preserve more one-shot
  information at every step for every model, even though judges prefer forward notes 87.9% of the time
  (forward notes accumulate hallucinated structure that reads as informative). The final 0.6B model,
  trained on one-shot notes plus backward-verified deltas, reaches 0.936 RoBERTa F1 on stepwise
  fidelity and 0.883 end-to-end; all three 0.6B variants beat their Kimi-K2.5 teacher on one-shot and
  self-chaining in a 9-model tournament. Also: the strongest generator was not the best judge (Qwen-397B
  least calibrated at 0.666, Qwen-122B most at 0.434), and quality filtering did not consistently help.
- **THRIFTY (2611.27436)** - allocating a fixed generation-token budget for reasoning-data synthesis with a
  diversity-aware Thompson-sampling bandit collects "up to 22% more diverse correct trajectories per
  generation token" than uniform sampling and 7-16% more than the strongest adaptive baseline, with the
  largest gains in the scarce-budget and hard-problem regimes. Uniform sampling was a stronger baseline
  than expected (it beat both adaptive bandits in 5 of 9 cells), because the pools were largely solvable.

## Synthesis

The four papers form a pipeline: align the interface (vocabulary, tokenization, target context), choose
the direction of data generation and verify it (backward beats forward for intermediate states),
allocate the generation budget by marginal value, and only then tune the loss. Two recurring cautions:
a strong generator is not a strong judge, and more filtering is not better.

## Applicability to Rebar

- Rebar is byte-level with a 256+special vocabulary. Any teacher or synthetic-data source that is
  token-level must be projected onto the byte clock before use, with an explicit alignment rule (the
  sibling finding on byte-clock distillation is the same lesson). Do not convert by naive decode-encode
  if you need the teacher's distribution at a specific byte.
- Rebar's own outputs are the best on-policy source (the 27B byteification used on-policy self-generated
  data for dialogue/behavior, human text for knowledge). At 3M, self-generated data must be filtered
  hard, but the backward-verification result says to build intermediate states from a known-good final
  answer rather than forward from a partial one.
- Budget allocation matters even at tiny scale: if Rebar synthesizes tool-call traces, sample where the
  expected number of *new distinct correct* traces is highest, and stop resampling saturated prompts.
- Judge calibration: do not use the biggest available model as the judge without checking it against
  other judges; the paper's least-calibrated judge was the second-best generator.

## Expected gain / risk

- Gain: recovers distillation gains that would otherwise be attributed to "the student is too small".
- Risk: the interface fixes are demonstrated at 1B-4B; at 3M the student may be unable to represent the
  teacher's distribution regardless of alignment. Cross-tokenizer alignment still matters for any
  distillation into Rebar, but expect a capacity floor.

## Open questions / contradictions

- Forward notes are preferred by judges but backward notes are better by information preservation. This is a metric disagreement, not a data disagreement; the resolution is to trust the end-task score and use judges only for relative ranking.
- Uniform vs adaptive sampling: THRIFTY wins overall but uniform wins in 5/9 cells. The regimes are not fully characterized.
