# The tool-calling score is partly the evaluator

Status: synthesis of 3 papers.
Themes: benchmark/evaluation methodology, judge calibration, leakage, tool use.

## Cross-paper findings

1. **Tool-calling benchmarks have a large evaluator-human disagreement rate.**
   `2607.02577` audits 496 expert-reviewed tasks across BFCL v4, tau^2-Bench,
   LiveMCPBench and MCP-Atlas and finds 92 disagreements, an 18.5% misalignment
   rate. Deterministic benchmarks show brittle state matching, trajectory
   lock-in, incorrect ground truths, substring-based communication failures and
   reward-basis misalignment; LLM-judge benchmarks show rubric drift, hallucinated
   completion, answer-only scoring and run-to-run variance.
2. **Repeat runs can swing leaderboard conclusions.** In LiveMCPBench, 23 repeated
   evaluations of the same setup produce scores from 57.9% to 76.8%, an 18.9
   percentage-point spread.
3. **Final success and trajectory validity diverge.** `2610.40444` shows agents can
   have higher final success but much lower prefix executability (TER, AUC-PEC,
   first-error depth). Plan conditioning can help the endpoint while hurting the
   path.
4. **Contamination claims need evidence per channel.** `2610.05830` separates
   training-time exposure, evaluation-time retrieval, and pipeline/scaffold leakage,
   coded open/partial/closed/unknown under a fail-closed rule. Across nine HAL
   configurations none of the 27 channel assessments was closed, yet incidents
   were confirmed in four. Its behavioral probe found a +10.0-point file-localization
   gap that was **inconclusive** because confidence intervals included zero, and
   the reproduction scorer failed validation.

## Implication for Rebar

The reported BFCL v3 overall 23.96% should be treated as one draw from a noisy
estimator, not a fixed capability number. Before optimizing, re-measure:

- run the official harness 5-10 times and report mean and spread per category;
- decompose into tool selection, argument correctness, prefix executability and
  final state;
- validate the scorer on a hand-reviewed sample (false positives and false
  negatives);
- check whether failures are evaluator artifacts (state matching, string matching)
  before attributing them to the model.

The same applies to LME 23.83% EM: report per-subset numbers and a confidence
interval, and keep question/answer overlap with training data checked.

Expected effect: no accuracy gain by itself, but it prevents optimizing against
harness noise - which at 3M parameters is likely larger than many real effects.
