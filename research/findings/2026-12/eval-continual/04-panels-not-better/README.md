# 04 - A judge panel is not automatically better than its best judge

- **Date:** 2026-12-19
- **Confidence:** high (one measured panel reversal, three meta-evaluations converging)
- **Promise for Rebar:** medium-high (changes how the judge gate is built)

## Claim

Majority vote over several LLM judges is widely assumed to dominate a single judge.
Under a frozen protocol it can be worse: a five-vendor frontier majority trailed a
single judge selected on labelled data. The reason is that judge accuracy and error
dependence cannot be identified from unlabelled votes alone - committing to the
majority or to one judge is minimax-hard without labels. A small labelled audit set
can improve the decision but can also harm at tiny label budgets, and a gate
designed to bound that harm may fail its own pre-specified criterion. Panel
aggregation is an operating-point choice requiring calibration, not a default.

## Cross-paper evidence

1. **Majority can trail one judge (2612.11523).** On adversarial agent-trace
   evaluation with panel, prompt and aggregation fixed before scoring, a five-vendor
   frontier majority trailed a cross-fitted single judge by balanced accuracy
   (cluster CI positive), and trailed a judge frozen before the final batch on fresh
   injections. The same frozen judge beat the majority on a task-disjoint benchmark
   with a pre-committed analysis plan, while an eleven-model open-weight panel
   showed a negligible gap - the ordering depends on panel composition. The paper
   proves agreement cannot certify correctness without structural assumptions and
   that label-free majority-vs-single selection is minimax-hard (machine-checked
   regret bound). A small audit set improved mean accuracy but still harmed in a
   fraction of deployments at tiny label budgets, and the harm-bounding gate failed
   its prespecified criterion under strict re-analysis.

2. **Judges look better than humans when the human baseline is pooled
   (2611.40719).** Across three SE benchmarks, the best judges reported by the
   original studies score below a matched held-out human baseline overall once
   items are stratified by human agreement. Apparent judge superiority on contested
   items is an artifact of pooling ratings or selecting items by disagreement: a
   human-only control reproduces GPT-4-turbo's apparent advantage on contested code
   summaries. Three frontier models and two multi-agent judging methods yield no
   consistent gain over the released judges.

3. **The usual judge-quality proxies measure the wrong pairs (2609.37577).** Under
   Bradley-Terry geometry, position bias, transitivity and pairwise agreement are
   dominated by close-rank-gap pairs, where a flip is nearly free and costs little
   aggregate ranking accuracy; far-gap pairs determine ranking accuracy but barely
   move the proxies. Empirically the proxies correlate only weakly with ranking
   accuracy against gold, so a judge can look inconsistent while ranking well.

4. **Aggregate agreement hides language and criterion failures (2611.30925).**
   2,205 pairs, 243 instructions, 7 languages, 11k human annotations: aggregate
   performance conceals differences across languages and criteria, requesting a
   rationale does not consistently improve agreement, and judges favour position 1,
   longer responses and related models. Crucially, a judge can give a rationale
   that consistently supports its verdict while the verdict disagrees with humans -
   verdict-rationale consistency is not human alignment.

## Recurring mechanism

Panel gains rely on independent errors. LLM judges share training data, style
preferences and position biases, so errors are correlated; the effective number of
votes is far below the number of judges. Aggregation also hides which judge fails on
which item, and aggregate agreement hides subpopulation failures. More judges buy
variance reduction at best, and can buy bias amplification instead.

## Contradictions and limits

- The panel reversal is measured on agent-trace binary success judgement, not open-
  ended generation; the open-weight panel showed no gap, so composition matters.
- 2611.40719 re-analyses existing benchmarks rather than running new ones.
- 2609.37577 argues the proxies are weak, not that inconsistency is harmless: it
  says assess judges on rank-gap-conditional metrics against human rankings.

## Implication for Rebar

Do not build "three judges and a majority" as a safety default. Instead: collect a
small labelled audit set, fit per-judge accuracy and error correlation, and choose
the aggregation rule that minimizes estimated risk. Report the panel and the best
single judge side by side. Prefer judges from different families only if the audit
shows decorrelated errors - vendor diversity is not evidence of independence.

