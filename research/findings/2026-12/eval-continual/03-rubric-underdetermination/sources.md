# Sources

## 2611.28940 - When Rubrics Do Not Decide: Silent Value Completion
- Date: 2026-11-21 (arXiv:2611.28940)
- URL: https://arxiv.org/abs/2611.28940
- Depth: full text
- Numbers: 6 open-weight judges, 1,345 conflicts, 9%-81% unsupported winners, all
  577 order-stable picks majority-rule; reasoning configs 2 violations in 9,720;
  GPT-6.1-sol unstated premise in 29.8% of 400 verified conflicts; MultiPref peer-
  mean substitution 0.6% -> 28.8% directional disagreement on 2,707 targets;
  single-peer ablation 29.38 points on 2,175 targets; HUMAINE declared partial
  trade-offs +2.5 pp coverage but 3.9% vs 0.9% disagreement on newly decided pairs.
- Quoted: "Issuing a strict verdict without declaring the required trade-off
  premise constitutes silent value completion."

## 2611.25588 - Rubric Semantics or Numerical Priors? Auditing Scale-Direction Bias
- Date: 2026-11-19 (arXiv:2611.25588)
- URL: https://arxiv.org/abs/2611.25588
- Depth: full text
- Numbers: 5 meta-evaluation benchmarks, 7 judges; widespread violations of
  semantic faithfulness; floor normalization uses same-direction repeat agreement.
- Quoted: "semantically equivalent rubrics must yield consistent scores";
  bidirectional anchor averaging reduces dependence on anchor direction without
  compromising alignment with human judgments.

## 2611.26077 - Same Judgement, Different Scores: Numerical Scoring Topology
- Date: 2026-11-19 (arXiv:2611.26077)
- URL: https://arxiv.org/abs/2611.26077
- Depth: full text
- Numbers: 13 scoring topologies; Arena-Hard 97.4 -> 89.9 and AIME 70.7 -> 65.7
  under Shifted Range (0.74-1.48); LiveCodeBench 85.1 -> 79.4 under Narrow Range
  (0.3-0.7); stronger/larger judges more robust.
- Quoted: "numerical scoring schemes are not interchangeable, even after
  normalization".

## 2612.05184 - RubricRobustness
- Date: 2026-12-03 (arXiv:2612.05184)
- URL: https://arxiv.org/abs/2612.05184
- Depth: full text
- Numbers: > 35% of sentences must be perturbed to induce a 25% score drop under
  irrelevant addition on HealthBench/WildBench; negation produces sharp degradation,
  deletion is weakly detected.
- Quoted: "perturbation-based sensitivity analyses of this form are a necessary
  prerequisite for validating rubric coverage".

