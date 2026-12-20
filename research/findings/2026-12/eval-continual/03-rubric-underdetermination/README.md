# 03 - Rubrics underdetermine; judges silently complete the missing values

- **Date:** 2026-12-19
- **Confidence:** high (four papers, all controlled)
- **Promise for Rebar:** high (a judge gate that cannot be gamed by scale or phrasing)

## Claim

When a rubric does not specify how conflicting criteria trade off, an LLM judge
still returns a strict verdict - it supplies the missing weighting silently. This
"silent value completion" is not a reasoning failure that a better model fixes: it
is a missing premise. A judge can also be sensitive to the numeric encoding of the
rubric rather than its semantics (reversing anchors changes the score), to the
scale topology (same rubric, different range, different score), and to simple
semantic perturbations (negation, deletion, irrelevant addition). Any judge used as
a gate must be probed for these invariances explicitly; agreement with humans is not
enough, because a judge can agree while following a different rule.

## Cross-paper evidence

1. **Unsupported winners on conflicts (2611.28940).** Six open-weight
   non-reasoning judges passed every dominance and equality control, yet picked an
   unsupported winner on 9%-81% of 1,345 conflicts; all 577 order-stable
   unsupported choices followed an explicitly banned majority rule. Reasoning
   configurations cut vector violations to 2 in 9,720 under an explicit rule, but
   could not bridge an omitted trade-off: on raw text with unspecified trade-offs a
   frontier judge left its completion premise unstated in 29.8% of 400 verified
   conflicts. Target agreement is separate from rule execution: substituting
   peer-mean criterion scores raised directional disagreement from 0.6% to 28.8%
   on 2,707 targets (single-peer ablation: 29.38 points).

2. **Scale reversal changes scores (2611.25588).** With criteria text identical and
   only the anchors reversed ("5 = Excellent" becomes "1 = Excellent"), judges
   violate semantic faithfulness widely across 5 meta-evaluation benchmarks and 7
   judges. Raw reversal agreement is misleading because it is entangled with
   test-retest noise; floor normalization against same-direction repeats isolates
   the encoding bias. Bidirectional anchor averaging reduces dependence on the
   chosen direction without hurting human alignment.

3. **Score topology is part of the instrument (2611.26077).** Holding prompt,
   output, criteria and judge fixed and varying only the numerical scale across 13
   topologies: a shifted range (0.74-1.48) drops the normalized score from 97.4 to
   89.9 on Arena-Hard and 70.7 to 65.7 on AIME; LiveCodeBench falls from 85.1
   (Likert-5) to 79.4 (narrow range 0.3-0.7). Shifted and narrow ranges produce the
   largest deviations; stronger judges are more robust.

4. **Rubric harnesses are insensitive to simple corruptions (2612.05184).** On
   HealthBench and WildBench, semantic negation of response sentences moves the
   score, but irrelevant addition requires perturbing over 35% of sentences to
   induce even a 25% score drop, and deletion is weakly detected. A rubric harness
   that does not penalize basic semantic failure is not measuring what its rubric
   claims.

## Recurring mechanism

Judges are trained to produce an answer, not to represent uncertainty or refusal.
An underdetermined rubric is therefore resolved by whatever prior the judge has -
often majority voting over criteria, or the numeric anchor - and that prior is
stable, plausible, and wrong relative to the declared specification. The probes
that reveal it are cheap: reverse the anchors, change the range, negate a claim,
add irrelevant text, and compare the implied rule to the declared one.

## Contradictions and limits

- 2611.28940 shows reasoning models nearly eliminate vector-level violations, while
  text-level underdetermination persists; 2611.25588 shows even strong judges fail
  scale reversal. Together they say "better reasoning" is not the fix for missing
  specification.
- 2612.05184's perturbations are deliberately simple, not adversarial; a robust
  judge could still be fooled by optimized attacks.

## Implication for Rebar

Before trusting the local judge to gate organs: (i) require it to abstain or
declare a weighting when criteria conflict; (ii) run a scale-reversal probe and a
negation probe on the same items; (iii) fix the scale across all compared systems.
If the judge's implied rule differs from the declared rubric, its agreement with
humans is coincidental and it cannot be used as a gate.

