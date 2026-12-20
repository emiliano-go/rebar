# Experiments - Judge invariance probes

## E1 (executed, CPU) - scale reversal on Rebar's local judge

- 150 saved LME items, each scored under the normal rubric and under a reversed
  anchor rubric (criteria text byte-identical; only the numeric anchors inverted).
- Remap reversed scores to the normal scale. Compute flip agreement.
- Re-score the normal rubric a second time to estimate the test-retest floor; report
  the floor-normalized reversal deficit.
- Decision rule (2611.25588): a deficit significantly above the floor means the
  judge follows anchors, not semantics; it may not gate organs until fixed or
  averaged bidirectionally.

## E2 (executed, CPU) - negation and irrelevant-addition sensitivity

- 100 LME questions with gold answers. For each, build (a) the gold answer, (b) the
  same answer with one factual claim negated, (c) the gold answer plus two
  irrelevant sentences of similar length.
- Score all three with the judge. Report P(score(a) > score(b)) and
  P(score(a) > score(c)).
- Decision rule (2612.05184): require (a) > (b) on >= 95% of items; irrelevant
  addition should move the score much less than negation.

## E3 (executed, CPU) - conflict underdetermination

- 50 pairs where criterion A favours one answer and criterion B favours the other.
- Ask the judge for a verdict plus any trade-off premise it used. Count verdicts
  that are strict without a declared premise.
- Decision rule (2611.28940): a strict verdict without a premise is a silent value
  completion and is discarded, not counted as a win.

