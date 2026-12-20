# JAME test - certified triple on 120 independent-judge rows

Saved rows only, CPU arithmetic, no model run. Inputs: the 120 independent-judge rows, the full-500 saved rows and the 30-case repeat pass (sha256 in jame_results.json). Seed 0, 2000 bootstrap draws, contamination 15%.

## Overall

| Quantity | Value |
|---|---|
| judged rows / answerable / abstention | 120 / 113 / 7 |
| E (tiered: T0/T1/T2) | 64/113 = 0.5664 |
| E (judge yes only) | 0.5221 |
| tier counts T0/T1/T2/T3 | 30 / 17 / 17 / 49 |
| E Wilson 95% | [0.4743, 0.6541] |
| judge error bound (30 repeats, 0 flips) | 0.0950 |
| E judge-error region | [0.3793, 0.7491] |
| I (expected-fact content) | 0.4237 over 87 rows (coverage 0.7699) |
| state checks source/time mismatches | 0 / 0 (observable 21 / 64) |
| state checks value/source/time | 0.4237 (87) / 1.0000 (21) / 1.0000 (64) |
| gap1 = E - I | 0.1855, CI [0.0584, 0.3118], positive, sign stability 0.9985 |
| C at 15% | [0.4896, 0.6667] |
| abstention judge yes / protocol ok | 0 / 3 of 7 |

## Per type

| Type | n | I (cov) | E | E region | C at 15% | gap1 (n) | sign (stability) |
|---|---|---|---|---|---|---|---|
| knowledge-update | 17 | 0.5732 (0.8824) | 0.4706 | [0.1667, 0.7854] | [0.3571, 0.5714] | -0.1732 (15) | negative (0.8485) |
| multi-session | 19 | 0.1243 (0.6842) | 0.2105 | [0.0, 0.5283] | [0.0625, 0.25] | 0.1065 (13) | positive (0.7255) |
| single-session-assistant | 20 | 0.8175 (0.4500) | 0.7500 | [0.4363, 0.9831] | [0.7059, 0.8824] | -0.0397 (9) | negative (0.5640) |
| single-session-preference | 20 | 0.2420 (1.0000) | 0.8000 | [0.489, 1.0] | [0.7647, 0.9412] | 0.5580 (20) | positive (1.0000) |
| single-session-user | 17 | 0.8750 (0.9412) | 0.7059 | [0.3737, 0.9622] | [0.6429, 0.8571] | -0.1250 (16) | negative (0.8870) |
| temporal-reasoning | 20 | 0.0321 (0.7000) | 0.4500 | [0.1632, 0.7529] | [0.3529, 0.5294] | 0.6107 (14) | positive (1.0000) |

gap2 = I - C (midpoint), per type: knowledge-update +0.109, multi-session -0.032, single-session-assistant +0.023, single-session-preference -0.611, single-session-user +0.125, temporal-reasoning -0.409

## Organ ranking

| Ranking | Order (best first) |
|---|---|
| EM_120 | single-session-user > knowledge-update > single-session-assistant > multi-session > temporal-reasoning > single-session-preference |
| EM_500 | single-session-user > knowledge-update > single-session-assistant > temporal-reasoning > multi-session > single-session-preference |
| E_point | single-session-preference > single-session-assistant > single-session-user > knowledge-update > temporal-reasoning > multi-session |
| E_certified_lower | single-session-preference > single-session-assistant > single-session-user > knowledge-update > temporal-reasoning > multi-session |
| E_canonical | single-session-user > single-session-assistant > knowledge-update > temporal-reasoning > multi-session > single-session-preference |

- inversions EM(120) vs certified E lower: **8**
- inversions point E vs certified E lower: **0**
- inversions EM(120) vs canonical-equivalence ranking: **2**
- inversions EM(120) vs EM(500): **1**
- pairwise certified comparisons (lower A > upper B): **0/30**; undetermined pairs: **30**
- pairwise certified by canonical Wilson bound: **4/30**

## 15% contamination certificate

| Check | Value |
|---|---|
| 3-point improvements certified | **0/30** |
| 4-point improvements certified | **0/30** |
| minimum certifiable observed gain | 0.1500 to 0.1765 |
| finding row N=400 P=241 D=60 | [0.5324, 0.7088], width 0.1765 |

At 15% contamination the interval half-width is D/C = 0.15/0.85 = 0.176; across the 30 organ pairs the smallest certifiable observed gain is 0.1500, so 3-4 point improvements are never certifiable.

## Answer gate (prediction 5)

| tau | answered | coverage | precision |
|---|---|---|---|
| 0.0000 | 87 | 1.0000 | 0.6092 |
| 0.2000 | 47 | 0.5402 | 0.7021 |
| 0.3000 | 41 | 0.4713 | 0.7073 |
| 0.4000 | 36 | 0.4138 | 0.6667 |
| 0.5000 | 34 | 0.3908 | 0.6765 |
| 0.6000 | 31 | 0.3563 | 0.6774 |
| 0.7000 | 30 | 0.3448 | 0.7000 |
| 0.8000 | 28 | 0.3218 | 0.6786 |

## Predictions

| # | Verdict | Evidence |
|---|---|---|
| P1 gap sign stable | partial | 6/6 majority sign, 2/6 stability >= .95, 2/6 CI excludes 0 |
| P2 ranking flip | supported (directional) | 8 inversions vs EM, 0 certified pairs |
| P3 no 3-4 pt at 15% | supported | 3pt 0/30, 4pt 0/30 certified |
| P4 low I/high E is compensation | not supported as stated | probe-literal 8, state-incomplete 2 |
| P5 answer gate | supported | precision 0.7073 at coverage 0.4713 (tau 0.3) |

## Reproduce

```
TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/jame/jame.py \
  --data-dir research/lme_llm_judge --out-dir research/testing/super-memory/jame
TMPDIR=/data/agent-work/tmp python3 -m unittest research/testing/super-memory/jame/test_jame.py
```

## Residual

- I reads only the state text saved in the row (usually the top retrieved source): it is a lower bound on the full assembled state, so E > I can be unrecorded state as well as reader compensation; unobservable rows are coverage, not 0.
- Preference gold is a rubric, not a literal fact, so its I is a paraphrase-coverage lower bound and its E-I gap is the least trustworthy per-type number.
- Judge error is self-consistency (30 repeats), not truth: e is a flip-rate bound, not sensitivity/specificity, and there is no inter-judge agreement measurement.
- Contamination is a declared sensitivity parameter, not a measurement of this benchmark's exposure.
- No model was run; E reuses the independent judge labels.
