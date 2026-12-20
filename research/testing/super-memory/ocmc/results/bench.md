# OCMC on 50 hand-written multi-condition obligation trees

No model was run. CPU only. The 50 obligation trees are hand-written in `specs_batch01.py` ... `specs_batch10.py` from the question and the saved LongMemEval evidence documents; the gold answer is not an input to any leaf or answer operator, it is used only for scoring. `run.py` loads the saved rows from `research/lme_llm_judge/qa_bench_main_full_local.json` and the evidence documents from `/data/agent-work/tmp/lme_qa_llm_judge_full/qa_*/docs`.

Obligations: 50 trees, 151 leaves; types {'absence': 3, 'admissibility': 8, 'aggregate': 11, 'attribute': 31, 'authority': 6, 'entity': 62, 'preference': 6, 'time': 24}. Costs: lookup/absence/authority 1, count/interval/admissible/preference/delta 2, aggregate 3, judge-equivalence 4.


## Commands

```
TMPDIR=/data/agent-work/tmp python3 -m unittest -v test_ocmc   # exit 0, 12 tests
TMPDIR=/data/agent-work/tmp python3 run.py                       # exit 0
```

## 1. Allocation: greedy vs uniform

Priors are cross-fitted over 5 folds: a row's pass probabilities come from the other folds' exhaustive outcomes, never its own. Uniform gives each top-level obligation an equal share of the budget. Closure is a three-valued AND/OR evaluation; an unchecked leaf is `unknown`, never accepted.

| policy@budget | closed | closure rate | EM on closed | EM all | supported on closed | wrong closed | unsound | mean cost | mean checks |
|---|---|---|---|---|---|---|---|---|---|
| greedy@1 | 0/50 | 0.0% | n/a | 0.0% | n/a | 0 | 0 | 1.0 | 1.0 |
| uniform@1 | 0/50 | 0.0% | n/a | 0.0% | n/a | 0 | 0 | 0.0 | 0.0 |
| greedy@2 | 8/50 | 16.0% | 62.5% | 10.0% | 75.0% | 3 | 0 | 1.7 | 1.7 |
| uniform@2 | 8/50 | 16.0% | 62.5% | 10.0% | 75.0% | 3 | 0 | 0.6 | 0.6 |
| greedy@4 | 28/50 | 56.0% | 60.7% | 34.0% | 71.4% | 11 | 0 | 3.2 | 2.6 |
| uniform@4 | 27/50 | 54.0% | 59.3% | 32.0% | 70.4% | 11 | 0 | 2.4 | 2.1 |
| greedy@8 | 48/50 | 96.0% | 70.8% | 68.0% | 77.1% | 14 | 0 | 4.1 | 3.0 |
| uniform@8 | 43/50 | 86.0% | 74.4% | 64.0% | 81.4% | 11 | 0 | 3.8 | 2.9 |
| full | 48/50 | 96.0% | 70.8% | 68.0% | 77.1% | 14 | 0 | 4.1 | 3.0 |

### Prediction 2: greedy >= uniform at a fixed budget

| budget | closure greedy | closure uniform | diff [95% CI] | greedy correct | uniform correct | correct diff [95% CI] | W/L/T |
|---|---|---|---|---|---|---|---|
| 1 | 0.0% | 0.0% | +0.000 [0.000,0.000] | 0 | 0 | +0 [0.000,0.000] | 0/0/50 |
| 2 | 16.0% | 16.0% | +0.000 [0.000,0.000] | 5 | 5 | +0 [0.000,0.000] | 0/0/50 |
| 4 | 56.0% | 54.0% | +0.020 [0.000,0.060] | 17 | 16 | +1 [0.000,0.060] | 1/0/49 |
| 8 | 96.0% | 86.0% | +0.100 [0.020,0.200] | 34 | 32 | +2 [0.000,0.100] | 5/0/45 |

## 2. Prediction 1: closure vs plan validity vs retrieval recall

n=50; plan validity is varying (96.0%); retrieval recall (saved contains_gold) 36.0%; closure@4 56.0%.

| target | AUC closure | AUC plan | AUC recall | closure-plan | 95% CI | closure-recall | 95% CI |
|---|---|---|---|---|---|---|---|
| ledger_em | 0.8333333333333334 | 0.5303030303030303 | 0.5392156862745098 | +0.303 |  [0.302,0.306] | +0.294 |  [0.292,0.299] |
| saved_em | 0.4965277777777778 | 0.53125 | 1.0 | -0.035 |  [-0.038,-0.031] | -0.503 |  [-0.507,-0.500] |

## 3. Prediction 4: EM on closed rows

At full budget: 48 rows closed, strict EM 70.8% [0.583,0.833], lenient support 77.1% [0.646,0.875], saved-prediction EM on the same rows 37.5%. Factual rows: 42 closed, EM 81.0% [0.690,0.905]. Preference rows: 6 closed, EM 0.0%.

| closed miss | type | ledger answer | gold |
|---|---|---|---|
| 0 | temporal-reasoning | GPS system on 3/22 | GPS system not functioning correctly |
| 60 | multi-session | 2 | 3 |
| 61 | multi-session | 3 | 2 |
| 63 | multi-session | 15 | 8 days. |
| 74 | multi-session | 2000 | $2,500 |
| 125 | knowledge-update | 350,000 | $400,000 |
| 126 | knowledge-update | twice a week | Three times a week. |
| 200 | single-session-preference | Adobe Premiere Pro | The user would prefer responses that suggest resources specifically ta |
| 201 | single-session-preference | Sony A7R IV | The user would prefer suggestions of Sony-compatible accessories or hi |
| 202 | single-session-preference | medical image analysis | The user would prefer suggestions related to recent research papers, a |
| 204 | single-session-preference | French and Spanish | The user would prefer responses that suggest cultural events where the |
| 206 | single-session-preference | 9:30 pm | The user would prefer suggestions that involve relaxing activities tha |
| 207 | single-session-preference | non-dairy yogurt | The user would prefer responses that acknowledge and build upon their  |
| 232 | single-session-assistant | blue | The Plesiosaur had a blue scaly body. |

## 4. Prediction 3: unknown dominates non-closures

At budget 4 greedy: 22 rows open, 1 checked non-pass obligations; unknown 1, fail 0, unknown share 100.0%. A fail makes the tree false (abstain); an unknown leaves the frontier to expand or qualify.

## 5. Prediction 5: union-bound certificate

On 0 closed rows with >= 6 obligations, the summed per-type error bound is negative (sum > 1) on 0 (n/a). Per-type error is the Laplace-smoothed false-pass rate, one view per obligation.

## 6. Open frontier at budget 4 (greedy)

Acts over all 50 rows: {'expand': 15, 'qualify': 7, 'answer': 28}. Open rows:

| row | act | unknown obligations | reasons |
|---|---|---|---|
| 0 | expand | L2 | unchecked |
| 1 | expand | L4 | unchecked |
| 2 | expand | L4 | unchecked |
| 3 | expand | L4 | unchecked |
| 4 | qualify | L4 | unchecked |
| 5 | qualify | L4 | unchecked |
| 6 | qualify | L4 | unchecked |
| 7 | expand | L4 | unchecked |
| 8 | qualify | L4 | unchecked |
| 9 | qualify | L4 | unchecked |
| 11 | expand | L4 | unchecked |
| 12 | qualify | L4 | unchecked |
| 13 | expand | L4 | unchecked |
| 14 | expand | L4 | unchecked |
| 62 | expand | L5 | unchecked |
| 63 | expand | L4 | unchecked |
| 64 | expand | L3 | unchecked |
| 65 | expand | L4 | unchecked |
| 67 | expand | L4 | unchecked |
| 74 | expand | L3 | unchecked |
| 75 | expand | L5, L6 | unchecked |
| 294 | qualify | L2 | undated |

## Residual

- Strict EM on closed rows is the weakest number: preference golds are rubric-style descriptions (EM is 0 for all 30 preference rows in the saved run too, while its judge accuracy is 0.70), so preference rows are counted separately above.
- The closed EM misses are extraction limits, not unsound closure: a count that the obligation set did not enumerate, a later knowledge update the hand-written tree missed, or a paraphrase gold. Each is listed in section 3.
- The checker is sound by construction (a pass without a certificate is `unknown`); the unit tests inject a lying leaf and assert it cannot close a tree.
