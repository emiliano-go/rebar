# Novel reasoning methods on saved LongMemEval rows

No model was run. Inputs: `data/rows120.tsv` (120 rows) and `data/rows500.tsv` (500 rows), produced by `prepare.py` from the committed `research/lme_llm_judge` artifacts. 5 stratified folds, seed 0; bootstrap 400 resamples; every number below is deterministic.

The LME rows were saved by the run documented in `research/lme_llm_judge/REPORT.md` (commit b3f1463c). Commands (exit code 0 each):

```
TMPDIR=/data/agent-work/tmp python3 prepare.py --out data
CARGO_TARGET_DIR=/data/agent-work/tmp/lme-reason-target cargo test --offline
CARGO_TARGET_DIR=/data/agent-work/tmp/lme-reason-target cargo run --release --offline -- --rows120 data/rows120.tsv --rows500 data/rows500.tsv --out results/bench.md
```

**Headline.** No method improved semantic accuracy on held-out rows. Two cost gains are exact and reproducible: the AND cascade calls the independent judge on 44/120 rows instead of 120 with an identical decision, and `MaxMass` ledger ordering uses 26% fewer leaf checks with an identical decision. OTCA's union bound is a precision certificate only (one allocation violates it out of fold), and closure over the production fused ledger would abstain on 335/470 answerable rows. No product-path integration is warranted by these numbers.

## 1. Determinant judge gate

Out-of-fold over 5 stratified folds (seed 0): the 2x2 table is estimated on 4/5 of the rows and the gate decision is applied to the held-out fifth, so every row is decided by a table that never saw it. `det = a*d - b*c`; `admit` is `det < 0`. The last column is a permutation p-value for the F1 change: the gate's accept count is kept and its accepts are redrawn at random from the first view's accepts (200 draws).

| pair | det per fold | admit | first F1(prec) | second F1(prec) | gate F1(prec) | union F1(prec) | gate-first ΔF1 [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| local→indep / tgt em | -24,-22,-22,-26,0 | 4/5 | 0.811(0.682) | 0.674(0.508) | 0.822(0.698) | 0.667(0.500) | +0.011 [+0.000,+0.040] | 0.308 |
| indep→local / tgt em | -360,-242,-220,-338,-390 | 5/5 | 0.674(0.508) | 0.811(0.682) | 0.822(0.698) | 0.667(0.500) | +0.148 [+0.086,+0.225] | 0.005 |
| local→contains / tgt em | -240,-198,-242,-260,-208 | 5/5 | 0.811(0.682) | 0.968(0.938) | 0.968(0.938) | 0.811(0.682) | +0.157 [+0.077,+0.262] | 0.005 |
| contains→local / tgt indep | 0,0,0,0,0 | 0/5 | 0.703(1.000) | 0.835(0.977) | 0.703(1.000) | 0.835(0.977) | +0.000 [+0.000,+0.000] | 1.000 |
| em→local / tgt indep | 0,0,0,0,0 | 0/5 | 0.674(1.000) | 0.835(0.977) | 0.674(1.000) | 0.835(0.977) | +0.000 [+0.000,+0.000] | 1.000 |
| contains→number / tgt indep | 0,0,0,0,0 | 0/5 | 0.703(1.000) | 0.730(0.580) | 0.703(1.000) | 0.730(0.580) | +0.000 [+0.000,+0.000] | 1.000 |
| contains→em / tgt local | 0,0,0,0,0 | 0/5 | 0.842(1.000) | 0.811(1.000) | 0.811(1.000) | 0.842(1.000) | -0.031 [-0.086,+0.000] | 1.000 |

`admit` predicts whether the gate's precision rises in 30/35 fold-pairs (10/14 when `det != 0`; the remaining folds are `det = 0` ties, 20/21 of which agree). The non-tied rate is not significant (10/14, exact binomial p = 0.18).

| shuffled/masked control | admit | first F1 | gate F1 | ΔF1 |
|---|---|---|---|---|
| local→indep / tgt em | 5/5 | 0.811 | 0.667 | -0.144 |
| indep→local / tgt em | 5/5 | 0.674 | 0.471 | -0.204 |
| em→local / tgt indep | 0/5 | 0.674 | 0.338 | -0.336 |
| local→indep / tgt em masked | n/a | 0.811 | 0.000 | -0.811 |

Reading: the determinant is a precision rule, not an F1 rule. It correctly admits a gate when the gate's precision rises, but F1 can fall because gating only ever removes accepts - it cannot recover a correct answer the first view rejected. `local→indep / tgt em` is the measured real case: det -30 on the full 120 buys +1.6 pp precision and +1.1 pp F1 (permutation p = 0.31, not significant). `local→contains / tgt em` looks strong (+15.7 pp F1) but `contains` is a normalized projection of the gold string, so it mostly re-measures EM rather than correctness. The `contains→local / tgt indep` rows show the rule declining (`det = 0`): the gate cannot improve on `local`, and indeed it accepts exactly `contains`'s set. A permuted second view can still be admitted (5/5 for `local→indep`) while its F1 change turns negative (-0.144): `admit` on a null pair is not protective.

## 2. Judge-call reduction (short-circuit AND/OR)

Cost model: deterministic checks 1, local judge 2, independent LLM judge 16. The accept set of a pure AND is order-independent, so ordering only changes the number of calls, never the answer.

| order | sequence | total cost | calls per view | saved vs all |
|---|---|---|---|---|
| best | em→number→local→contains | 240 | 120,30,30,30 | 60.0% |
| worst | number→local→contains→em | 396 | 120,100,44,32 | 34.0% |

| order | total cost | second-view calls | rows | second-view calls saved |
|---|---|---|---|---|
| local→indep | 944 | 44 | 120 | 63.3% |
| indep→local | 2038 | 59 | 120 | 50.8% |

The independent judge is called only when the local judge accepts: 44/120 rows, a 63% reduction against calling it on every row, with an identical AND decision. Reversing the order calls the local judge on the 59 rows the independent judge accepts, so the cheap-first order is strictly cheaper. For OR semantics the same computation short-circuits on the first accept and the order reverses.

## 3. Obligation-typed check allocation with a Lagrangian stop

Obligations: content (independent-judge correctness), ground (every number is in the question or gold), abst (the abstention decision is not wrong). Views testify about the obligations they can see; the per-obligation error of a view is its Laplace-smoothed false-accept rate given that it accepts, calibrated on the training folds. The certified value is the union bound `1 - Σ_o Π_v e[v][o]`; allocation is greedy marginal gain per cost, and the stop rule drops a check when `marginal ≤ λ·cost`.

| policy | allocations (folds) | accepted | prec | rec | F1 | mean bound on accepts | bound holds | mean cost/row |
|---|---|---|---|---|---|---|---|---|
| best-single local | local×5 | 0 | 0.000 | 0.000 | 0.000 | - | - | 2.0 |
| best-single contains | contains×5 | 0 | 0.000 | 0.000 | 0.000 | - | - | 1.0 |
| otca-density b=3 λ=0.000 | number+contains+abst_ident×4; number+local×1 | 8 | 0.875 | 0.119 | 0.209 | 0.935 | NO (n=8) | 3.0 |
| otca-density b=4 λ=0.000 | number+contains+local×4; number+local+contains×1 | 44 | 0.977 | 0.729 | 0.835 | 0.959 | yes | 4.0 |
| otca-density b=6 λ=0.000 | number+contains+local+abst_ident+em×4; number+local+contains+abst_ident+em×1 | 44 | 0.977 | 0.729 | 0.835 | 0.974 | yes | 6.0 |
| otca-density b=6 λ=0.020 | number+contains+local×4; number+local+contains×1 | 44 | 0.977 | 0.729 | 0.835 | 0.959 | yes | 4.0 |
| otca-density b=6 λ=0.050 | number+contains+local×4; number+local×1 | 44 | 0.977 | 0.729 | 0.835 | 0.954 | yes | 3.8 |
| otca-gain b=4 | local+number+contains×5 | 44 | 0.977 | 0.729 | 0.835 | 0.959 | yes | 4.0 |
| uniform b=4 | em+contains+number+abst_ident×5 | 0 | 0.000 | 0.000 | 0.000 | - | - | 4.0 |
| status flag (local, no closure) | - | 44 | 0.977 | 0.729 | 0.835 | - | - | 2.0 |

Single-check allocations cannot discharge all three obligations, so their accept set is empty by construction - that is the closure rule working, not a bug. The local status flag reaches F1 0.835 at cost 2; OTCA reaches the same 0.835 only after allocating 4-6 cost, so the certificate buys no accuracy and doubles the work. The bound is a precision certificate, not an F1 objective, and it is only as good as the point-estimated error rates: the b=3 allocation's mean bound (0.935) exceeds its observed precision (0.875) on 8 accepts, a finite-sample violation. The stop rule is the useful part: λ=0.05 keeps the same F1 at cost 3.8 instead of 6.0.

## 4. Demand-ledger closure

Typed obligation tree per row: presence AND abstention AND content, where content is `exact OR (semantic AND numeric)` and preference rows use `rubric OR semantic`. Leaves are saved checks, not model calls. A leaf can only discharge a demand of its own type; a masked leaf is `unknown`, and `unknown` is never accepted. `MaxMass` orders children by the calibrated failure mass, `FirstFail` goes left to right. Out of fold, 5 folds.

| policy | budget | accepted | prec | rec | F1 | unsound | unknown | visited/size | tests/row |
|---|---|---|---|---|---|---|---|---|---|
| FirstFail | 1 | 0 | 0.000 | 0.000 | 0.000 | 0 | 99 | 0.895 | 1.00 |
| FirstFail | 2 | 0 | 0.000 | 0.000 | 0.000 | 0 | 99 | 0.895 | 1.82 |
| FirstFail | 3 | 44 | 0.977 | 0.729 | 0.835 | 1 | 55 | 0.787 | 2.65 |
| FirstFail | 4 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.739 | 3.11 |
| FirstFail | 6 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.739 | 3.11 |
| FirstFail | 8 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.739 | 3.11 |
| FirstFail | ∞ | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.739 | 3.11 |
| MaxMass | 1 | 0 | 0.000 | 0.000 | 0.000 | 0 | 113 | 0.885 | 1.00 |
| MaxMass | 2 | 0 | 0.000 | 0.000 | 0.000 | 0 | 44 | 0.685 | 1.94 |
| MaxMass | 3 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.685 | 2.31 |
| MaxMass | 4 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.685 | 2.31 |
| MaxMass | 6 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.685 | 2.31 |
| MaxMass | 8 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.685 | 2.31 |
| MaxMass | ∞ | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | 0.685 | 2.31 |
| MaxMass masked rubric | ∞ | 44 | 0.977 | 0.729 | 0.835 | 1 | 8 | 0.713 | 2.54 |
| status flag (local) | 1 | 44 | 0.977 | 0.729 | 0.835 | 1 | 0 | - | 1.00 |

Shuffled-answer control (same folds, predictions permuted): accepted 27, precision 0.926, recall 0.424, F1 0.581, unsound 2. The accept set collapses to the cases whose permuted answer happens to satisfy the tree, which is the expected null behaviour.

Reading: at full budget the ledger accepts the same set as the local status flag (44/120) - the extra obligations never fire on a local-yes row here - so the gain is work, not accuracy: `MaxMass` orders the same closure with 277 vs 373 leaf tests (26% fewer) and a visited/size ratio of 0.685. At small budgets the closure returns `unknown` instead of accepting: budget 2 accepts 0 rows. The masked-rubric row shows the preference branch falling back to the semantic leaf instead of assuming the rubric passed.

## 5. Closure over the production fused-answer ledger (500 rows)

The current answer path already emits a fused-answer trace: `fields` = ledger fields consulted, `matched` = fields whose value appears in the answer, `missed` = the rest. A closure reading of that ledger is `accept iff at least one field matched` (an AND/OR tree whose matched leaf must be true); the current path instead accepts on a status flag. The strict closure treats a row with no trace as `unknown` (never accepted); the permissive variant treats it as nothing to check and accepts it.

| decision | accepted | EM prec | EM rec | EM F1 | local prec | local rec | local F1 |
|---|---|---|---|---|---|---|---|
| status flag (every row) | 470 | 0.238 | 1.000 | 0.385 | 0.317 | 1.000 | 0.481 |
| closure: matched>0 | 15 | 0.133 | 0.018 | 0.031 | 0.333 | 0.034 | 0.061 |
| closure: matched>0 or no fields | 135 | 0.156 | 0.188 | 0.170 | 0.193 | 0.174 | 0.183 |
| closure: matched>0 and no invented number | 15 | 0.133 | 0.018 | 0.031 | 0.333 | 0.034 | 0.061 |

350 of 470 answerable rows carry a fused trace and only 15 have any matched field, so a closure-gated answer path would abstain on 335 rows. That is the honest cost of replacing the status flag: the existing ledger is an evidence ledger, and its match test is too weak to be a proof of answerhood. It is not a reason to keep accepting unproven answers; it is the reason a typed demand ledger has to be built before closure can gate the path.

## 6. Determinant gate replication on the 500 full-set rows

The 500 rows carry EM and the local proxy (no independent judge), so this replicates the sign test with 4x the sample on the pairs those labels support. Same admission reading.

| pair | a,b,c,d | det | admit | first F1(prec) | gate F1(prec) | ΔF1 [95% CI] |
|---|---|---|---|---|---|---|
| em→contains / tgt local | 0,0,112,0 | 0 | false | 0.858(1.000) | 0.858(1.000) | +0.000 [+0.000,+0.000] |
| contains→em / tgt local | 0,0,112,16 | 0 | false | 0.924(1.000) | 0.858(1.000) | -0.066 [-0.099,-0.037] |
| local→contains / tgt em | 16,21,112,0 | -2352 | true | 0.858(0.752) | 0.933(0.875) | +0.075 [+0.043,+0.111] |
| contains→local / tgt em | 16,0,112,0 | 0 | false | 0.933(0.875) | 0.933(0.875) | +0.000 [+0.000,+0.000] |
| local→em / tgt contains | 0,21,112,16 | -2352 | true | 0.924(0.859) | 0.933(1.000) | +0.009 [-0.038,+0.060] |
| em→local / tgt contains | 0,0,112,0 | 0 | false | 0.933(1.000) | 0.933(1.000) | +0.000 [+0.000,+0.000] |

## 7. Recall audit: 120 judged cases as an audit of the 500-row pool

The independent judge covers a type-stratified 120 of the 500 rows, so the honest question is what the pool recall is, not what the sample recall is. The stratified audit estimator is `Σ_t N_t · (yes_t / n_t)` with `N_t` the pool count per type; the capture-recapture ratio estimator is `L · (yes_sample / local_yes_sample)` with `L` the local positives in the pool. Both are reported with a 400-draw bootstrap over the audit sample.

| quantity | estimate | 95% bootstrap | reading |
|---|---|---|---|
| pool independent-yes, stratified audit | 210.2 (0.420 of 500) | [170.9,247.3] | pool recall, type composition respected |
| pool independent-yes, ratio vs local | 199.8 (0.400 of 500) | [171.7,236.7] | assumes the sample yes/local-yes ratio transfers |
| sample yes rate x 500 | 245.8 (0.492 of 500) | - | type-balanced sample, ignores pool composition |
| known-count check: pool local-yes | truth 149; audit mean 148.4 | [113.3,186.7] | truth inside; bias -0.6 over 400 audits |

The sample is type-balanced on purpose, so its raw yes rate (0.492) is not the pool rate: temporal-reasoning and multi-session are 133 rows each in the pool with low yes rates, and reweighting them by their pool share moves the estimate from 245.8 to 210.2. The ratio estimate is lower (199.8) because the local judge over-credits relative to the independent one in the sample. The known-count check audits a label whose pool total is known (local positives = 149): the estimator has negligible bias (-0.6) and its 95% interval covers the truth, which is the property the certificate needs. For the independent label there is no pool truth - that is finding 03's identification problem - so the two estimates above are an interval of assumptions, not a measurement of recall.

