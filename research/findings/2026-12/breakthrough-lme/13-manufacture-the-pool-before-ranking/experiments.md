# Experiments

## Executed probe: pool recall and answer-path overlap

**Purpose.** Test the precondition of every selection method: is there a pool that contains the answer?

**Data.** 421 rows with `result.fused_answer` from the saved run; 120 rows with an independent judge label; gold sessions from `answer_session_ids`.

**Method.** Exact normalized match between the emitted answer and candidate values; containment/token-subset match between gold and candidate values; session id parsed from `result.source` and compared with the gold session set.

**Command.** `python3 probe.py`.

**Results.**

| Measure | Value |
|---|---|
| Emitted answer equals a fused candidate | 3/421 = 0.7% |
| Pred equals fused before / after | 358 / 366 of 421 |
| Gold in any fused candidate | 75/421 = 17.8% |
| Gold in pool: KU / MS / SSU / SSA / TR / preference | .243 / .234 / .238 / .091 / .121 / .000 |
| Rows with a cited session source | 117/500, all gold sessions |
| EM, cited session vs none | .179 vs .238 |
| Independent judge, cited session vs none | 5/21 vs 54/99 |

**Reading.** The fused stage is a no-op on the answer and its pool recall is 17.8%. Selection methods cannot be the first lever. The right-session citation is not a correctness signal.

**Limits.** Lexical matching underestimates paraphrased gold; cited-session rows are type-confounded; one run.

## Prototype: three-view pool generator

**Purpose.** Raise pool recall before spending on a ranker.

**Design.**

1. Three views over one evidence package: verbatim span reader, ledger/claim record, whole-session read.
2. Each returns up to 3 values with span provenance and a confidence.
3. Union-dedupe by normalized value; keep per-value support count and view set.
4. Measure pool recall (gold among values), pool size, and pairwise error decorrelation.

**Metrics.** Pool recall overall and per type; values per question; agreement tier error.

**Controls.** Each view alone; the current fused pool; shuffled view labels.

**Leakage.** Views read only the question and evidence; gold only scores.

**Falsifiable prediction.** Pool recall >= 50% for the union while no single view exceeds 30%, and the union's gain comes mostly from views with pairwise error correlation below 0.5. If the union stays below 30%, the span reader itself is the limit and finding 04's demand ledger comes first.
