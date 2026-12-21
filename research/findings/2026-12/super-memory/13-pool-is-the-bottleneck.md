# 13 - The measured bottleneck is pool recall, not answer formation

**Claim.** On the saved Rebar LongMemEval rows, answer selection is essentially
perfect once the gold answer is in the candidate pool. The binding constraint is
pool recall. Any mechanism that ranks, gates, adjudicates or abstains *after* the
pool cannot raise EM on multi-session, temporal or knowledge-update rows. Pool
manufacturing is the only lever with headroom.

**Measurement.** `research/lme_llm_judge/qa_bench_main_full_local.json`, 500 rows,
local judge, `contains_gold` from the saved run.

| Type | n | EM | judge | pool has gold | EM given pool | judge given pool |
|---|---|---|---|---|---|---|
| multi-session | 133 | .0977 | .0977 | .0977 | **1.000** (13) | **1.000** |
| temporal-reasoning | 133 | .1729 | .2256 | .2256 | .767 (30) | **1.000** |
| knowledge-update | 78 | .3718 | .3974 | .3974 | .936 (31) | **1.000** |
| single-session-assistant | 56 | .2500 | .3036 | .3036 | .824 (17) | **1.000** |
| single-session-user | 70 | .4714 | .5286 | .5286 | .892 (37) | **1.000** |
| single-session-preference | 30 | .0000 | .7000 | .0000 | - | - |
| overall | 500 | .2240 | .2980 | .2560 | - | - |

The multi-session row is exact: EM = judge = pool recall = .0977. The 13 rows
whose pool contains gold are all answered correctly. There is no selection loss
to recover, and no room for a better ranker, gate or action policy on that
block. Temporal and knowledge-update have pool-conditional judge 1.000 and
EM below it (.767 and .936): the residual there is answer *format*, not
selection.

**Why the earlier candidates were null.** CAG, TCEA, VSR, PCR, AAP, OCM, CEA,
IIMT, OCMC, ASC and BAES all operate after or beside the pool: gates, clocks,
snapshots, plans, actions, credit, certificates, indexes, closure and scheduling.
The pool-conditional table predicts that none can move MS EM, and the tests
found exactly that (CAG .2617 -> .2574 EM; TCEA/VSR zero answer changes; AAP
judge .276 vs forced .266 but EM .200; OCM weak; CEA 5% coverage; OCMC
preference 0). This is a coherent explanation of the null cluster, not a list of
independent failures.

**What it does not say.**
- `contains_gold` is lexical matching over the saved fused candidates; a
  paraphrase in the pool counts as absent. The pool-conditional numbers are
  therefore a lower bound on true semantic pool recall, but the MS equality
  with EM and judge is hard to explain by matching noise alone.
- The local judge is lenient (judge|pool = 1.000 everywhere). EM|pool is the
  stricter number and is still high.
- Preference is not an EM target: the gold is a rubric-style statement
  ("The user would prefer...") while the system emits advice. EM is
  structurally zero; the judge is the only meaningful metric.
- This is one saved run. The per-type pattern should be re-measured on the next
  run before it is treated as a law.

**Consequence for the research loop.** Stop building selectors. Build pool
manufacturers. The next two findings are pool manufacturers; the third is a
rejected capacity source.
