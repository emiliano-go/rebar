# Pilot phase 4 — arm E2: data, class balance, calibration

Date: 15/12/2026. Scope: `research/jepa/pilot/exp/e2/` only. CPU, `taskset -c 8`,
`OMP_NUM_THREADS=1`. All selection on TRAIN grouped 5-fold CV by
`template_family`; val read once per final candidate (3 finalists evaluated,
see caveat).

## Recommendation

**Ship candidate `cw0.75_noextra`** (`semantic_head_e2_cw0.75_noextra.npz`) if the
hardened runtime stays as-is: it is hidden-only (128-d), drops into
`organ/semantic_route.py` unchanged, and improves every accuracy metric over
hardened v2 while cutting false routes 5 → 2.

| val (700 rows: 600 pos / 100 neg) | hardened v2 | **cw0.75_noextra** | cw0.75_extra | cw1.0_extra |
|---|---|---|---|---|
| top-1 all rows (tool:action) | 0.7771 | **0.8071** | 0.8043 | 0.8057 |
| positives top-1 | 0.780 | 0.785 | 0.780 | 0.785 |
| conditional top-1 (routed pos) | 0.8327 | **0.8938** | 0.8694 | 0.8892 |
| macro recall (excl none) | 0.52 | 0.6054 | 0.6090 | **0.6272** |
| abstention on positives | 0.1733 | 0.2467 | 0.2217 | 0.2933 |
| false-route / 100 negatives | 5 (0.05) | 2 (0.02) | 2 (0.02) | **0 (0.00)** |
| routing F1 | — | 0.7666 | 0.7596 | 0.7363 |
| tau / margin_tau | 0.56 / 0.22 | 0.02 / 0.44 | 0.60 / 0.32 | 0.64 / 0.02 |
| runtime-compatible artifact | yes | **yes** | no (adds 3 dims) | no (adds 3 dims) |

`cw1.0_extra` has the best CV and val macro (0.6272) and zero val false routes,
but abstains on 29.33% of positives (near the 0.30 gate) and needs 3 runtime
features. `cw0.75_extra` keeps abstention lower (22.2%) with the same 2 false
routes, also needs the runtime feature extension. `cw0.75_noextra` is the
drop-in choice: at τ=0.02 the threshold is effectively off and the margin gate
(0.44) + none class do the abstention.

## What worked (train-CV OOF, 5-fold grouped by family)

Fit set = train (3064) + hardened polarity negatives (281) + E2 augmentation
(3621: typo positives 2531, typo negatives 718, mid-sentence negations 372).
Augmentation uses TRAIN-side arguments only; deterministic seed 20261215.

| config | top-1 | macro | cond top-1 | abst pos | FRR |
|---|---|---|---|---|---|
| base CE (hardened v2) | 0.8257 | 0.6115 | 0.9578 | 0.1809 | 0.0470 |
| base + class weights pw 0.5 | 0.8353 | 0.6275 | 0.9558 | 0.1764 | 0.0499 |
| base + class weights pw 1.0 | 0.8419 | 0.6682 | 0.9571 | 0.1869 | 0.0499 |
| base + focal γ=1 / γ=2 | 0.8272 / 0.8308 | 0.6110 / 0.6111 | 0.9613 / 0.9615 | 0.1854 / 0.1809 | 0.0485 / 0.0499 |
| base + extra features (len/words/negcue) | 0.8392 | 0.6301 | 0.9742 | 0.2282 | 0.0499 |
| base + none logit /T (T=0.75 / 1.25) | 0.8152 / 0.8368 | 0.5793 / 0.6321 | 0.9443 / 0.9738 | 0.1776 / 0.2113 | 0.0382 / 0.0499 |
| aug CE | 0.8330 | 0.6290 | 0.9494 | 0.2200 | 0.0486 |
| aug + cw 0.5 | 0.8527 | 0.6980 | 0.9656 | 0.2219 | 0.0497 |
| aug + cw 0.75 | 0.8633 | 0.7241 | 0.9740 | 0.2233 | 0.0497 |
| aug + cw 1.0 | 0.8685 | 0.7432 | 0.9791 | 0.2370 | 0.0497 |
| aug + cw 0.5 + extra | 0.8853 | 0.7308 | 0.9709 | 0.1665 | 0.0491 |
| **aug + cw 0.75 + extra** | **0.8923** | 0.7471 | 0.9741 | 0.1692 | 0.0491 |
| aug + cw 1.0 + extra | 0.8918 | **0.7585** | **0.9797** | 0.2021 | 0.0480 |
| aug + cw 0.5 + noneT 1.25 | 0.8534 | 0.7262 | 0.9825 | 0.2739 | 0.0497 |

Findings:
- **Class weighting** (inverse-count power 0.5–1.0, mean-normalized) is the
  single biggest macro-recall lever: base 0.6115 → 0.6682 at pw 1.0, and
  aug+extra 0.7585 at pw 1.0. Micro top-1 also rises (+1.6 to +4.6 pts).
- **Augmentation** (typos of positives/negatives + mid-sentence negations the
  runtime's leading-polarity screen does not catch) lifts top-1 and macro over
  base and combines well with weighting.
- **Extra features** (normalized byte length/120, word count/20, internal
  negation-cue flag) added on top of aug+cw give the best CV (top-1 0.8923 /
  0.8918, macro 0.7471 / 0.7585) and, at cw0.5, cut abstention from 0.222 to
  0.167. Requires a 3-dim extension to the runtime feature vector.
- **Focal loss** (γ=1, 2) did not beat plain CE on macro (0.611) or top-1.
- **None-logit temperature** helped only at T=1.25 (+1.5 pts top-1, +2 pts
  macro, abstention +3 pts); at T=0.75 it hurt. Not worth the knob.
- **Threshold objective** (F1 vs macro s.t. FRR≤5%) picked the same τ/margin on
  the tested configs; switching to a macro objective changed nothing there.

## Threshold transfer (CV → val)

Nested grouped CV (outer 5 folds; thresholds chosen on inner 4-fold OOF only):

| config | nested top-1 | nested macro | nested FRR | nested abst pos | median tau / margin |
|---|---|---|---|---|---|
| cw0.75_noextra | 0.8633 | 0.7241 | 0.0604 | 0.2647 | 0.58 / 0.36 |
| cw0.75_extra | 0.8910 | 0.7478 | 0.0553 | 0.1802 | 0.64 / 0.36 |
| cw1.0_extra | 0.8923 | 0.7604 | 0.0531 | 0.2568 | 0.62 / 0.46 |

Per-fold chosen thresholds still swing widely (e.g. tau ∈ {0.0, 0.54, 0.62,
0.64, 0.9} for cw1.0_extra), confirming the earlier caveat that out-of-family
threshold transfer is the weakest part of the pipeline: CV top-1 0.89 vs val
0.81, CV abstention ~0.20 vs val ~0.22–0.29.

## Per-class recall (val, recommended cw0.75_noextra)

Strong: expenses:create 1.0, meds:create 1.0, meetings:create 1.0,
shopping:edit 1.0, books:query 0.90, expenses:query 0.90, shopping:delete 0.85.
Weak: meetings:query 0.0 (n=10), meds:query 0.10 (10), shopping:query 0.10 (10),
books:create 0.133 (30), facts:create 0.275 (40), shopping:create 0.6125 (80).
The query classes have only 12 train / 10 val rows each; books and facts remain
the hard tools. Class weighting helped macro overall but did not rescue
meetings:query or the tiny query classes.

Negative subtypes (val): injection 1 → 0 false routes; off_topic 27 → 1;
other_no_intent 55 → 1; polarity_negation 17 → 0.

## Artifacts and commands

```
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/e2/e2_experiment.py prepare
taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/e2/e2_experiment.py cv
# chosen_config.json selects the finalist; then:
taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/e2/e2_experiment.py final
```

- `semantic_head_e2_cw0.75_noextra.npz` — **recommended**, runtime-compatible:
  verified `available()=True`, `policy={'tau':0.02,'margin_tau':0.44}` under
  `REBAR_SEMANTIC_HEAD=...` with the hardened `organ/semantic_route.py`.
- `semantic_head_e2_cw0.75_extra.npz`, `semantic_head_e2_cw1.0_extra.npz` —
  require 3 extra feature dims computed from normalized text
  `[len/120, words/20, internal_negation_cue]` before standardization.
- `aug.npz` (features + rows + stats), `pol_neg.npz`, `cv_results.json`,
  `final_results_*.json`, `chosen_config.json`, `e2_experiment.py`.

## Caveats

- Val was evaluated on 3 finalists (one run each). Configs were selected on
  CV, with cw0.75_noextra preferred for runtime compatibility and lower
  abstention; the extra-feature variants need a runtime change.
- Single seed (0) for head training; augmentation deterministic seed 20261215;
  thresholds selected on TRAIN grouped CV only.
- Labels are generator "intended operation" labels (surface texts unverified);
  typo augmentation preserves intent by construction but tiny label noise is
  inherited.
- Host was loaded; latency was not re-measured here (hardened baseline p50
  14.65 ms; candidate is hidden-only, same cost).
- Class 14 (13 positive + none), not 21.
