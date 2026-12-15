# Pilot phase 4b — final routing head training report

## Outcome
- Artifact: `organ/semantic_head.npz` (35140 bytes; 14 classes; W=[14, 256] float32; feature dim 256 = concat(l2(last), l2(mean_full)))
- Val (read once after save, never used to tune): tool:action top-1 **0.8100**, recall@3 **0.9671**, routed precision **0.8798**, routing recall on positives **0.6833**, macro recall excl none **0.6407**, false-route rate on negatives **0.0100**, abstention on positives **0.2250**, positives-only top-1 **0.7917**
- Thresholds chosen on TRAIN via grouped 5-fold CV over template_family: tau=0.54, margin_tau=0.32; CV top1 0.8552, macro 0.6963, false-route 0.0497, abstain_pos 0.2104
- Training config: 256-d E1 features + E2 class-weighted CE (power 1.0) + E2 train-only augmentation (3621 rows) + 281 polarity negatives; 6966 fit rows total, train acc 0.9953.

## Exact commands
```
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/integration/select_config.py
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/train_head.py
```

## CV selection table (train OOF only, from select_config.py)
| aug | power | OOF top1 | macro | cond top1 | abstain_pos | FRR | tau | margin |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.8395 | 0.6317 | 0.9602 | 0.1974 | 0.047 | 0.56 | 0.02 |
| 0 | 0.75 | 0.8416 | 0.6508 | 0.9611 | 0.2091 | 0.0499 | 0.5 | 0.3 |
| 0 | 1.0 | 0.8404 | 0.6511 | 0.9669 | 0.2294 | 0.0499 | 0.54 | 0.24 |
| 1 | 0.0 | 0.8491 | 0.6358 | 0.9471 | 0.1592 | 0.0486 | 0.48 | 0.16 |
| 1 | 0.75 | 0.853 | 0.6781 | 0.966 | 0.191 | 0.0491 | 0.48 | 0.3 |
| 1 | 1.0 | 0.8552 | 0.6963 | 0.9722 | 0.2104 | 0.0497 | 0.54 | 0.32 |

Chosen: aug=True power=1.0.

## Per-tool breakdown (val)
| tool | n | top1 | recall@3 | routed rate | routing precision | abstain on positives |
|---|---|---|---|---|---|---|
| books | 40 | 0.25 | 1.0 | 0.85 | 0.2059 | 0.15 |
| expenses | 100 | 0.99 | 1.0 | 0.97 | 1.0 | 0.03 |
| facts | 40 | 0.75 | 0.925 | 0.725 | 0.8276 | 0.275 |
| meds | 70 | 0.7 | 0.9143 | 0.6571 | 0.7826 | 0.3429 |
| meetings | 100 | 0.9 | 0.9 | 0.91 | 0.989 | 0.09 |
| none | 100 | 0.92 | 0.99 | 0.01 | 0.0 | None |
| shopping | 250 | 0.788 | 0.988 | 0.672 | 0.9286 | 0.328 |

## Negative subtypes (val)
- injection: 0/1 false routes
- off_topic_instruction: 0/27 false routes
- other_no_intent: 1/55 false routes
- polarity_negation: 0/17 false routes

## Per-family summary
- families: 27, macro top1 0.7409, min 0.0

## Per-class recall
- books:create: 0.0 (n=30)
- meds:query: 0.0 (n=10)
- meetings:query: 0.0 (n=10)
- shopping:query: 0.4 (n=10)
- shopping:create: 0.625 (n=80)
- facts:create: 0.75 (n=40)
- meds:create: 0.8167 (n=60)
- shopping:delete: 0.8375 (n=80)
- expenses:query: 0.95 (n=20)
- shopping:edit: 0.95 (n=80)
- books:query: 1.0 (n=10)
- expenses:create: 1.0 (n=80)
- meetings:create: 1.0 (n=90)

## Caveats
- Val was evaluated once after the final artifact save; config selection and thresholds came from train-only grouped CV.
- The CV-to-val gap on abstention/false-route remains the weakest part of the pipeline (out-of-family thresholds transfer imperfectly).
- Labels are intended operations from the template generator; surface text noise still applies (data audit).
- Single seed (0), linear head, frozen decoder.
