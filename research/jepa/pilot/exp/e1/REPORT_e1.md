# Pilot phase 4, arm E1 — representation and head variants

Date: 15/12/2026. Scope: `research/jepa/pilot/exp/e1/` only; no edits to
`organ/`, `tool_system/`, or existing pilot files.

## Winner

**`l2_last + l2_mean_full`**: L2-normalise the last-position pre-norm hidden
state, L2-normalise the mean of the same last-layer hidden sequence over all
prompt positions, concatenate (256-d), then standardise and use a linear head.

Val (700 rows: 600 positives, 100 negatives; thresholds tau=0.56, margin_tau=0.00
selected on TRAIN-only grouped 5-fold CV):

| metric | hardened baseline `last` (128-d) | `l2_last` (128-d) | **`l2_last+mean` (256-d)** |
|---|---|---|---|
| all-row top-1 | 0.7771 | 0.8000 | **0.8157** |
| conditional (routed) top-1 | 0.8244 (harden report 0.8327) | 0.8603 | **0.8620** |
| tool top-1 (from class map) | 0.7900 | 0.8271 | **0.8400** |
| macro recall excl none | 0.5218 | 0.5647 | **0.6000** |
| recall@3 | 0.9500 | 0.9429 | **0.9529** |
| abstain on positives | 0.1733 | 0.1783 | **0.1683** |
| false-route /100 | 0.05 | 0.01 | **0.01** (polarity 0.00) |
| head + pool latency (p50) | — | — | 0.026 ms (+embed 23.0 ms p50 here) |
| artifact size | 20.6 KB | — | 29.1 KB (`head_best.npz`) |

Candidate artifact: `research/jepa/pilot/exp/e1/head_best.npz` (29,056 B,
schema v2 plus `feature_spec` noting `l2_normalize_hidden: true`,
`pool: concat(l2(h[-1]), l2(h.mean(0)))`, dim 256).
Training script: `e1_save_best.py` (same 3,345 fit rows = 3,064 train + 281
polarity negatives, same Adam 800 full-batch steps, lr 0.05, wd 1e-3, seed 0).
Metrics: `best_metrics.json`.

To adopt it, `organ/semantic_route.py` + `features.py` need the hidden
sequence (the runtime already captures `h: (T,128)` via the `model.norm` hook)
and must return `concat(l2(h[-1]), l2(h.mean(0)))` (256-d) instead of `h[-1]`.
The forward pass is unchanged; extra numpy work is ~0.03 ms. `l2_last` alone
(128-d) needs only per-row L2 normalisation and is the simpler fallback.

## All representation variants (same protocol, linear head)

| feature | dim | all-row top1 | cond top1 | tool top1 | macro | abstain_pos | FRR | recall@3 |
|---|---|---|---|---|---|---|---|---|
| last_L7n (baseline) | 128 | 0.7771 | 0.8244 | 0.7900 | 0.5218 | 0.1733 | 0.05 | 0.9500 |
| last_L5 | 128 | 0.7357 | 0.9040 | 0.7671 | 0.4528 | 0.4133 | 0.02 | 0.9114 |
| last_L3 | 128 | 0.5814 | 0.7619 | 0.6386 | 0.3694 | 0.5783 | 0.20 | 0.8114 |
| last_L1 | 128 | 0.4457 | 0.5011 | 0.4914 | 0.2719 | 0.2567 | 0.29 | 0.6800 |
| mean last 2 | 128 | 0.7400 | 0.8139 | 0.7571 | 0.5343 | 0.2367 | 0.04 | 0.9471 |
| mean last 4 | 128 | 0.6729 | 0.8498 | 0.7057 | 0.4551 | 0.4550 | 0.06 | 0.9000 |
| mean last 8 | 128 | 0.5343 | 0.8116 | 0.6257 | 0.3218 | 0.7717 | 0.01 | 0.8557 |
| mean full | 128 | 0.4814 | 0.6431 | 0.6057 | 0.2971 | 0.5033 | 0.27 | 0.8114 |
| last + mean_full | 256 | 0.7814 | 0.8457 | 0.8057 | 0.5282 | 0.1917 | 0.01 | 0.9386 |
| ngram512 only | 512 | 0.6343 | 0.7259 | 0.8086 | 0.5052 | 0.4383 | 0.06 | 0.8000 |
| last + ngram512 | 640 | 0.6971 | 0.8036 | 0.8686 | 0.5599 | 0.2633 | 0.01 | 0.9286 |
| last + ngram128 | 256 | 0.8114 | 0.9049 | 0.8457 | 0.6503 | 0.2967 | **0.09** | 0.9457 |
| l2_last_L7n | 128 | 0.8000 | 0.8603 | 0.8271 | 0.5647 | 0.1783 | 0.01 | 0.9429 |
| l2_last + mean_full | 256 | 0.7957 | 0.8450 | — | 0.5663 | 0.1950 | 0.01 | — |
| **l2_last + l2_mean_full** | 256 | **0.8157** | **0.8620** | **0.8400** | **0.6000** | **0.1683** | **0.01** | **0.9529** |
| l2_last + ngram64 | 192 | 0.8100 | 0.8979 | — | 0.6471 | 0.2117 | **0.07** | — |

Layer depth: the final layer is much stronger than L5/L3/L1 for routing. Mean
pooling alone is weak; the last position carries the signal, and the mean adds
a few points only when both are L2-normalised. N-gram concat raises raw top-1
but fails the ≤5% false-route gate on val (7–9%).

## Head variants (on `l2_last` or `last+mean_full`)

| variant | all-row top1 | cond top1 | macro | abstain_pos | FRR |
|---|---|---|---|---|---|
| linear on `last+mean_full` | 0.7814 | 0.8457 | 0.5282 | 0.1917 | 0.01 |
| class-weighted linear | 0.7814 | 0.8322 | 0.5827 | 0.2650 | 0.00 |
| MLP-64 | 0.7857 | 0.8043 | 0.5545 | 0.0833 | 0.02 |
| temperature scaling | same as linear (T=1.0 chosen on OOF NLL) | | | | |
| linear on `l2_last` | 0.8000 | 0.8603 | 0.5647 | 0.1783 | 0.01 |
| class-weighted on `l2_last` | 0.7771 | 0.8316 | 0.5513 | 0.1867 | 0.05 |
| MLP-64 on `l2_last` | 0.7071 | 0.6728 | 0.4865 | 0.0167 | 0.12 |

Linear is the best head; MLP and class weighting do not improve and usually
hurt. Temperature scaling chooses T=1.0 (already calibrated). Tool-only
cascade was not needed: the 14-class head's tool top-1 (0.840) is already
better than a 7-class head (0.780) in the hardened report.

## Commands

```
cd /home/eclipse/Documents/GitHub/rebar
OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python research/jepa/pilot/exp/e1/e1_experiment.py
OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python research/jepa/pilot/exp/e1/e1_extra.py
OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python research/jepa/pilot/exp/e1/e1_save_best.py
```

`e1_experiment.py` extracts features once into `features_e1.npz` (4,045 texts,
72 s) and checks parity with `research/jepa/pilot/features.npz` (max diff
0.0). Results: `results_e1.json`, `results_extra.json`, `best_metrics.json`.

## Caveats

- Val (700 rows) was evaluated for ~21 candidates; this is a directional
  comparison and carries selection pressure. Thresholds were chosen on
  train-only grouped CV each time (never val) and stay the same protocol as
  the hardened pilot.
- Single seed (0), linear head only, frozen decoder; the label noise caveat
  from the pilot's data audit still applies to absolute numbers.
- Latency measured on a loaded host (embed p50 23 ms here vs 14.7 ms in the
  harden report); pool+l2+head is 0.026 ms, so the representation change is
  free relative to the forward pass.
- `last+ngram128` (all-row 0.811) and `l2_last+ngram64` (0.810) look strong on
  top-1/macro but fail the false-route gate on val; they are not recommended
  without a re-calibrated negative policy.
- `l2_last + l2_mean_full` needs the runtime to cache the hidden sequence
  instead of only its last position; the hook already sees `h: (T,128)`.
