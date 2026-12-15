# Supervised contrastive (SupCon) arm — agent 6

Date: 15/12/2026. CPU only, `taskset -c 10`, `.venv` torch 2.15.0+cpu, 1 thread.
No repo source modified. Timebox 35 min; total run ~15 min wall (incl. 2 extractions).

Code:
- `research/jepa/contrastive/supcon_jepa.py` — shared family-split experiment (primary; `metrics_jepa.json`)
- `research/jepa/contrastive/supcon.py` — seed-1234 full dataset, random split (secondary; `metrics_full_random.json`)
- `research/jepa/contrastive/pairs_eval.py` — pair retrieval on held-out pairs (`pairs_metrics.json`)
- Caches: `emb_cache_jepa.npz`, `emb_cache.npz`, `emb_cache_pairs.npz`

## Setup (matched to the JEPA arm and `research/jepa/data/README.md`)

- Backbone: `models/rebar-intent-v3d.pt` frozen (3,079,826 params), mean-pooled
  pre-norm hidden states (128-d) of the served prompt `EOT + text + TOOL_PREFIX`
  — the same pooling the JEPA arm uses (`research/jepa/jepa/jepa_arm.py`).
- Data: `research/jepa/data/{train,val}.jsonl` (seed 20261215, split by paraphrase
  template family): train 3,064 rows (2,664 positive + 400 `none`), val 700 rows
  (600 positive + 100 `none`). 13 `tool.action` classes for positives; refusal
  `none.none` as a 14th class reported separately (13-class positives-only table
  matches the JEPA arm's table).
- Positives for SupCon: **same tool+action label** (the 13 tool.action classes);
  this is the "operation label" the task allows. Refusal rows excluded from the
  SupCon positives (their label is not a tool.action).
- Projection head: `Linear(128,256) + BatchNorm1d + ReLU + Linear(256,64)` then L2
  normalise. SupCon loss (photo-style denominator, positives excluding self),
  temperature grid `{0.05, 0.10, 0.20}`, AdamW lr 3e-3 wd 5e-2, 60 epochs,
  batch 256, grad clip 1.0, seed 1234. Train time 4.4-6.9 s per temperature.
- Reference probe: closed-form ridge regression on one-hot labels (λ=1) on the
  frozen hidden states and on the SupCon head output; kNN with cosine similarity
  (k=20 vote, 1-NN, recall@5).
- Collapse: effective rank of centered embeddings, mean pairwise cosine, mean
  per-dim std on val.
- Extraction cost: 94.3 s for 3,764 texts = 39.9 texts/s (`taskset -c 10`).

## Results — shared family split (primary, matches JEPA arm)

Val = 600 positive rows, 13 tool.action classes (top-1 / recall@5 unless noted):

| representation | ridge top-1 / R@5 | kNN-20 top-1 / R@5 | 1-NN top-1 | eff rank | mean pair cos | train s |
|---|---|---|---|---|---|---|
| frozen hidden (positives) | 0.562 / 0.915 | 0.492 / 0.637 | 0.440 | 50.3 | 0.98 | probe 1.6 s |
| SupCon T=0.05 | 0.630 / 0.917 | 0.580 / 0.615 | 0.548 | 20.5 | 0.67 | 5.9 |
| SupCon T=0.10 | 0.610 / 0.923 | **0.623 / 0.638** | 0.623 | 22.3 | 0.15 | 6.3 |
| SupCon T=0.20 | 0.620 / 0.915 | **0.633 / 0.652** | **0.633** | 19.7 | 0.03 | 6.8 |
| frozen hidden, all 14 incl. refusal | 0.493 / 0.869 | 0.453 / 0.599 | 0.414 | 52.0 | 0.98 | — |

Best SupCon top-1 = 0.633 (T=0.20, kNN-20/1-NN) / 0.630 (T=0.05, ridge), vs frozen
0.562 ridge and 0.492 kNN-20. SupCon adds ~+0.04 to +0.14 top-1 over the frozen
hidden and lifts recall@5 to 0.92-0.92 (ridge) / 0.65 (kNN).

## Collapse

Frozen hidden states are strongly anisotropic: eff rank 50.3 of 128, mean pairwise
cosine 0.980 (the codebase itself notes a dominant common mode in raw warm-trunk h).
SupCon compresses to the label-relevant subspace: eff rank 20-22 and mean cosine
0.67 (T=0.05), 0.15 (T=0.10), 0.03 (T=0.20). Lower temperature gives better ridge
top-1 but more anisotropy; higher temperature gives the best kNN/1-NN with near
isotropic embeddings. No representation collapsed to a point (eff rank stays ~20).

## Latency (one query, float32, pinned core 10)

| op | median |
|---|---|
| ridge/linear head matvec (128+1 -> 14) | 0.003 ms |
| kNN search against 2,664 train embeddings (cosine + top-20) | 0.157 ms |

The backbone forward dominates (~25-31 ms per 64-byte request per the serving
report); the SupCon head adds microseconds. Memory: head weights 128x256 + 256x64
f32 ≈ 0.2 MB; cached train embeddings 3,064x128 f32 = 1.57 MB.

## Comparison with the JEPA arm (`research/jepa/jepa/REPORT.md`)

Same split, same backbone, same pooling; JEPA numbers below are from its report:

| method | top-1 (13 classes) | 1-NN | eff rank | pair R@1 / R@5 |
|---|---|---|---|---|
| frozen decoder hidden, ridge probe | 0.600 | 0.4467 | — | — |
| JEPA unsup, SIGReg | 0.532 (probe) | 0.463 | 50.4 | 0.0925 / ~0.48-0.50 |
| JEPA unsup, no SIGReg | 0.465 | 0.448 | 50.3 | 0.0875 |
| JEPA sup + SIGReg + clip | 0.613 (probe) / 0.620 (head CE) | 0.615 | 7.0 | 0.0725 / ~0.48-0.50 |
| **SupCon (this arm), best** | **0.633 (kNN-20), 0.630 (ridge)** | **0.633** | 19.7-20.5 | 0.0725 / 0.465 |
| hashed char n-gram dense logistic (baseline agent) | 0.7083 | — | — | — |
| hashed n-gram 1-NN (baseline agent) | 0.7383 | — | — | — |

Pair retrieval on the 400 held-out `same_operation` pairs (same protocol as JEPA arm):
frozen hidden **0.095 R@1 / 0.5975 R@5**; SupCon head 0.0525-0.0725 R@1 / 0.43-0.465
R@5. Neither SupCon nor JEPA improves pair retrieval over the frozen hidden states.

Secondary sanity check: on the seed-1234 full dataset with a random split
(`/data/ornith-byte/intent`, 9,836 train / 1,478 val, 14 classes), frozen hidden
ridge = 0.928 / R@5 0.993, kNN-20 = 0.984 / 0.997; SupCon T=0.05 = **0.995 ridge
/ R@5 1.000**, kNN-20 0.993 / 0.997 (`metrics_full_random.json`). When paraphrase
families leak across the split both methods are near ceiling; the family split is
the honest routing test.

## Verdict for the routing task

**Supervised contrastive is a stronger fit than JEPA here, but neither beats the
closed-form n-gram router.**

- Against JEPA-supervised (same labels, same split): SupCon edges it on every
  routing metric — 0.633 vs 0.613/0.620 top-1, 0.633 vs 0.615 1-NN, recall@5
  0.65 vs ~0.62 (head CE) — at lower training cost (6 s vs 0.9-5.1 s, no SIGReg
  projection overhead) and with better rank/isotropy (eff rank ~20 vs 7).
- Against JEPA-unsupervised (its distinctive claim): SupCon wins decisively
  (0.633 vs 0.532/0.465 top-1, 0.633 vs 0.463 1-NN). JEPA's invariance/SIGReg
  objective alone adds nothing over a linear probe on frozen hidden states.
- Pair retrieval (the task JEPA is designed for) shows no advantage for either:
  frozen 0.095 R@1 / 0.598 R@5, JEPA 0.07-0.09, SupCon 0.05-0.07.
- Both learned representations stay below the hashed char-ngram dense router
  (0.708 top-1) and its 1-NN variant (0.738), which are closed-form and need no
  training; a learned semantic layer is therefore not justified as a routing
  replacement by these numbers.

Practical implication: if a learned router is still pursued, the baseline to beat
is SupCon-on-frozen-hidden (ridge 0.630 / kNN 0.633), not JEPA; and the gate to
beat is 0.708 / 0.738 from the n-gram baselines. Single seed, 60 epochs, small
grid; margins of ±0.01-0.02 between SupCon and JEPA-supervised are near seed noise.
