# JEPA-style auxiliary head on the 3M intent decoder — short CPU study

## Setup
- Machine: loaded CPU, `taskset -c 11`, `torch.set_num_threads(1)` in `.venv`.
- Start checkpoint: `models/rebar-intent-v3d.pt` (3,079,826 params, window 128, win_kv 128).
- Data: `/data/ornith-byte/intent/train.jsonl`; paraphrase pairs = two different
  texts with the same target (same operation). seed 1234, 512 pairs. Split by
  template family: held out 3 families (`add {bk} to my reading list`,
  `remember that my {c} is {v}`, `what meds did i take`), trained on the other 11.
- Training: Adam lr 1e-4, 120 steps each, batch 8 sequences = 4 pairs × 2 views,
  seq len 128 padded with EOT, mask all ones (same as short-stream recipe).
  Baseline = CE on both views. Aux = CE + 0.1 × (MSE pooled A/B + SIGReg-style
  variance/covariance/characteristic-function regulariser toward N(0,I)).
  Pooled hidden = mean hidden state over the prompt-text positions.
- CPU cost measured: 1.43 s/step for B=8×128 single-thread pinned (120 steps
  ≈ 3 min wall under host load); aux run did not measurably add step time
  (185.8 s baseline vs 171.8 s aux, load noise).

## Results (same seed/steps/data for both)

| metric | start ckpt | baseline CE | CE + JEPA aux (0.1) |
|---|---|---|---|
| train CE first-20 mean | — | 0.1962 | 0.1979 |
| train CE last-20 mean | — | 0.1824 | 0.1847 |
| aux term first-20 → last-20 | — | — | 0.9644 → 0.7818 (−19%) |
| held-out exact (eval_intent greedy, 20 rows, max_new 100) | 16/20 = 80% | 2/20 = 10% | 7/20 = 35% |
| through-target whole (all 1478 val rows) | 1156/1478 = 78.2% | 464/1478 = 31.4% | 651/1478 = 44.0% |
| routing top-1 nearest-neighbour (200 val rows, pooled prompt rep) | — | 80.5% | 82.5% |
| routing top-1 ridge linear probe (200 val rows) | — | 70.0% | 69.0% |

## Reading
- The auxiliary loss did decrease (0.964 → 0.782) without hurting CE; CE traces
  are indistinguishable within noise (0.1979→0.1847 aux vs 0.1962→0.1824 baseline).
- Auxiliary run is better on the CE task after the same 120-step fine-tune:
  through-target +12.6 points (44.0% vs 31.4%), exact 7/20 vs 2/20.
- Routing top-1 from pooled representation is essentially flat (+2.0 pts NN,
  −1.0 pt ridge), so this does not show a routing win.
- Caveat: both 120-step fine-tunes are far below the starting checkpoint
  (78.2% → 31–44%); lr 1e-4 on 512 pairs drifts the model destructively.
  The relative baseline-vs-aux comparison is what is informative here, not the
  absolute level. 20-row exact is noisy; the 1478-row through-target number is
  the robust one. 35-min budget did not allow a lower-lr/frozen-trunk sweep.

## Decision
Evidence is suggestive but NOT sufficient to adopt the JEPA auxiliary head:
the aux term trains and preserves CE, and it beats CE-only on the same
destructive 120-step fine-tune (+12.6 pts through-target), but both runs are
worse than the starting checkpoint and routing is flat. Adopt only after a
non-destructive fine-tune (lower lr or frozen trunk, more steps) confirms the
gap; CPU cost is ~1.4 s/step single-core, with negligible aux overhead.
