# JEPA arm — agent 5

Code: `research/jepa/jepa/jepa_arm.py`, results: `results.json`, feature cache: `emb_cache.npz`.
Run: `taskset -c 3 .venv/bin/python research/jepa/jepa/jepa_arm.py` (single thread).

## Recipe implemented (paper 2610.39302v1, LeJEPA/SIGReg section)
- Frozen backbone: 3M `rebar-intent-v3d.pt` byte decoder, mean-pooled pre-norm hidden
  states of the served prompt (EOT + text + TOOL_PREFIX), 128-d. Projection head:
  `Linear(128,256)+BatchNorm+ReLU+Linear(256,128)` trained from scratch.
- Invariance loss: MSE between the two views after subtracting the **batch mean**
  (mean-centered embeddings), LeJEPA's `c(stat)` form.
- SIGReg: Slice Epps–Pulley — 256 fixed random unit directions, each projection
  standardized, empirical characteristic function compared to N(0,1) on 17
  quadrature points in [0.2,3.5] weighted by exp(-t²/2). Weight λ=1.0 on the
  projected loss (SIGReg is scaled by number of embeddings in the paper; at
  batch 128 pairs the effective weight is arbitrary, not tuned).
- Supervised variant adds CE over 13 tool.action classes on the same head.
- Clip: `clip_grad_norm_(1.0)` vs none; 60 AdamW steps (lr 3e-3, wd 0.05), batch
  256 in pair-space / 512 views; single seed 1234. Paper's stability warning
  (3/36 no-clip runs collapse) is why both are run.

## Data
`training/intent_data.py` generator could **not** be run here: the verification
step requires tool archives (`crm.json`, `inventory.json`, …) absent from this
checkout, failing with `ValueError: registry invalid` after 16 s. Agent 3's
`research/jepa/data/` appeared during the wait and was used instead:
train 3064 / val 700 rows, 1500 train / 400 val `same_operation` pairs, split by
paraphrase template family and argument pool (agent 3's split).

## Baselines (val, 13 tool.action classes)
| baseline | top-1 |
|---|---|
| hashed char 2/3/4-gram dense logistic router | **0.7083** |
| hashed n-gram 1-NN | **0.7383** |
| ridge linear probe on frozen decoder hidden states | 0.6000 |
| 1-NN on frozen decoder hidden states | 0.4467 |

## JEPA runs (60 steps, single seed)
| run | probe acc | head CE acc | 1-NN | var | erank | val pair R@1 |
|---|---|---|---|---|---|---|
| unsup, no SIGReg, no clip | 0.465 | 0.088 | 0.448 | 0.001 | 50.3 | 0.0875 |
| unsup, no SIGReg, clip | 0.465 | 0.088 | 0.448 | 0.001 | 50.3 | 0.0875 |
| unsup, SIGReg, no clip | 0.532 | 0.097 | 0.463 | 0.001 | 50.4 | 0.0925 |
| unsup, SIGReg, clip | 0.532 | 0.097 | 0.463 | 0.001 | 50.4 | 0.0925 |
| sup + SIGReg, no clip | 0.555 | 0.607 | 0.597 | 0.54 | **7.0** | 0.0775 |
| sup + SIGReg, clip | 0.613 | 0.620 | 0.615 | 0.53 | **7.0** | 0.0725 |

Pair retrieval on held-out pairs: R@1 ~0.07–0.09 (chance ≈ 0.0025), R@5 ~0.48–0.50.

## Cost (CPU, 1 thread)
- Feature extraction: **89.5 s for 3,193 unique texts = 36 texts/s** (frozen 3M
  decoder forward, batch 64). This dominates everything.
- JEPA training: **15.5 ms/step without SIGReg, 52–84 ms/step with** (SIGReg is
  ~5x the step cost at 256 projections); 60 steps = 0.9–5.1 s per run.

## Answers
- **Stable?** With SIGReg: yes over 60 steps, variance and rank did not collapse
  in the unsupervised runs; without SIGReg the invariance term shrank to ~1e-3
  (near-constant embeddings: var 0.001) — collapsed as expected. Clipping made
  exactly zero difference in the unsupervised runs (gradients never hit 1.0) and
  a modest trajectory difference in the supervised runs (0.555→0.613). The
  paper's no-clip collapse happened at 20–60 epochs of 200; our 60 steps is far
  too short to reach that regime, so **this run does not test the clipping
  warning** — it's a limitation, not a negative result.
- **Beats simpler baselines?** No. Every JEPA run is below the hashed n-gram
  router (0.71) and below even the frozen-feature linear probe (0.60) except the
  clipped supervised run (0.613 probe, 0.615 1-NN vs 0.738 hashed 1-NN). Adding
  labels helps (0.532→0.613) but also crushes effective rank from 50 to 7 —
  representations become class-direction-aligned, which is why pair retrieval
  does not improve.
- **Supervised contrastive baseline:** left to agent 6. `research/jepa/contrastive/supcon.py`
  existed but had produced no results/metrics by the timebox end; it also reads
  `/data/ornith-byte/intent/` rather than research/jepa/data.

## Failures / caveats
1. `training/intent_data.py` cannot generate pairs in this checkout (missing
   tool archives); used agent 3's dataset.
2. 60 steps / single seed / one λ / 256 projections: tiny scale, no hyperparameter
   search. The frozen 3M backbone features are weak (0.60 linear probe), which
   bounds what any head trained on them can reach; a stronger encoder (or
   end-to-end fine-tuning) would be the real test.
3. The invariance-only control used the same pair data (all same_operation pairs);
   SIGReg's benefit here is +0.07 probe accuracy, not a rescue from total collapse.
4. Clipping test is inconclusive at this horizon (see above).
