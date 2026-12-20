# FFN-Profile (candidate 04) on the shipped Rebar 3.08M arm

Date: 2026-12-20. Arm: `models/rebar-intent-v3d.pt` (3,079,826 params, byte-level,
d128 / 8 layers / 4 heads / hd32 / FFN 512 per layer / 4-expert top-2 pool,
window 128). CPU only, no GPU, no model servers.

Branch `test/supertrans-ffn-profile`, worktree `/data/agent-work/wt-test-supertrans-ffn`.

**Missing input:** `methods/04-ffn-profile.md` does not exist in the repository (only
`INDEX.md` was ever committed; the four sibling candidate worktrees have the same
gap). The candidate was taken from its INDEX entry: *"Allocate FFN width
non-uniformly by depth from measured intrinsic dimensionality (middle-heavy) at
fixed total params; expected PPL -1-3% at equal params, or -10% params at equal
PPL."*

## Method

- Corpora: `/data/ornith-byte/intent/val.jsonl` (held-out text of the arm's own
  task) packed into 256 non-overlapping windows of 127 input bytes -> 127 next-byte
  targets (the trained window is 128). Two folds: calibrate on even windows,
  evaluate on odd, and the reverse.
- Sensitivity: ablate one block's FFN output (zero) and measure the CE increase on
  the held-out half.
- Intrinsic dimensionality: covariance spectrum of the post-gate hidden
  `h = silu(w1 x) * w3 x` per block over 128 calibration windows
  (participation ratio, rank90/rank99); SVD spectra of `w1`, `w3`, `w2`.
- Importance per hidden unit: loss-aware `|E[h * dCE/dh]|` (`grad`) and magnitude
  `E|h| * ||w2[:, j]||` (`mag`), both from the calibration half only.
- Equal-parameter profiles: rebuild each block's SwiGLU at a per-layer width,
  keeping the top-k units by importance. Every profile sums to the same total
  width, so parameter count and FLOPs are identical by construction.
  Full FFN = 1,572,864 params; at total width 3072 = 1,179,648 (-25%),
  total model 2,686,610.
- Fine-tune: after the width surgery, AdamW (lr 1e-4, wd 0.01, batch 8, seed 0)
  for 150 steps on `/data/ornith-byte/intent/train.jsonl` text, same batches for
  every profile, then held-out CE.

## Result 1: per-layer FFN sensitivity is front-loaded, not middle-heavy

FFN ablation, CE increase on 128 held-out windows (nats/byte):

| layer | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| dCE | +2.7148 | +2.2365 | +0.9821 | +0.3291 | +0.0614 | +0.3275 | +0.3508 | +0.6939 |

Baseline CE 2.12661 (PPL 8.386). The least sensitive FFN is in the middle (L4);
the first two blocks dominate.

## Result 2: intrinsic dimensionality is middle-heavy (the premise holds)

Post-gate hidden covariance, 128 calibration windows:

| layer | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| participation ratio | 21.5 | 35.4 | 69.9 | 92.3 | **112.2** | 103.0 | 35.9 | 7.1 |
| rank90 | 26 | 77 | 173 | 233 | **264** | 269 | 234 | 74 |
| rank99 | 74 | 295 | 414 | 451 | **463** | 464 | 450 | 332 |
| top-1 energy frac | .089 | .069 | .049 | .046 | .041 | .049 | .136 | .362 |

Weight spectra (stable rank): `w1`/`w3` are widest at L0 (50.1/49.6) and ~25-37
elsewhere; `w2` falls monotonically with depth (22.9 at L0 -> 13.5 at L7). So the
middle FFNs occupy the largest activation subspace while being the least
causally load-bearing: intrinsic dimension and ablation sensitivity disagree.

## Result 3: at equal parameters, middle-heavy is the worst allocation

Total width 3072 (uniform 384/layer), `grad` importance, CE increase over the
full-width baseline (paired SE in brackets; `mag` in `ffn_profile.json`):

| profile | widths per layer | fold 0 dCE | fold 1 dCE |
|---|---|---|---|
| uniform | 384 x8 | +0.3466 [.0159] | +0.3232 [.0178] |
| **middle-heavy** | 252,325,454,512,512,454,325,238 | **+0.6252 [.0276]** | **+0.6455 [.0310]** |
| front-heavy | 512,512,478,410,342,318,250,250 | +0.2646 [.0100] | +0.2403 [.0108] |
| edge-heavy | 512,454,325,252,238,325,454,512 | +0.6938 [.0195] | +0.7257 [.0249] |
| sensitivity-matched | 512,512,392,512,512,215,140,277 | +0.2743 [.0107] | +0.2658 [.0103] |

Interpolating each profile onto the uniform-width curve (uniform at 2560, 2816,
3072, 3328, 3584):

| profile | equal-PPL uniform width | reading |
|---|---|---|
| middle-heavy | 2833 (fold 0), 2786 (fold 1) | ~8-9% *less* capacity than uniform |
| uniform | 3072 | reference |
| sensitivity-matched | 3187 / 3171 | +4% |
| front-heavy | 3202 / 3214 | +4-5% |

Middle-heavy at 3072 has the PPL of a uniform model at ~2810, i.e. it needs
roughly 260 fewer width units to reach the same loss as uniform. This rejects the
candidate's "PPL -1-3% at equal params" for this arm; the sign is opposite and the
gap is ~9x its paired SE.

## Result 4: equal parameters plus equal fine-tune: no profile advantage survives

150 steps, same batches, single seed. Held-out CE before -> after:

| profile | pre-FT | post-FT | post-FT PPL |
|---|---|---|---|
| uniform | 2.6183 | 0.7373 | 2.0903 |
| middle-heavy | 2.7606 | **0.7342** | 2.0839 |
| front-heavy | 2.4333 | 0.7461 | 2.1088 |
| full width (no FT) | 2.1323 | - | 8.4340 |

The 0.14-nat middle-heavy deficit before fine-tuning disappears: all three land
within 0.012 nats of each other, middle nominally best by 0.003. That spread is
below the single-seed noise, so this run gives no evidence for a middle-heavy
gain, and it also shows the frozen-weight ranking is not a reliable predictor of
the fine-tuned ranking. The fine-tuned CE (~0.73) is far below the full-width
baseline, so the metric is near a memorisation floor and is underpowered for
profile differences.

## Verdict

Reject candidate 04 for the shipped Rebar arm as a PPL win. The measured premise
is true (middle FFNs have the highest intrinsic dimensionality: participation
ratio 112 at L4 vs 21.5 at L0 and 7.1 at L7), but width should follow marginal
loss, which is front-loaded (L0 +2.71, L4 +0.06 nats). At equal parameters
middle-heavy loses ~0.28 nats to uniform and ~0.36 to front-heavy; after equal
fine-tuning the difference is within noise. No "-10% params at equal PPL" is
available from this profile; if any non-uniform allocation is tried, it should be
front-loaded / sensitivity-matched, worth about +4% effective capacity in the
frozen test.

## Commands and exits

```
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 \
  /home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
  research/prototypes/super-transformers/ffn_profile_probe.py \
  --max-windows 128 --budget 3072 --out research/testing/super-transformers/ffn-profile
# detached; completed, wrote ffn_profile.json, no traceback (708.3 s)

TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 \
  /home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
  research/prototypes/super-transformers/ffn_profile_finetune.py \
  --steps 150 --batch 8 --max-windows 256
# detached; completed, wrote finetune.json, no traceback (1096 s)
```

A foreground smoke run of the same probe (`--max-windows 16`) exited 0. The two
production runs were detached with `nohup`, so their process exit codes were not
captured by the shell; completion is evidenced by the final log line and the
written JSON. Raw logs are `run-probe.log` and `run-finetune.log` beside this file (on disk;
`*.log` is gitignored, so they are not in the commit).

## Residuals

- `methods/04-ffn-profile.md` is absent from the repo; the candidate was
  reconstructed from INDEX.md only.
- No from-scratch training of a middle-heavy arm. The fine-tune is a 150-step,
  single-seed adaptation and is underpowered (post-FT spread < noise).
- One corpus (intent val); general-text and 2k-window arms were not evaluated.
- The host was heavily loaded (load average ~95 on 16 cores), so wall times are
  inflated; CE numbers are deterministic and unaffected.
- Pruning-based equal-parameter tests measure the value of the *last* units, not
  the value of added width; a growth test (middle layers above 512 with
  transplanted units plus fine-tune) was not run.
