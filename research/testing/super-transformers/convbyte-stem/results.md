# ConvByte-Stem on the shipped 3.08M Rebar arm - CPU validation

Candidate 06 from `research/findings/2026-12/super-transformers/INDEX.md`:
depthwise causal conv (k=3-5) before attention for cheap local n-gram features.
Date: 2026-12-20. CPU-only, no GPU, no model server.

## 0. What was tested, and what was missing

The referenced method note `methods/06-convbyte-stem.md` is not in this checkout
(nor in git history): `research/findings/2026-12/super-transformers/` contains only
`INDEX.md`. The candidate was reconstructed from the INDEX row ("Depthwise causal
conv (k=3-5) before attention to supply local n-gram features cheaply", expected
PPL -1-3%, speed -1-3%) plus the two source digests it cites:
`research/prototypes/super-transformers/data/digest/2612.26243.md`
(MultiHeadPalette, causal depthwise Conv1D k=4 as position mechanism) and
`.../2612.00773.md` (PheromoneLM, width-3 depthwise causal conv with dilations
1/4/16). Design choices the missing note would have fixed were therefore made
here and are listed with each arm.

## 1. Setup

- Arm: `models/rebar-intent-v3d.pt` (shipped intent arm), 3,079,826 parameters
  as loaded, d=128, 8 blocks, 4 heads, hd=32, window 128, tile 64, 4 experts
  top-2, slow path levels=4. `use_index=False`, `moe=True`, `zp=True`.
- Checkpoint path: the checkpoint is untracked and absent from the worktree, so
  the scripts default to the primary checkout and accept `REBAR_CKPT`.
- Host: 16 cores, 31 GiB RAM, Python 3.14.10, torch 2.15.0+cpu.
- **Thread count matters by ~100x**: at torch's default 16 threads a
  (1,64) forward took 14.3 s; at 1 thread 0.13 s. Every script pins
  `torch.set_num_threads(1)` and `torch.set_flush_denormal(True)`.
- Corpus (local text, no download): `docs/**/*.md`, `model/*.py`,
  `training/*.py`, `core_py/*.py`; files split by sha256(path) into
  3,170,913 train bytes / 383,912 val bytes. Validation uses 192 fixed
  non-overlapping 128-byte windows = 24,576 held-out bytes.
- Prototype: `conv_stem.py` (residual depthwise causal conv, zero-init weights,
  per-channel scale init 1, SiLU, streaming history buffer carried in
  `state["conv_bufs"]`). `stem` = one conv after the input embedding before
  block 0; `block` = one conv before every block's attention (8x).

Reproduce from the worktree root:

```
# identity / streaming / corpus smoke checks
python research/testing/super-transformers/convbyte-stem/ablate.py \
    --arm stem-k3 --steps 200 --seed 0 --val-windows 192 --out arm.json
# one arm per process; six arms in parallel took ~4.5 min each on this host
# paired speed (25 interleaved rounds, 3 process repeats)
python research/testing/super-transformers/convbyte-stem/speed_paired.py \
    --rounds 25 --out speed_paired_runN.json
```

`TMPDIR=/data/agent-work/tmp` was set for every run; interpreter
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python`.

Worktree/branch: `/data/agent-work/wt-test-supertrans-conv`, branch
`test/supertrans-convbyte-stem`, created with
`git worktree add ... -b test/supertrans-convbyte-stem master` (exit 0).
No push, no change to `master`.

## 2. Correctness of the graft (exact)

| Check | Result |
|---|---|
| max abs logit delta at init, stem k=3 / k=5 / k=3 dil 1,4,16 / block k=3 | **0.0** (bit-identical) |
| full pass vs 2 x 64-byte pass with carried conv state, stem k=5 | max delta **0.0** first half, **0.0** second half |
| same, block k=3 | **0.0 / 0.0** |

The conv is identity at graft because its weights are zero-initialised, and the
gradient still reaches those weights (a zero-init *scale* would have blocked it).
Streaming buffers reproduce a single pass exactly.

## 3. Quality - conv-only adapters on the frozen arm

Protocol: base weights frozen (the loader sets `requires_grad=False`), only the
conv trains; AdamW lr 1e-2, no weight decay, B=4, T=128, 200 steps, identical
seeded batch order for every arm, 3 seeds (0/1/2). CE is nats/byte, PPL=exp(CE).

| arm | stem params | val CE mean [min,max] | PPL | vs frozen |
|---|---|---|---|---|
| frozen base (step 0) | 0 | 11.15134 | 69,657 | - |
| stem-k1 (pointwise control) | 256 | 3.47978 [3.45342, 3.49440] | 32.45 | -7.67 |
| stem-k3 | 512 | 3.26740 [3.23897, 3.29353] | 26.24 | -7.88 |
| stem-k5 | 768 | 3.20130 [3.18696, 3.22392] | 24.56 | -7.95 |
| stem-k3, 3 branches dil 1/4/16 | 1,280 | 3.09187 [3.07839, 3.10366] | 22.02 | -8.06 |
| block-k3 (8 convs) | 4,096 | 2.38257 [2.38022, 2.38642] | 10.83 | -8.77 |

Seed spread within an arm is <=0.04 nats. Decomposition: the pointwise k=1
control already gets most of the gain (input recalibration - the intent arm is
badly calibrated on this corpus), and the purely local part is k3 vs k1
-0.212 nats, k5 vs k1 -0.278 nats, 3-branch vs k1 -0.388 nats. block-k3 is not
parameter-matched (8x) and its win cannot be attributed to locality alone.

400-step check (seed 0, still improving): stem-k3 3.14359, stem-k5 3.07793 -
k5 stays ahead of k3 by 0.066 nats.

## 4. Quality - with the base also training

Protocol as above plus `--train-base`, base lr 1e-5, conv lr 1e-2, 200 steps,
3 seeds. This is the closest match to "would the candidate improve the arm".

| arm | val CE mean [min,max] | PPL |
|---|---|---|
| base only | 2.17779 [2.17396, 2.18372] | 8.827 |
| + stem-k3 | 2.16123 [2.15541, 2.16679] | 8.682 |

Delta CE -0.01656, PPL **-1.64%**. Every stem-k3 seed beats every base seed, so
the direction is consistent, but the size is at the low end of the predicted
-1-3% and this is one corpus at 200 steps in the steep part of the curve.

## 5. Quality - fixed (untrained) kernels, inference only

Same frozen arm, stem k=3 with hand-set kernels and scale 1, no training:

| kernel | val CE | PPL |
|---|---|---|
| none (frozen base) | 11.15134 | 69,657 |
| previous-byte tap | 9.22334 | 10,130.8 |
| uniform [1/3,1/3,1/3] | 9.66711 | 15,789.7 |
| triangular [1,2,1]/4 | 9.69415 | 16,222.5 |

Any local smoothing prior helps this miscalibrated arm, so the sign is not
evidence about a trained stem; the trained k=1 control in section 3 is the
meaningful control.

## 6. Speed - prefill and decode (CPU, PyTorch reference path, 1 thread)

Paired design: all variants in one process, interleaved rounds, same inputs,
CPU time; overhead = median of per-round variant/base ratios over 25 rounds,
repeated in 3 processes. Prefill T=512; decode = 64-byte chunks with carried
state after a 128-byte prefill.

| variant | prefill overhead (3 runs) | decode-chunk overhead (3 runs) |
|---|---|---|
| stem-k3 | +0.5%, +1.9%, +2.8% | -5.3%, -0.1%, +5.4% |
| stem-k5 | +0.9%, +1.1%, +3.4% | -6.4%, -0.7%, +5.2% |
| stem-k3-par | +2.4%, +3.1%, +6.4% | -0.7%, +3.3%, +10.0% |
| block-k3 | +9.5%, +10.5%, +13.0% | +4.5%, +7.7%, +14.9% |

Attribution: the isolated stem costs 0.25 ms per 64-byte chunk (k=3 or k=5) and
0.57 ms (3-branch), against a 23.3 ms base decode chunk - i.e. **~1.1% / ~2.4%
of decode compute**, matching the prefill measurement. Arithmetic cost is
negligible: k=3 adds 384 MACs/byte against ~3.08M MACs/byte of model (0.012%),
so essentially all of the measured overhead is PyTorch kernel/launch cost, and a
fused implementation would be below it. block-k3's 8 convs per tile show up as
the predicted ~10% prefill cost.

A first unpaired run (`speed.json`) had +-10-30% run-to-run spread and is kept
only as evidence that unpaired numbers cannot resolve a 1-3% effect.

## 7. Verdict

Supported on this arm: a k=3-5 depthwise causal stem is exactly identity at
graft, streams exactly, adds 512-768 parameters, and gives a small but
consistent PPL improvement (-1.64% with base training; -0.21 to -0.28 nats over
the pointwise control when adapted alone) at a measured ~1-3% prefill overhead.
The predicted -1-3% PPL is plausible but only the low end was reproduced, and
the dominant part of the adapter gain is input recalibration, not locality.
k=5 is slightly better than k=3; multi-dilation is better still; per-block
placement is the strongest quality result but costs ~10% prefill and is not
parameter-matched.

## 8. Residuals

1. `methods/06-convbyte-stem.md` missing from the checkout and git history;
   the exact candidate spec (activation, placement, init, kernel choice) is
   unknown and was reconstructed - see section 0.
2. Corpus is repository text, not the intent training distribution; absolute
   PPL is high (frozen CE 11.15) and adapter gains are partly recalibration.
3. 200-400 fine-tune steps only; every arm is still improving at its last
   evaluation (stem-k3 3.2935 -> 3.1436 from step 200 to 400).
4. Speed is the PyTorch reference path, not the production Rust decoder
   (`decoder-rs`); the conv overhead there is implementation-dependent and
   expected to be lower when fused. The Rust decoder was not modified or
   rebuilt.
5. True one-byte decode steps are refused by the shipped arm after a tile
   boundary (`ValueError: state of a tile-keyed graft must be tile-aligned:
   t=129 tile=64`); decode was therefore measured in 64-byte chunks, the finest
   granularity the arm allows.
6. One seed for the fixed-kernel runs and the 400-step runs; three seeds for
   the 200-step tables.
7. block-k3 adds 8x the parameters of stem-k3, so its quality win is confounded
   with capacity.
