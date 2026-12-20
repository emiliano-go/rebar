# RoPE-Budget (super-transformers candidate 05) on the shipped Rebar 3.08M arm

Date: 2026-12-20. Worktree `/data/agent-work/wt-test-supertrans-rope`,
branch `test/supertrans-rope-budget` (base `6e5ba6c4`). CPU only, no GPU, no
server, no external model.

Checkpoint: `/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt`,
sha256 `fe88fad2339a96f78661b7c51db7167a629b8c4c3c03e425e3428feeb12494fb`,
3,079,826 params, d128 / 8 layers / 4 heads / head_dim 32 / window 128.
Runtime: torch 2.15.0+cpu, 1 thread, AMD Ryzen 7 5800X (16 threads shared with
other agents; host load average was 60-130 during the runs).

Method note: `research/findings/2026-12/super-transformers/methods/05-rope-budget.md`
is not present anywhere in the checkout or its git history (only `INDEX.md` is
tracked). The design below follows the INDEX entry: phase-off profiling of
per-layer positional demand, nested frequency-pair subsets from one master
bank, allocation under a fixed total pair budget, and NoPE layers as the
zero-coverage endpoint. `head_dim=32` gives 16 pairs per layer and a full
budget of 8 x 16 = 128 pairs.

## Verdict

- Positional demand is strongly non-uniform across layers: phase-off dCE
  (intent val) is L2 +1.786, L1 +0.580, L3 +0.339, L0 +0.328, L4 +0.185,
  L5 +0.064, L7 +0.020, L6 +0.008. L2 alone is 3.1x the next layer.
- The demand is almost entirely in the 8 highest-frequency pairs. Summed over
  layers, pairs 0-7 carry +0.6417 dCE and pairs 8-15 carry -0.0047 dCE (i.e.
  removing any low-frequency pair does not hurt, and on average marginally
  helps).
- Cutting the budget 128 -> 64 pairs uniformly (8 nested high-frequency pairs
  per layer) is free and slightly positive at inference: CE 1.659965 vs
  1.665393 (-0.005429, PPL 5.2643 vs 5.2878, -0.54%); on 512-byte chunks CE
  1.849142 vs 1.856789 (-0.007647, -0.41%). B=96 uniform is CE 1.665129
  (-0.000265), B=32 is 2.464907 (+0.799514).
- The short-row curve peaks at 6 pairs/layer: CE 1.627676 (-0.037717,
  PPL 5.0920 vs 5.2878, -3.70%). That cut is NOT safe on longer positions:
  at 6 pairs the 512-byte-chunk CE is 3.0637 vs 1.8491 at 8 pairs (+1.2146),
  because pairs 6-7 start to matter once positions are long. 8 pairs/layer is
  the knee that is non-worse on both corpora.
- Reallocating the same budget by the measured profile is worse, not better.
  At B=64: uniform nested 1.659965; profile waterfill 1.733315 (+0.0679);
  profile greedy 2.507537 (+0.8421); NoPE alternating 3.275899 (+1.6105);
  anti-profile 5.960852 (+4.2955); NoPE all 7.710367 (+6.0450).
- No layer benefits from upgrading 8 -> 16 pairs. At a fixed uniform-8 base the
  benefit is negative for all 8 layers (-0.000117 to -0.001868). The budget
  should be spent uniformly, not concentrated.
- Length extrapolation: uniform B=64 is neutral to slightly better than full
  RoPE at every measured prefix (64..512 bytes; three-chunk full-prefix CE in
  E8, one-chunk last-32 in E5); NoPE-all and profile/anti allocations are far
  worse. There is no extrapolation gain from layer-wise reallocation on this
  arm.
- Speed at T=512 (1 thread, median of interleaved reps): NoPE-all 1902.6 B/s
  (1.29x baseline), profile-B64 1644.5 B/s (1.12x), uniform-B64 1550.5 B/s
  (1.06x), baseline 1469.4 B/s. At T=128 the differences are within noise
  (1834-1959 B/s).
- After 120 equal adaptation steps (lr 1e-3, batch 4 x 128, same batches), the
  rankings compress but do not reverse: baseline 0.8384 val CE, uniform B=64
  0.8461 (+0.0077), profile greedy 0.9991 (+0.1607), NoPE-all 2.1292
  (+1.2908). The inference-time gain of uniform B=64 is not a durable training
  win; the losses of profile and NoPE allocations are not recovered in 120
  steps either.

## Results

### E1 baseline (CE / PPL)

| corpus | CE | PPL | size |
|---|---:|---:|---|
| intent val rows | 1.665393 | 5.2878 | 60 rows |
| intent val, 512-byte chunks | 1.856789 | 6.4031 | 3 chunks |
| repo docs (OOD reference) | 8.376867 | 4345.4 | 1280 bytes |

The repo-docs corpus is out of distribution for this intent-trained arm
(CE worse than a uniform byte distribution, ln 256 = 5.545), so it is reported
only as a reference and was not used to rank anything.

### E2 per-layer phase-off (all 16 pairs replaced by identity)

| layer | dCE intent | dCE 512-byte chunks | rank |
|---|---:|---:|---:|
| L0 | +0.327596 | +0.426205 | 4 |
| L1 | +0.579831 | +0.838406 | 2 |
| L2 | +1.786318 | +2.224289 | 1 |
| L3 | +0.339003 | +0.509136 | 3 |
| L4 | +0.185239 | +0.212198 | 5 |
| L5 | +0.064009 | +0.062700 | 6 |
| L6 | +0.007932 | +0.015727 | 8 |
| L7 | +0.019696 | +0.016689 | 7 |

The short-row and long-chunk rankings agree exactly.

### E3 per-pair phase-off dCE (intent val)

| layer | p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 | p9 | p10 | p11 | p12 | p13 | p14 | p15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L0 | +0.09852 | +0.03055 | +0.01046 | +0.00136 | +0.02411 | +0.02339 | -0.00868 | +0.00353 | -0.00157 | +0.00057 | +0.00016 | -0.00002 | +0.00000 | +0.00001 | -0.00008 | -0.00001 |
| L1 | +0.04773 | +0.03918 | +0.00182 | -0.00890 | -0.01719 | -0.02986 | -0.00605 | -0.00554 | -0.00114 | +0.00036 | +0.00031 | +0.00022 | -0.00004 | -0.00002 | +0.00000 | +0.00001 |
| L2 | +0.16929 | +0.09033 | +0.02372 | -0.02492 | -0.01255 | +0.00169 | +0.00151 | -0.00895 | -0.00067 | -0.00006 | -0.00001 | +0.00035 | -0.00002 | -0.00008 | +0.00005 | -0.00001 |
| L3 | +0.03808 | +0.02433 | +0.00739 | -0.00553 | +0.00418 | +0.03132 | -0.00350 | -0.00602 | -0.00229 | +0.00042 | +0.00020 | -0.00004 | -0.00025 | +0.00008 | +0.00004 | +0.00004 |
| L4 | -0.00672 | +0.00808 | +0.01710 | +0.01604 | +0.01264 | -0.00601 | +0.00406 | +0.00034 | -0.00001 | -0.00001 | -0.00011 | +0.00001 | -0.00000 | +0.00000 | -0.00000 | -0.00000 |
| L5 | +0.00786 | +0.00952 | +0.01342 | +0.00945 | +0.00162 | +0.00279 | -0.00671 | +0.00150 | +0.00000 | -0.00016 | -0.00001 | +0.00004 | +0.00001 | -0.00000 | -0.00000 | -0.00000 |
| L6 | +0.00482 | +0.01300 | -0.00326 | -0.00720 | -0.00818 | +0.00339 | +0.00300 | -0.00124 | +0.00002 | -0.00007 | -0.00003 | -0.00004 | -0.00000 | -0.00000 | -0.00000 | +0.00000 |
| L7 | +0.00718 | -0.00124 | +0.00890 | -0.00100 | +0.00394 | +0.00112 | -0.00310 | +0.00181 | -0.00091 | +0.00003 | +0.00010 | -0.00003 | +0.00003 | -0.00001 | -0.00000 | -0.00000 |

| layer | pairs 0-7 | pairs 8-15 | pair-sum |
|---|---:|---:|---:|
| L0 | +0.18324 | -0.00094 | +0.18230 |
| L1 | +0.02119 | -0.00030 | +0.02089 |
| L2 | +0.24010 | -0.00044 | +0.23966 |
| L3 | +0.09024 | -0.00180 | +0.08844 |
| L4 | +0.04553 | -0.00013 | +0.04541 |
| L5 | +0.03944 | -0.00013 | +0.03931 |
| L6 | +0.00433 | -0.00012 | +0.00421 |
| L7 | +0.01761 | -0.00079 | +0.01682 |

Note the non-additivity: L1's phase-off cost is +0.5798 but its pair-sum is
only +0.0209, because single-pair removals are compensated by the remaining
pairs. Pair-sum is therefore a poor ranking score for whole-layer decisions,
which E4 confirms.

### E4 fixed-budget allocation (intent CE / 512-byte-chunk CE)

| budget | variant | coverage | CE intent | dCE intent | dCE long |
|---:|---|---:|---:|---:|---:|
| 96 | uniform_nested | 12 each | 1.665129 | -0.000265 | -0.001126 |
| 96 | profile_waterfill | 16/9/16/16/13/12/6/8 | 1.667106 | +0.001713 | +0.027648 |
| 96 | profile_greedy | 16/16/16/16/16/16/0/0 | 1.704130 | +0.038736 | +0.053884 |
| 96 | uniform_interleaved | 12 each | 1.793580 | +0.128187 | +0.522251 |
| 96 | anti_profile | 0/16/0/16/16/16/16/16 | 3.935109 | +2.269716 | +2.597841 |
| 96 | uniform_lowfreq | 12 each | 5.661735 | +3.996341 | +3.986721 |
| 64 | uniform_nested | 8 each | 1.659965 | -0.005429 | -0.007647 |
| 64 | profile_waterfill | 16/4/16/11/6/6/2/3 | 1.733315 | +0.067921 | +0.753995 |
| 64 | profile_greedy | 16/0/16/16/16/0/0/0 | 2.507537 | +0.842144 | +1.107784 |
| 64 | nope_alternating | 16/0/16/0/16/0/16/0 | 3.275899 | +1.610505 | +2.039492 |
| 64 | anti_profile | 0/16/0/0/0/16/16/16 | 5.960852 | +4.295458 | +3.846724 |
| 64 | nope_all | 0 each | 7.710367 | +6.044973 | +5.679642 |
| 64 | uniform_interleaved | 8 each | 3.386217 | +1.720823 | +3.467925 |
| 64 | uniform_lowfreq | 8 each | 7.706959 | +6.041565 | +5.823098 |
| 32 | uniform_nested | 4 each | 2.464907 | +0.799514 | +2.995892 |
| 32 | profile_waterfill | 9/1/12/5/2/2/0/1 | 2.761597 | +1.096204 | +2.237202 |
| 32 | profile_greedy | 16/0/16/0/0/0/0/0 | 3.781726 | +2.116332 | +2.587754 |
| 32 | uniform_interleaved | 4 each | 5.807732 | +4.142339 | +5.439644 |
| 32 | uniform_lowfreq | 4 each | 7.711348 | +6.045954 | +5.691473 |
| 32 | anti_profile | 0/0/0/0/0/0/16/16 | 7.998906 | +6.333513 | +5.566000 |

`uniform_nested` keeps pairs 0..c-1 in every layer; `uniform_lowfreq` keeps
pairs 16-c..15; `uniform_interleaved` spreads c pairs evenly over the bank.
The nested high-frequency subset is the only allocation that is not worse than
full RoPE, and it wins at every budget.

### E5 length extrapolation (probe, CE over the last 32 bytes, one 512-byte chunk)

| variant | 64 | 128 | 192 | 256 | 384 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| baseline_full | 1.086 | 1.650 | 1.424 | 1.166 | 0.414 | 2.580 |
| uniform_B64 | 1.078 | 1.644 | 1.437 | 1.142 | 0.413 | 2.544 |
| profile_greedy_B64 | 2.090 | 2.899 | 2.323 | 2.074 | 1.791 | 3.629 |
| anti_profile_B64 | 5.546 | 7.006 | 7.638 | 6.250 | 3.975 | 5.375 |
| nope_all | 10.631 | 11.384 | 11.978 | 9.446 | 6.670 | 6.677 |

One chunk of 32 scored bytes per length is noisy in absolute value; the
comparison between variants is the usable part. The three-chunk full-prefix
repeat is in `results/rope_budget_curve.json`.

### E6 speed (1 thread, interleaved reps, median)

| T | variant | median ms | min ms | bytes/s |
|---|---|---:|---:|---:|
| 128 | baseline_full | 65.85 | 53.62 | 1943.9 |
| 128 | uniform_B64 | 65.34 | 53.09 | 1958.9 |
| 128 | profile_greedy_B64 | 69.79 | 56.73 | 1834.1 |
| 128 | nope_all | 69.49 | 55.95 | 1842.1 |
| 512 | baseline_full | 348.43 | 296.38 | 1469.4 |
| 512 | uniform_B64 | 330.21 | 259.46 | 1550.5 |
| 512 | profile_greedy_B64 | 311.34 | 257.79 | 1644.5 |
| 512 | nope_all | 269.10 | 264.98 | 1902.6 |

RoPE cost grows with T, so the T=512 column is the meaningful one; T=128 is
dominated by fixed overhead and external load.

### E7 coverage upgrade (uniform 8 -> 16 pairs on one layer)

Uniform-8 base CE: 1.659965 (-0.005429 vs full RoPE).

| layer | benefit of 8 extra pairs | phase-off rank |
|---|---:|---:|
| L0 | -0.001509 | 4 |
| L1 | -0.000753 | 2 |
| L2 | -0.000420 | 1 |
| L3 | -0.001868 | 3 |
| L4 | -0.000192 | 5 |
| L5 | -0.000195 | 6 |
| L6 | -0.000117 | 8 |
| L7 | -0.000792 | 7 |

Every benefit is negative. Spearman(phase-off, upgrade benefit) = -0.429: the
ranking does not transfer, and the highest-demand layers are not the ones that
profit from more pairs.

### E8 uniform nested coverage curve

| pairs/layer | budget | CE intent | PPL intent | marginal dCE | CE 512-byte chunks |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 7.710367 | 2231.36 | n/a | 7.536431 |
| 1 | 8 | 6.693593 | 807.22 | -1.016773 | 7.136513 |
| 2 | 16 | 5.140767 | 170.85 | -1.552826 | 5.796362 |
| 3 | 24 | 3.642749 | 38.20 | -1.498018 | 5.263126 |
| 4 | 32 | 2.464907 | 11.76 | -1.177841 | 4.852680 |
| 5 | 40 | 1.817946 | 6.16 | -0.646961 | 4.181320 |
| 6 | 48 | 1.627676 | 5.09 | -0.190270 | 3.063730 |
| 7 | 56 | 1.643030 | 5.17 | +0.015354 | 1.999925 |
| 8 | 64 | 1.659965 | 5.26 | +0.016934 | 1.849142 |
| 10 | 80 | 1.666081 | 5.29 | +0.006116 | 1.859444 |
| 12 | 96 | 1.665129 | 5.29 | -0.000952 | 1.855663 |
| 14 | 112 | 1.665413 | 5.29 | +0.000284 | 1.856846 |
| 16 | 128 | 1.665393 | 5.29 | -0.000019 | 1.856789 |

The marginal column is the CE cost of adding pair c in every layer. It is
negative up to c=6, turns positive at c=7-8, and is flat (|dCE| < 0.007) from 8
to 16. On the 512-byte chunks the curve needs 8 pairs to converge: 6 pairs is
3.0637, 7 is 1.9999, 8 is 1.8491, 16 is 1.8568. The short-row optimum at 6 is
therefore an artifact of short positions; 8 is the smallest coverage that is
non-worse on both.

Three-chunk length check, full-prefix CE averaged over the 3 chunks:

| variant | 64 | 128 | 192 | 256 | 384 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| c0_nope_all | 7.405 | 7.504 | 7.846 | 8.038 | 7.830 | 7.536 |
| c4 | 4.047 | 4.397 | 4.696 | 4.858 | 4.810 | 4.853 |
| c8 | 3.106 | 2.383 | 2.105 | 2.080 | 1.862 | 1.849 |
| c12 | 3.118 | 2.390 | 2.108 | 2.087 | 1.870 | 1.856 |
| c16_full | 3.118 | 2.390 | 2.109 | 2.088 | 1.871 | 1.857 |
| profile_greedy_B64 | 3.648 | 3.140 | 2.949 | 2.987 | 2.895 | 2.965 |

c8, c12 and c16 are within 0.012 of each other at every length (c8 is the
lowest at 192-512): no length-extrapolation difference between 8 and 16 pairs.

The same B=64 allocation exercise scored by phase-off instead of pair sum:

| variant | coverage | CE intent | CE 512-byte chunks |
|---|---|---:|---:|
| phase_greedy_B64 | 16/16/16/16/0/0/0/0 | 2.003523 | 2.312063 |
| phase_waterfill_B64 | 9/14/16/9/6/4/3/3 | 1.682075 | 2.050498 |
| uniform_nested_B64 (E4) | 8 each | 1.659965 | 1.849142 |

Even the better layer ranking loses to uniform allocation when it concentrates
pairs: the problem is not a bad score, it is that extra pairs do nothing and
zero-pair layers are expensive.

### E9 short adaptation (120 steps, equal batches)

| arm | coverage | init val CE | last-10 train loss | val CE as-trained | val CE full RoPE | train s |
|---|---:|---:|---:|---:|---:|---:|
| baseline_all16 | 16 each | 1.6654 | 0.8103 | 0.8384 | 0.8384 | 117.4 |
| uniform_B64 | 8 each | 1.6654 | 0.8015 | 0.8461 | 0.8462 | 88.1 |
| profile_greedy_B64 | 16/0/16/16/16/0/0/0 | 1.6654 | 0.8934 | 0.9991 | 0.9693 | 53.6 |
| nope_all | 0 each | 1.6654 | 2.2812 | 2.1292 | 1.9953 | 49.2 |

Equal steps, not equal wall time; the NoPE and profile arms train faster
because they do less rotary work. One seed, 120 steps: this shows direction,
not convergence.

## Commands and exits

All runs from
`/data/agent-work/wt-test-supertrans-rope/research/testing/super-transformers/rope-budget`
with `TMPDIR=/data/agent-work/tmp` and
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python` (torch 2.15.0+cpu).

| # | command | exit | output |
|---|---|---|---|
| 1 | `python rope_budget_probe.py --threads 1 --intent-rows 4 --doc-bytes 32 --reps 2 --out /data/agent-work/tmp/rope_smoke.json` | 0 | smoke test of every stage |
| 2 | `python rope_budget_probe.py --threads 1 --out results/rope_budget.json` | 0 | E1-E7, wall 1150.9 s |
| 3 | `python rope_budget_adapt.py --threads 1 --steps 120 --out results/rope_budget_adapt.json` | 0 | E9 |
| 4 | `python rope_budget_curve.py --threads 1 --out results/rope_budget_curve.json` | 0 | E8 curve, length and phase allocation |

Earlier failed attempts, kept for the residual record: the first probe run
crashed in `alloc_waterfill` (`TypeError` from an int/list mix); the second
crashed serialising a bytes corpus name; the first adaptation run had
`requires_grad=False` on the loaded arm (`RuntimeError: element 0 of tensors
does not require grad`). All were fixed before the runs above.

## Residuals

1. `methods/05-rope-budget.md` does not exist in the checkout or git history;
   the method was reconstructed from `INDEX.md`. Exact intended variants may
   differ.
2. These are inference-time interventions on an arm trained with full RoPE,
   plus one 120-step adaptation per arm. A from-scratch train with the
   allocation would be the clean test and was not run.
3. The adaptation is one seed, 120 steps, equal steps rather than equal FLOPs.
4. Only the Python reference arm was measured; the Rust decoder was not
   modified or benchmarked.
5. The repo-docs corpus is OOD (CE 8.38 > ln 256) and was excluded from ranking.
6. Pair-off demand is non-additive (L1: +0.58 phase-off vs +0.02 pair-sum);
   layer decisions should use phase-off, not pair sums.
7. Length numbers use 3 chunks of held-out intent text; the per-length 32-byte
   tail in E5 is noisy in absolute value.
8. The host was heavily loaded (load average 60-130, other agents' jobs), so
   speed numbers carry several percent of noise; all speed runs used one
   thread and interleaved repetitions.
9. The budget is necessarily <= 128 pairs (16 pairs x 8 layers); "reallocation"
   can only move pairs between layers, never add them.
