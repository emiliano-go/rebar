# Learned bandwidth recovers the orthant read; the cone advantage is no longer supported

Date: 2026-12-21 (ninth cycle of the day). Arm: Rebar intent 3.08M byte model.
Branch `research/math-transformers`. CPU-only, one thread.

Status labels: **measured** = ran in a counted numerical experiment;
**modeled** = follows from the stated math; **open** = not settled.

## Pre-registered tests

From cycle 8:

1. Per-dimension learned bandwidth for the orthant read at `N = 512`; kill
   "geometry matters at high load" if perm-full reaches 0.6.
2. A larger PSD seed set at `N = 512`; kill "PSD-superiority" if the mean is
   below 0.15.

## Measured

`probe_learned_bandwidth.py` (`results/learned_bandwidth_psd_seeds.json`), same
optimisation protocol, 10 random value reassignments:

- **Learned bandwidth, orthant, N=512** (one seed): perm-full **0.40**,
  perm-item 0.997. Learned `beta` range 1.54-6.38, mean 2.86 (initialised at
  2). Fixed-bandwidth orthant at the same load was 0.00 at every `beta`.
- **PSD, N=512, nine optimisation seeds**: 0.40, 0.10, 0.20, 0.30, 0.40,
  0.20, 0.20, 0.50, 0.20. **Mean 0.278**, range 0.10-0.50, item 0.997-0.999.

## Verdicts

1. **Geometry-matters is not killed by the letter of the rule**: the learned
   bandwidth reaches 0.40, below the 0.6 threshold.
2. **PSD-superiority is not killed by the letter of the rule**: the nine-seed
   mean is 0.278, above 0.15.
3. **But the cone advantage is no longer supported.** The learned-bandwidth
   orthant read (0.40) is at or above the PSD mean (0.278), inside the PSD
   spread (0.10-0.50). The entire orthant recovery from 0.00 to 0.40 comes
   from adapting the bandwidth per dimension, not from the PSD cone. The
   honest state is a tie at this sample size.

## M1 update (external dedicated test, merged)

The whitening mechanism from the first finding was tested on the real 3.08M
arm by a dedicated matched-arm run and **killed**. 3 seeds: base CE 1.5152 /
BPB 2.1860 / PPL 4.55; base+temperature 1.5145 / 2.1849 / 4.547; whitened
1.9122 / 2.7588 / 6.768; whitened+temperature 1.8672 / 2.6939 / 6.470. Primary
contrast: -23.3%, mean +0.3570 nats, sd 0.0176. The zero-shot -5.2% was
score-scale recalibration (best global temperature on whitened scores -0.4888
beats the matched variant -0.4507; whitening direction alone -0.0285), and
the measured capacity interference is 1.71x, not 16x. `second-moment-attention.md`
now carries this note. M2 stays open: trained `A = 2.43-2.59`, the `A < 1.5`
clause is not triggered, and the needle test was not run.

## Lean check

`MathTransformerProofs/Basic.lean`, headless `lake env lean` (Mathlib
v4.38.0-rc2): **exit 0**. Two new lemmas:

- `orthant_common_scale_tendsto_one`: if every feature dimension has bandwidth
  `t * g_r`, the feature product tends to one as `t -> 0` (the multi-bandwidth
  version of the cycle-8 limit).
- `rank_one_kernel_le`: at zero bandwidth the normalised orthant kernel is the
  all-ones matrix, whose rank is at most one - it can store at most one
  association.

## Falsifiable prediction and kill criterion

**Prediction.** Three learned-bandwidth seeds average 0.4 +- 0.1 perm-full at
`N = 512`, i.e. statistically indistinguishable from the PSD nine-seed mean
0.278 given the PSD spread, and the single-bandwidth `beta = 2` read stays at
0.00.

**Kill.** Kill the PSD-cone explanation of the cycle-5/6/7/8 results if the
learned-bandwidth orthant mean is at least the PSD mean: the cone is then not
the variable that matters. Kill learned bandwidth if three seeds average below
0.2 (then the 0.40 was an outlier and the orthant read really does collapse).

## Assumptions and limits

- One seed for the learned-bandwidth run; the 0.40 could be a lucky
  configuration, exactly like PSD's 0.50 seed.
- Per-dimension bandwidth adds `M = 528` trainable parameters, which the fixed
  bandwidth read does not have.
- `d_v = 32`, unit-norm values, `d = 32`, 10 permutations per configuration.

## Measured / modeled / open

- **Measured:** learned-bandwidth orthant 0.40 at N=512; PSD nine-seed mean
  0.278 (range 0.10-0.50); the two Lean lemmas exit 0; M1 killed externally
  (+0.357 nats, sd 0.0176).
- **Modeled:** at zero bandwidth the kernel is rank one (Lean-checked).
- **Open:** three-seed learned bandwidth; whether any cone-specific advantage
  survives a proper sample; M2 needle test.
