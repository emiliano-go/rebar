# Finding 12 test: per-band functional budgets

Date 2026-12-20. Branch `test/superdecode-bands`, base `6e5ba6c4`. Worktree
`/data/agent-work/wt-test-superdecode-bands`. CPU-only (AMD Ryzen 7 5800X,
8 physical cores / 16 threads, 512 KiB L2 per core, 32 MiB L3), no model
servers, no GPU. Model: `models/rebar-intent-v3d.pt.rs.bin` (3.08 M params,
8 layers). Shared host: load average moved between 18 and 106 during the runs.

**Band = depth band = one decoder layer** (8 bands). The decoder's own "band"
is the 64-position call chunk; the two are unrelated.

## Verdict

The premise does not hold on this decoder. Cost is homogeneous across bands
(prefill max/median 1.05x at 2k, L2 misses 12.0-14.0% per band), and precision
sensitivity is flat under an f16 cut (top-1 unchanged in every band). Only the
destructive residual-drop probe is heterogeneous (KL 0.47-12.35, 9-11x spread),
and it is not a budgetable precision axis. A per-band budget table therefore
degenerates to a uniform row: the measured gain from per-band allocation over
uniform is 0%, not the expected 5-10%. The one real precision lever is global
f16 weights: **3.0x (512) / 3.5x (2048) decode**, at 0.89-0.91x prefill.

## Method

Instrumentation added on the branch (env-gated, off by default):

- `RB_BAND_PROFILE=1`: one `BAND t0 n layer pre attn out bank ffn pool total`
  line per layer per call, in microseconds (`decoder-rs/src/model/block.rs`,
  `step.rs`).
- `RB_BAND_ONLY=<layer>`: run only that layer of the stack, for per-band L2
  attribution (`block.rs`); `99` runs none.
- `BandProbe`: after a chosen layer, round the residual to f16's 10-bit
  mantissa (`F16`) or drop its residual contribution while still committing
  its KV (`Skip`), then compare logits with the unperturbed run
  (`block.rs`, `handle.rs`, driver `decoder-rs/src/bin/bandprof.rs`).

Commands (all from this directory, `TMPDIR=/data/agent-work/tmp`):

```
cargo build --release --bins                  # in decoder-rs/
./run.sh                                     # first matrix (loaded host)
./run2-lowload.sh                            # interleaved thread matrix
RB_THREADS=1 bandprof <dump> <ctx> <decode> probe|probe-skip src/model.rs
perf stat -e l2_cache_req_stat.ic_dc_miss_in_l2,l2_cache_req_stat.ic_dc_hit_in_l2,instructions,cycles \
  RB_BAND_ONLY=<layer> bandprof <dump> <ctx> 8 l2 src/model.rs
python3 analyze.py                           # -> data/*.csv, data/summary.txt
cargo test --release                          # in decoder-rs/
```

Exits: all **180 runs exit 0** (`logs/exits.txt`), `cargo test --release` exits
0 with **105 tests, 0 failed**. Raw logs are in `logs/` (1.6 MB), derived
tables in `data/`.

## A. Per-band time share

1 thread, median of 5 interleaved reps, 16 decode bytes. Total is summed over
the run; share is per band.

| ctx | phase | total | max/median | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | prefill | 181.7 ms | 1.21x | 13.1% | 10.5% | 13.9% | 15.2% | 11.8% | 13.8% | 12.1% | 9.5% |
| 512 | decode | 35.3 ms | 1.42x | 13.1% | 11.7% | 10.7% | 10.2% | 13.6% | 12.8% | 10.4% | 17.4% |
| 2048 | prefill | 801.4 ms | 1.05x | 12.8% | 13.3% | 12.7% | 12.7% | 12.6% | 12.7% | 11.9% | 11.2% |
| 2048 | decode | 43.1 ms | 1.07x | 14.3% | 13.8% | 11.0% | 11.7% | 13.3% | 13.5% | 8.3% | 14.2% |

Section share of a band's prefill time (1 thread):

- pool (MoE) 50.1-67.9% at 512, 54.5-63.0% at 2048 - the dominant cost in
  every band.
- ffn 17.6-27.7% / 19.8-24.0%, attention 6.6-8.8% / 8.4-11.0%, qkv+pre
  5.9-14.0% / 5.8-9.0%, out projection 1.3-2.1%.
- exact-bank work is nonzero only in L3 and L7: 1.8-2.1% and 2.1-2.6%. That is
  the only depth specialization visible in the profile.

## B. L2 misses

`perf` core events, 1 thread; band value = (run with only that layer) minus
(run with no layer), median of 3.

| ctx | per-band misses | per-band share | full run | L2 hit rate |
|---|---|---|---|---|
| 512 | 2.05-2.37 M | 12.1-14.0% | 16,174,424 misses / 67,074,782 hits | 80.6% |
| 2048 | 5.55-6.02 M | 12.0-13.0% | 48,505,700 misses / 250,532,349 hits | 83.8% |

The isolated-band sums are 104.9% (512) and 95.3% (2048) of the full run's
misses: bands are additive in memory traffic, with no cross-band reuse to
exploit. The full decoder misses L2 on 16-19% of requests.

## C. Margin sensitivity

1 thread, median of 2, prefill row plus 8 decode rows.

- `F16` residual cut, every band, both contexts: top-1 identical 100% of rows,
  max |delta logit| 0.0049-0.0117, mean L1 0.27-0.55, KL printed 0.000e+00
  (< 5e-7), |delta margin| <= 0.0028. No band is precision-sensitive at this
  level.
- `Skip` residual drop: KL 1.34-12.35 at 512 (L5 lowest, L0 highest) and
  0.47-5.34 at 2048 (L6 lowest, L0 highest); top-1 agreement 0-89%. The
  ordering is not stable across contexts except that L0 is most sensitive at
  both and L5/L6 are least.
- Baseline top-1 margins per row were 0.93-5.03 (512) and 0.46-10.49 (2048),
  so the probe is measuring a real margin, not a saturated softmax.

## D. Global f16 weights

Paired f32/f16 runs alternating back to back, 1 thread, median of 5,
ms/byte:

| ctx | f32 prefill | f16 prefill | f32 decode | f16 decode | prefill speedup | decode speedup |
|---|---|---|---|---|---|---|
| 512 | 0.210 | 0.235 | 1.079 | 0.364 | 0.89x | 2.99x |
| 2048 | 0.218 | 0.246 | 1.109 | 0.347 | 0.91x | 3.45x |

## Thread budgets

Per-band times at `RB_THREADS` 1/2/4/8 were collected (`data/time_share.csv`)
but the host is shared, so the absolute scaling is contention-dominated. What
is reproducible:

- At 1 thread, per-band shares are uniform (table A).
- When the host is quiet, 8 threads is not faster than 1 for these batch-1
  calls: a control run measured 0.34 ms/byte prefill at 8 threads against
  0.27-0.65 (median 0.38) at 1 thread. Under load (other jobs on the box),
  8 threads was 6-12x slower than 1 thread (prefill speedup 1->8 per band
  0.08-0.16x).
- Every band picks the same thread count in the counterfactual (T=1 for
  prefill at both contexts; T=1/T=2 mixed for decode), so a per-band thread
  budget is identical to a global thread cap. The "87-97% gain over uniform 8"
  in `data/summary.txt` is entirely the contention effect, not band
  heterogeneity. The pool is shared and bands run sequentially, so giving one
  band fewer threads cannot speed up another.

## Prediction verdicts

1. **Refuted.** Slowest band is 1.05x the median at 2k prefill (needed >=3x);
   1.21x at 512 prefill, 1.42x / 1.07x decode. Decoder bands are
   architecturally identical and measured as such.
2. **Not reproduced.** Cost-proportional allocation equals uniform because
   shares are uniform (`sqrt` of a uniform share is uniform). No band-specific
   thread preference exists, and the spread gets *smaller* from 512 to 2048,
   the opposite of "gain grows with context".
3. **Quality part supported, byte part not measured, and it is dominated.**
   An f16 cut costs essentially nothing in every band, so the lowest-
   sensitivity quartile is certainly < 1% cost. But per-band f16 weight
   loading was not implemented, and global f16 already gives 3.0-3.5x decode
   for a 9-11% prefill loss, leaving a per-band scheme no headroom.
4. **False premise.** The stack is sequential, so every band is on the
   critical path: skipping any band removes its measured 9.5-15.2% prefill
   share from latency. There is no "cheapest band that is not the critical
   path" in this decoder.

## Prefetch budgets

Not testable in this decoder: there is no software prefetch mechanism to tune
(`grep -rn prefetch decoder-rs/src` returns nothing). The L2 data above is the
input such a test would need: miss rate 16-19%, uniform across bands.

## Residual

- Shared host: load average 18-106. Absolute ms vary up to ~20x between
  repetitions; every reported share is a median over interleaved reps. Thread
  scaling cannot be separated from host contention on this machine.
- Per-band L2 is a differential of band-isolated runs against an empty stack,
  not an in-context counter: it drops cross-band cache interaction (the
  sums bracket the full run at 95-105%).
- The precision probe rounds the residual to f16's mantissa without its
  exponent clamp, and `Skip` keeps the band's KV committed; neither is the
  same as loading a band's weights in f16 or skipping a layer.
- No quality battery was run, so the sensitivity numbers are a logit/margin
  proxy, not an accuracy result. Decode shares come from 16 steps and are the
  noisiest column.
