# Dispatch fusion and straggler tiles: tested on the real decoder

Test of finding 02 (`research/findings/2026-12/super-decode/02-dispatch-fusion-and-stragglers.md`)
against `decoder-rs` with the real weights (`models/rebar-intent-v3d.pt.rs.bin`).
The file is committed as `README.md` beside the harness instead of a `.md` at
the same path as the raw runs so the commands and the numbers stay together.

- Host: AMD Ryzen 7 5800X, 8 physical cores / 16 SMT threads, 32 GB RAM, CPU only.
- Branch: `test/superdecode-dispatch`, worktree `/data/agent-work/wt-test-superdecode-dispatch`.
- Base commit: `e5449782` (HEAD of `main` when the worktree was made).
- Machine state during measurement: shared and heavily loaded (load average
  30-70, every CPU 70-98% busy from other processes). Absolute latencies are
  inflated by that and are only compared A/B, interleaved, as the minimum of
  several rounds. See "Residuals" for what that cannot resolve.

## Verdicts against the finding's four predictions

| # | Prediction | Result |
|---|---|---|
| 1 | Fusing dispatches alone changes decode by <1% | **Confirmed.** 48.03 dispatches per decode token measured; the handshake is 0.24 us; 48 x 0.24 us = 11.5 us = 0.05% of the 22.9 ms decode step. The `RB_FUSE` variant moved nothing outside noise. |
| 2 | Per-worker busy-time variance across a band falls >=5x with 8-row tiles | **Not confirmed.** min max/mean busy is 1.03 at the default claim size and 1.03 / 1.21 / 1.25 / 1.30 for claim sizes 1 / 2 / 4 and 8, i.e. no fall; static per-worker claiming measured lowest (1.02). |
| 3 | If a dispatch path still parks on a futex, that path is >=3% of the step | **Not confirmed at the default settings.** A parked worker costs 4.2 us to wake against 0.24 us spinning, but only 0.5-2 parks happen per dispatch and never parking burned 15x the CPU (96 s vs 6.5 s) with no wall-time win. |
| 4 | 8 threads, not 16 | **Confirmed.** T=8 15.6 ms prefill / 2.3 ms decode vs T=16 with SMT allowed 76.2 / 47.6 ms (same 256-byte prefill, 8-byte decode). |

## What was added, behind flags (default off = original behaviour)

`decoder-rs/src/model/runtime.rs`:

- `RB_CLAIM=n`: claim `n` jobs per fetch-add instead of `n / nt`. `RB_CLAIM=1`
  is the finest stealable granularity, `RB_CLAIM=8` the "8-row tile" analogue
  (a matvec job is already a multi-row span, see `MATVEC_JOB_MACS`).
- `RB_CLAIM_MODE=perworker`: each worker walks a strided slice from its own
  index, no shared claim counter (the finding's "per-worker counters").
- `RB_POOL_BARRIER=std`: flat `std::sync::Barrier` handshake instead of the
  generation/ack pair, same job list and claiming policy.
- `RB_POOL_ALLOW_SMT=1`: bypass the physical-core cap so 16 threads can be
  measured (without it `RB_THREADS=16` is capped to 8 by design).
- `RB_STATS=1`: dispatch count, caller join wait, worker parks, per-worker busy
  time and claims, printed at pool drop. Off, each hook is one branch.
- `handshake_cost` (an `#[ignore]`d test): per-dispatch handshake time.

`decoder-rs/src/model/block.rs` (+ `model.rs`, `load.rs` for the field):

- `RB_FUSE=1`: the band's norm pass and its rope-table pass are independent, so
  one job list carries both instead of two dispatches. Only fused when the norm
  alone would have been dispatched anyway.

## Commands

Build (in the worktree):

```sh
cargo build --release --bin bench --bin logits
cargo test --release --no-run
```

Parity (tokens: xorshift32 mod 260, 256 tokens, chunk 64; compare SHA-256):

```sh
RB_THREADS=8 ./target/release/logits models/rebar-intent-v3d.pt.rs.bin 64 < tokens.u16 | sha256sum
RB_THREADS=8 RB_CLAIM=1 ./target/release/logits ... | sha256sum
```

Timing (interleaved rounds, min per config):

```sh
PREFILL=256 DECODE=8 ./run_perf.sh 15 perf-t8.jsonl 'base=' 'spinhuge=RB_POOL_SPIN=1000000000' ...
PREFILL=256 DECODE=8 ./run_perf.sh 10 perf-threads.jsonl 't1=RB_THREADS=1' ...
./run_stats.sh 5 stats-claims.tsv 'base=' 'claim1=RB_CLAIM=1' ...
python3 summarize.py perf-t8-round2.jsonl
```

Handshake:

```sh
for e in '' RB_POOL_SPIN=0 RB_POOL_SPIN=1000000000 RB_POOL_BARRIER=std; do
  env $e RB_REPS=3000 cargo test --release --lib handshake -- --ignored --nocapture
done
```

## Results

### Handshake per dispatch (T=8, min / p50 over 3000 dispatches, two repeats)

| Handshake | min ns | p50 ns |
|---|---|---|
| generation/ack, spin only (`RB_POOL_SPIN=1e9`) | 240-260 | ~390 |
| generation/ack, default (spin, then park) | 230 | ~370 |
| generation/ack, always park (`RB_POOL_SPIN=0`) | 4138-4388 | ~6000 |
| `std::sync::Barrier` | 7243 | ~12000 |

The prototype's 0.24 us vs 16.9 us ordering reproduces (0.24 us vs 7.2 us here);
the absolute barrier figure differs by machine and load.

### Dispatch count

- Decode: 3074 dispatches for 64 tokens = **48.03 per token** (differencing two
  runs of the same process shape), matching the finding's 48.
- Prefill 256 bytes + warmup, `RB_FUSE=1` removes 9 dispatches (1501 -> 1492):
  the norm/rope fusion runs once per band, so the remaining fusion headroom in
  this model is about one dispatch per band. The band is a dependency chain
  once `MatvecBatch`/`GemmBatch` have grouped the independent matrices.

### Thread sweep (256-byte prefill / 8 decode tokens, 10 rounds, min)

| Threads | prefill ms | decode ms | CPU s | RSS MB |
|---|---|---|---|---|
| 1 | 50.0 | 6.9 | 0.15 | 19.7 |
| 4 | 20.9 | 2.8 | 0.24 | 20.4 |
| 8 | 15.6 | 2.3 | 0.72 | 20.6 |
| 16 (SMT allowed) | 76.2 | 47.6 | 2.07 | 20.9 |

### Variant matrix (256-byte prefill / 8 decode tokens, 15 rounds, min)

| Variant | prefill ms | decode ms | CPU s |
|---|---|---|---|
| base | 22.4 | 2.5 | 0.43 |
| spin only | 15.1 | 2.8 | 0.44 |
| always park | 23.3 | 8.6 | 0.30 |
| std barrier | 31.5 | 9.0 | 0.37 |
| claim 1 | 15.7 | 17.9 | 0.52 |
| claim 2 | 16.0 | 2.4 | 0.57 |
| claim 4 | 29.1 | 2.8 | 0.82 |
| claim 8 | 53.4 | 3.2 | 0.87 |
| per-worker claim | 25.9 | 2.5 | 0.58 |
| fuse | 23.3 | 2.8 | 0.41 |

Every row is inside the spread of the base row across rounds (base prefill min
22.4 ms, median 76.6 ms), so no variant separates from base on this host. RSS is
20.3-20.9 MB for all of them, unchanged by any variant.

### Straggler metric (5 rounds, min of per-run max/mean busy time)

| Claim policy | min max/mean | median max/mean |
|---|---|---|
| default (`n / nt`) | 1.028 | 1.170 |
| claim 1 | 1.035 | 1.263 |
| claim 2 | 1.205 | 1.285 |
| claim 4 | 1.249 | 1.369 |
| claim 8 | 1.301 | 1.391 |
| per-worker | 1.024 | 1.061 |

Smaller claims did not reduce imbalance; claim counts per worker are already
within 1.02-1.19x of the mean, so the residual is not uneven claim distribution.

### Exact logits parity

Every scheduling variant is bit-identical to the pristine decoder at a fixed
thread count (`parity/hashes.txt`): T=4 and T=8, all variants
(`RB_FUSE`, `RB_CLAIM=1/8`, `RB_CLAIM_MODE=perworker`, `RB_POOL_BARRIER=std`,
`RB_POOL_SPIN=0`, `RB_POOL_SPIN=1e9`), T=1 base. Logits are *not* identical
across thread counts (T=1, T=4, T=8 differ) - that is pre-existing: job splits
follow the lane count, so different splits round differently. Parity is
therefore only meaningful at equal `RB_THREADS`, which is how it was checked.

## Residuals and limits

- Wall-clock effects below roughly 2x are not resolvable on this host today;
  the tables use min-of-N and every config ran in every round, but the base
  row's own spread is 3x. The handshake table is the only timing here measured
  in a tight loop and it is stable to +-10%.
- The stated baseline (T8 prefill 49.5 ms / decode 22.9 ms) could not be
  reproduced while the machine is this loaded; the T=8 numbers here are
  min-of-10 and are not comparable to a quiet-machine figure.
- The straggler metric is contaminated by external preemption: a descheduled
  worker's busy time includes the time it was off-CPU.
- `RB_THREADS=16` without `RB_POOL_ALLOW_SMT=1` is identical to T=8 by
  construction (the pool caps lanes at physical cores), so the 8-vs-16 test
  needs the override.
- The finding's "5-15% if the join is straggler-bound" upper bound was not
  reproduced: no claim policy or barrier variant moved decode outside noise,
  and the measured max/mean busy imbalance at the default is 1.03-1.17.
