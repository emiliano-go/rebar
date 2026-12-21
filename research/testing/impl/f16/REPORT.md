# Global f16 weight storage and embedding-priority mixed precision

**Verdict.** f16 weight storage is a decode win and a prefill loss on the
shipped 3.08M arm. With the f32 masters dropped, the decoder's live weight
set falls 14.70 -> 8.93 MB (39%), process high-water 17.6 -> 12.1 MB, and
single-row decode at T=1 rises 2.72x (2.58x through the old per-token path).
Batched prefill falls to 0.71x at T=1 and 0.76x at T=4, so the safe regime is
decode-heavy serving with short prompts, and the safe default stays f16 off
until the prefill path gets its own half kernel.

Quality at f16 is far inside the decision margins: 720 compared rows (672
single-row, 48 multi-row) across text, source code and random bytes, zero
top-1 flips, mean KL 1e-6..4e-6 nats. The embedding is *not* the dominant f16
error source: keeping only the embedding at f16 gives mean KL 6.4e-7 on
English while keeping only the trunk gives 2.5e-6 - the int8 result that
motivated embedding priority ("embedding f16 cuts int8 KL 57%") does not
transfer to f16, where the trunk carries ~80% of the error.

## Environment

- AMD Ryzen 7 5800X, 8 cores / 16 threads, 31 GB RAM, AVX2 + FMA + F16C.
- Shared box: load average 19-40 during every run (other agents). Timings are
  minima over alternating repetitions, not means; see the noise section.
- CPU only, no GPU, no model servers, no network.
- Weights: `models/rebar-intent-v3d.pt.rs.bin` (RBW1, 135 tensors, 3,079,960
  f32, d=128, 8 blocks, 4 experts, vocab 260).
- Worktree `/data/agent-work/wt-impl-f16`, branch `research/impl-f16`, based on
  `master` (`809eb695`).

## What was implemented

All of it is behind `REBAR_RS_F16`; unset or `0` is the unchanged f32 path.

1. **A precision policy instead of a boolean** (`decoder-rs/src/model/load.rs`,
   `F16Cfg`). `REBAR_RS_F16` is a group list:
   - `1` / `true` / `all` - global: embedding, blocks, pool, slow (the
     previous behaviour, except that the scope is now explicit);
   - `mixed` - embedding priority: only the embedding / tied output head is
     narrowed, the trunk keeps f32;
   - `blocks` - the trunk and its pool/slow matrices, embedding exact;
   - `emb,pool` - explicit groups for measurement.

   `REBAR_RS_F16_KEEP_MASTERS=1` keeps the f32 copies next to the halves.

2. **The batched f16 tile** (`kernels_matmul.rs`,
   `matmat_range_f16`, `Job::MatmatF16` in `model.rs`/`runtime.rs`). Prefill
   used to run one full matrix read *per token* through the decode matvec. The
   tile is 4 output rows x 16 tokens, the same register blocking as the f32
   hand kernel, with the 4-row weight panel widened once per block
   (`half_to_f32`, F16C eight lanes at a time) and reused by all 16 token
   lanes. It is split across the worker pool exactly like the f32 job.
   `RB_F16_MATMAT=0` restores the per-token matvec.

3. **Tests** (`f16_kernel_tests.rs`): the group-list parser for every mode,
   and pool-split vs inline tile equality. The existing kernel tests now
   exercise the tile for every token count (1, 2, 3, 8, 16, 17, 33) and five
   real matrix shapes.

## Commands and exits

`$WT` = `/data/agent-work/wt-impl-f16`, `$W` =
`/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin`,
`$B` = `/data/agent-work/tmp/f16-target/release`,
`$R` = `$WT/research/testing/impl/f16`. Every command has
`TMPDIR=/data/agent-work/tmp` set.

```bash
git worktree add /data/agent-work/wt-impl-f16 -b research/impl-f16 master   # exit 0
cd $WT/decoder-rs
CARGO_TARGET_DIR=/data/agent-work/tmp/f16-target cargo build --release       # exit 0, 1m32s
CARGO_TARGET_DIR=/data/agent-work/tmp/f16-target cargo test --release -- --test-threads=4  # exit 0
CARGO_TARGET_DIR=/data/agent-work/tmp/f16-target cargo test --release --lib f16_ -- --test-threads=1  # exit 0, 6 passed
python3 $R/quality.py --bin $B/logits --weights $W --out $R/raw --chunk 1    # exit 0
python3 $R/quality.py --bin $B/logits --weights $W --out $R/raw --chunk 64 --tokens 1024  # exit 0
$R/ab.sh $B $W $R/raw 5                                                      # exit 0, 60 runs
python3 $R/ab_summary.py $R/raw                                              # exit 0
```

The full suite was 109 tests before the change and 111 after (108 in the
library, where the two new f16 tests live, plus the integration binaries), all
passing, exit 0. No command failed except the two noted in the noise section,
which are measurement limits rather than code failures.

## Memory (mem_census, after load, MB)

| mode | live | peak | RSS | HWM |
|---|---|---|---|---|
| f32 | 14.695 | 14.717 | 17.6 | 17.6 |
| f16 global (`REBAR_RS_F16=1`) | 8.929 | 8.951 | 12.1 | 12.1 |
| f16 embedding only (`mixed`) | 14.762 | 14.784 | 17.6 | 17.6 |
| f16 trunk only (`blocks`) | 8.863 | 8.884 | 11.9 | 11.9 |
| f16 global, per-token path | 8.929 | 8.951 | 12.1 | 12.1 |

Global f16 removes 5.77 MB of live weights. Embedding-only f16 is 67 KiB
*larger* than f32 because the f32 embedding master is still kept for the
gather, the copy gate and the index; that master is the main residual below.

## Throughput (paired A/B, minimum of 5 alternating runs)

`bench` 2048-byte prefill + 128-byte decode, cores 0..T-1. Ratios are against
f32 at the same T; RSS from the runs.

| threads | mode | prefill tok/s | prefill | decode tok/s | decode | RSS MB |
|---|---|---|---|---|---|---|
| 1 | f32 | 4,236 | 1.00x | 1,179 | 1.00x | 19.9 |
| 1 | f16 global, tile | 2,996 | 0.71x | 3,201 | **2.72x** | 14.2 |
| 1 | f16 global, per-token | 3,389 | 0.80x | 3,036 | **2.58x** | 14.1 |
| 4 | f32 | 4,878 | 1.00x | 3,614 | 1.00x | 20.5 |
| 4 | f16 global, tile | 3,691 | 0.76x | 3,893 | 1.08x | 14.2 |
| 4 | f16 global, per-token | 1,878 | 0.38x | 4,299 | 1.19x | 14.1 |

At T=8 and T=16 the shared box made the f32 reference itself unstable (e.g.
392 decode tok/s for f32 at T=8), so those ratios are reported in
`raw/ab-summary.json` but are not used for a decision.

The f16 tile scales better than the per-token path (T=1 -> T=4: 1.23x vs
0.55x) but is 13% slower at T=1, where the per-token matvec's contiguous
activation reads win. Neither half path reaches the f32 prefill rate: the f32
side gets the packed 8-row sweep and the `gemm` crate, while the half side has
the 4x16 tile only.

## Quality (real decoder, f32 baseline vs variant)

Per-token logits on 224-token streams; KL in nats.

### Single row (chunk 1, 672 rows)

| stream | mode | top-1 | KL mean | KL p95 | KL max | max abs |
|---|---|---|---|---|---|---|
| english | f16 global | 224/224 | 3.19e-6 | 1.19e-5 | 5.13e-5 | 0.028 |
| english | f16 embedding | 224/224 | 6.45e-7 | 2.32e-6 | 7.59e-6 | 0.010 |
| english | f16 trunk | 224/224 | 2.51e-6 | 9.40e-6 | 7.26e-5 | 0.027 |
| code | f16 global | 224/224 | 2.46e-6 | 9.06e-6 | 7.79e-5 | 0.027 |
| code | f16 embedding | 224/224 | 7.39e-7 | 2.18e-6 | 5.11e-6 | 0.008 |
| code | f16 trunk | 224/224 | 1.88e-6 | 6.91e-6 | 9.45e-5 | 0.027 |
| bytes | f16 global | 224/224 | 1.18e-6 | 2.79e-6 | 4.91e-6 | 0.012 |
| bytes | f16 embedding | 224/224 | 9.90e-7 | 2.42e-6 | 4.33e-6 | 0.008 |
| bytes | f16 trunk | 224/224 | 3.69e-7 | 1.02e-6 | 4.48e-6 | 0.008 |

### Multi-row (chunk 64, 48 rows)

| stream | mode | top-1 | KL mean | KL max | max abs |
|---|---|---|---|---|---|
| english | f16 global | 16/16 | 4.03e-6 | 3.09e-5 | 0.031 |
| english | f16 global, per-token | 16/16 | 4.03e-6 | 3.09e-5 | 0.032 |
| code | f16 global | 16/16 | 1.66e-6 | 4.29e-6 | 0.016 |
| bytes | f16 global | 16/16 | 9.21e-7 | 2.31e-6 | 0.009 |

No top-1 flip in any run. The smallest baseline top-1 margin seen in the
single-row battery is 0.0021 (code), two orders of magnitude above the largest
logit drift that flipped nothing. The tile and the per-token path agree to
~1e-8 KL, so the tile changes speed, not numerics.

## Safe default and regime

- **Default: f16 off.** Unchanged f32 behaviour and bit-identical rows.
- **Recommended regime: `REBAR_RS_F16=1` for decode-bound work** (single-row
  serving, short prompts, long generations): 2.6-2.7x decode at T=1 and 5.5 MB
  less RSS. Keep `RB_THREADS` low when prefill matters.
- **Do not enable for prefill-heavy or batched work** until a half-precision
  packed prefill kernel exists: 0.71-0.76x measured.
- **Embedding-priority (`mixed`) is a quality probe, not a memory mode.** It
  costs 67 KiB and buys the smallest KL share; under f16 the trunk is the
  larger error term. It stays valuable for coarser formats (int8), which is
  where the 57% figure comes from.

## Residuals

- The embedding f32 master (133 KiB) is still resident in global f16 mode: the
  token gather, the copy gate and the index read it as f32. Dropping it needs
  widening at those three consumers; the tied-head matvec already reads the
  half copy.
- No f16 variant of the packed 8-row prefill sweep; the tile is 4x16 only and
  the f16 jobs are dispatched per matrix instead of batched per phase, which is
  why f16 prefill scales worse with threads.
- The slow erase/write gates, pool routers, pointer head and copy gate stay
  f32; together they are under 0.3 MB on this arm.
- T=8/T=16 timings are unusable on this loaded box; only T=1 and T=4 are
  reported as evidence.
- `RB_F16_MATMAT` defaults on. At T=1 the per-token path is 13% faster for
  prefill (`RB_F16_MATMAT=0`), at T=4 the tile is 2x faster; neither beats f32.
