# Testing finding 16 - L2-resident int8 weight shards, kernel-gated

**Verdict: the memory claim holds, the L2-residency mechanism does not gate
throughput, and the predicted 2x needs the integer-dot kernel, not the
i8->f32 FMA kernel.**

| claim | measured | supported? |
|---|---|---|
| int8 shard fits private L2, f32 shard does not | 376 KiB vs 1504 KiB per core, L2 = 512 KiB | yes |
| weights shrink ~4x | 3.11 MB int8 (+96 KiB scales) vs 12.32 MB f32, 98.8% of floats quantized | yes |
| L2 residency changes the row-scaling | `ns/weight` flat from 32 KiB to 3 MiB shards, every kernel | **no** |
| AVX2 i8->f32 keeps int8 >= 2x at 128 rows | 1.00x vs AVX2 f32 (11.4x vs scalar f32) | **no** (only vs scalar) |
| scalar int8 is 2.34x at 1 row | 0.92x (int8 slower) | **no** |
| integer-dot int8 kernel | 2.05x at 128 rows, 1.95x at 1 row vs AVX2 f32 | yes |
| mixed int8 keeps KL < 0.001 | KL mean 0.00225 (english), 0.00109 (code), 0.00056 (bytes) | **no** except bytes |

## Environment

- AMD Ryzen 7 5800X, 8 cores / 16 threads, 512 KiB L2 per core, 32 MiB L3,
  AVX2 + FMA (no AVX-512), `nproc` 16.
- Shared box: load average was 39-47 during every run (other agents). Timings
  are reported as the **minimum** across threads and repeats; medians are shown
  only to document the contention. Ratios use minima.
- CPU only, no model servers, no GPU, no network.
- Worktree `/data/agent-work/wt-test-superdecode-int8`, branch
  `research/test-superdecode-int8`, based on `bfc9128c`.
- Real decoder and weights: `/home/eclipse/Documents/GitHub/rebar`,
  `models/rebar-intent-v3d.pt.rs.bin` (RBW1, 135 tensors, 3,079,960 f32).

## What was tested

Two independent questions, both against the real model:

1. **Representation quality.** Quantize the real weights per output row to
   int8, dequantize back into an RBW1 dump, and run the *unmodified* decoder
   on both dumps. The only difference is the weights, so the logit delta is
   exactly the quantization's.
2. **Kernel throughput.** All real weight floats flattened row-major into the
   finding's exact 24064 x 128 matrix (216 zero pad floats), 8 threads each
   owning a 3008-row shard, R = 1/32/128 activation rows, five kernels:

   - `f32_scalar`, `i8_scalar` - the finding's kernels;
   - `f32_avx2_rb8` - AVX2 FMA, 8 activation rows register-blocked;
   - `i8_fma_avx2_rb8` - AVX2 `vpmovsxbd` + `vcvtdq2ps` + FMA, same blocking;
   - `i8_madd_avx2_rb8` - integer dot (`vpmaddubsw` + `vpmaddwd`), activations
     quantized per row to int8. This is a different numerics contract and is
     reported as a throughput ceiling, not as an equivalent kernel.

   The per-core shard is the same in the 1-thread and 8-thread runs; the
   1-thread runs are the primary kernel measurement on this loaded box.

   Provenance: the finding's original prototype is
   `/data/agent-work/wt-super-decode/research/prototypes/super-decode/rust-dispatch/src/bin/l2shard.rs`
   (synthetic weights, scalar kernel, 8 threads). It was not run here; this
   crate reuses its shape (24064 x 128, 8 shards, row sweep) with real weights
   and the vectorized kernels.

## Commands and exits

All paths absolute; `TMPDIR=/data/agent-work/tmp` for every command.

```bash
# 0. worktree (from the main checkout)
cd /home/eclipse/Documents/GitHub/rebar
git worktree add /data/agent-work/wt-test-superdecode-int8 -b research/test-superdecode-int8
# exit 0, HEAD bfc9128c

# 1. decoder-rs release binaries
cd $WT/decoder-rs
TMPDIR=/data/agent-work/tmp CARGO_TARGET_DIR=/data/agent-work/tmp/int8-target cargo build --release
# exit 0, 36.93 s

# 2. decoder baseline on real weights
OMP_NUM_THREADS=1 /data/agent-work/tmp/int8-target/release/logits \
  $W 1 --bench 100
# exit 0: 100 tokens in 0.019 s, 0.193 ms/token, 5183 tokens/s

# 3. int8 + mixed dumps (dequantized RBW1 copies)
python3 $R/quantize_dump.py $W /data/agent-work/tmp/int8-work/weights-int8-all.rs.bin \
  --mode all --json $R/quant-all.json
python3 $R/quantize_dump.py $W /data/agent-work/tmp/int8-work/weights-int8-mixed.rs.bin \
  --mode mixed --json $R/quant-mixed.json
# exit 0 both

# 4. token streams (224 tokens each: english text, code, fixed-seed bytes)
python3 - <<'PY2'
import struct, random
out = '/data/agent-work/tmp/int8-work'
streams = {
 'english': b"An int8 weight shard keeps each core's matrix resident in its private L2 cache, so rows do not re-read weights from L3 or DRAM. The kernel must widen bytes to floats and reuse each converted weight across several activation rows, otherwise conversion throughput, not bandwidth, sets the pace.",
 'code': open('decoder-rs/src/weight.rs','rb').read()[1200:1800],
 'bytes': bytes(random.Random(1234).randrange(256) for _ in range(224)),
}
for name, raw in streams.items():
    toks = [b for b in raw][:224]
    open(f'{out}/{name}.u16','wb').write(b''.join(struct.pack('<H', t) for t in toks))
PY2
# exit 0

# 5. per-token logits, chunk=1
for dump in base all mixed; do
  case $dump in
    base) P=$W ;;
    all) P=/data/agent-work/tmp/int8-work/weights-int8-all.rs.bin ;;
    mixed) P=/data/agent-work/tmp/int8-work/weights-int8-mixed.rs.bin ;;
  esac
  for s in english code bytes; do
    OMP_NUM_THREADS=1 /data/agent-work/tmp/int8-target/release/logits $P 1 \
      < /data/agent-work/tmp/int8-work/$s.u16 > /data/agent-work/tmp/int8-work/$s.$dump.f32
  done
done
# exit 0

# 6. logit comparison
for v in all mixed; do for s in english code bytes; do
  python3 $R/compare_logits.py /data/agent-work/tmp/int8-work/$s.base.f32 \
    /data/agent-work/tmp/int8-work/$s.$v.f32 --json $R/cmp-$s-$v.json --label $v
done; done
# exit 0

# 7. kernel bench
cd $WT/research/prototypes/super-decode/int8-shards
TMPDIR=/data/agent-work/tmp CARGO_TARGET_DIR=/data/agent-work/tmp/int8-bench-target \
  cargo build --release
# exit 0
taskset -c 2     $BIN $W --threads 1 --rows 1,32,128 --shard 3008 --reps 20 --json   # raw/single.jsonl
taskset -c 0-7   $BIN $W --threads 8 --rows 1,32,128 --shard 3008 --reps 20 --json   # raw/eight.jsonl
taskset -c 2     $BIN $W --threads 1 --sweep --variant i8_fma_avx2_rb8 --json         # raw/sweep.jsonl
taskset -c 2     $BIN $W --threads 1 --shard 3008 --rows 1,32,128 --parity --json    # raw/parity.jsonl
# exit 0 all

# 8. L2 counters
perf stat -e cycles:u,instructions:u,L1-dcache-load-misses:u,\
l2_cache_accesses_from_dc_misses:u,l2_cache_misses_from_dc_misses:u,\
l2_cache_hits_from_dc_misses:u,l2_cache_hits_from_l2_hwpf:u,\
l2_pf_miss_l2_hit_l3:u,l2_pf_miss_l2_l3:u,cache-misses:u \
  taskset -c 2 $BIN $W --no-kernel
# plus the same for --variant i8_fma_avx2_rb8 / f32_avx2_rb8 at --rows 1 and 8, --reps 200
# exit 0; raw/perf.txt
```

One command failed and was replaced: `l2_cache_misses_from_l2_hwpf` is not
available on this PMU (`perf stat` event syntax error, exit 129).

`$WT` = `/data/agent-work/wt-test-superdecode-int8`,
`$W` = `/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin`,
`$R` = `$WT/research/testing/super-decode/int8-shards`,
`$BIN` = `/data/agent-work/tmp/int8-bench-target/release/int8-shard-bench`.

## Throughput

Single thread, one 3008-row shard (the same per-core shard the 8-thread layout
gives each core), minimum of 60 samples per cell:

| variant | rows | median ms | min ms | p90 ms | rows/s (min) |
|---|---|---|---|---|---|
| f32_scalar | 1 | 0.2284 | 0.2212 | 0.8536 | 4378.1 |
| i8_scalar | 1 | 0.2446 | 0.2415 | 0.5014 | 4087.5 |
| f32_avx2_rb8 | 1 | 0.0246 | 0.0236 | 0.0428 | 40657.0 |
| i8_fma_avx2_rb8 | 1 | 0.0292 | 0.0289 | 0.0302 | 34300.6 |
| i8_madd_avx2_rb8 | 1 | 0.0122 | 0.0121 | 0.0122 | 82021.0 |
| f32_scalar | 32 | 7.2344 | 7.0193 | 16.5004 | 4423.3 |
| i8_scalar | 32 | 7.8891 | 7.7255 | 16.9182 | 4056.2 |
| f32_avx2_rb8 | 32 | 0.6421 | 0.6220 | 0.7228 | 49840.0 |
| i8_fma_avx2_rb8 | 32 | 0.6379 | 0.5990 | 1.4031 | 50164.1 |
| i8_madd_avx2_rb8 | 32 | 0.3068 | 0.2759 | 0.3234 | 104303.8 |
| f32_scalar | 128 | 47.1533 | 28.5691 | 62.3723 | 2714.5 |
| i8_scalar | 128 | 33.5887 | 30.6473 | 37.5753 | 3810.8 |
| f32_avx2_rb8 | 128 | 2.6373 | 2.4848 | 3.7280 | 48535.1 |
| i8_fma_avx2_rb8 | 128 | 2.6464 | 2.4966 | 6.6501 | 48368.5 |
| i8_madd_avx2_rb8 | 128 | 1.2757 | 1.2094 | 4.1068 | 100339.3 |

Ratios of minima:

| rows | i8_fma / f32_avx2 | i8_madd / f32_avx2 | i8_scalar / f32_scalar | i8_fma / f32_scalar |
|---|---|---|---|---|
| 1 | 0.82x | 1.95x | 0.92x | 7.65x |
| 32 | 1.04x | 2.25x | 0.91x | 11.72x |
| 128 | 1.00x | 2.05x | 0.93x | 11.44x |

- The finding's scalar table (2.34x at 1 row) does not reproduce: int8 scalar
  is 8% **slower** than f32 scalar here. On this box the 1.54 MiB f32 shard is
  L3-resident (32 MiB L3), and scalar code is limited by load/conversion
  throughput, not by weight bytes.
- The i8->f32 AVX2 kernel is not faster than the equally vectorized f32 kernel
  at any row count. This is structural: per 8 weights the int8 kernel needs
  `vmovq + vpmovsxbd + vcvtdq2ps + FMA`, the f32 kernel needs
  `vmovups + FMA`. Vectorizing f32 removes the same scalar bottleneck that
  vectorizing int8 does, so int8's byte advantage only matters once the kernel
  is bandwidth-bound, which it is not.
- The integer-dot kernel is the only one where the representation pays:
  1.95x / 2.25x / 2.05x over AVX2 f32 at 1 / 32 / 128 rows (2.4-3.7x over
  i8_fma). Its 32 weights cost 2 instructions per row instead of 8 FMAs.
- 8-thread aggregate results (`raw/eight.jsonl`, same shard per core, load
  ~39): per-thread minima match the 1-thread minima, i.e. linear scaling at
  best-case samples; medians are 2-3x worse from descheduling, and the
  `parallelism` column (CPU s / wall s) falls to 3-4 at 128 rows. The aggregate
  throughput number is therefore contention-limited, not kernel-limited.

## L2 residency and CPU

`ns/weight` at rows=1, single thread, minimum over 3-400 reps. Flat curves
mean shard size (and therefore L2 residency) does not change throughput:

| shard rows | int8 KiB | f32 KiB | i8_fma ns/w | f32_avx2 ns/w | i8_madd ns/w |
|---|---|---|---|---|---|
| 256 | 32 | 128 | 0.073 | 0.055 | 0.031 |
| 512 | 64 | 256 | 0.072 | 0.055 | 0.031 |
| 1024 | 128 | 512 | 0.073 | 0.054 | 0.031 |
| 1504 | 188 | 752 | 0.073 | 0.056 | 0.030 |
| 2048 | 256 | 1024 | 0.073 | 0.055 | 0.030 |
| 3008 | 376 | 1504 | 0.071 | 0.055 | 0.030 |
| 4096 | 512 | 2048 | 0.071 | 0.055 | 0.031 |
| 6016 | 752 | 3008 | 0.071 | 0.056 | 0.030 |

The f32 shard crosses the 512 KiB L2 at 1024 shard rows and 8 MiB at 2048, yet
`ns/weight` does not move. The kernel is ALU-throughput-bound at every size.

perf counters (single thread, shard 3008, 200 reps; events are multiplexed and
the run includes a one-time setup of ~310 M instructions, so only the
int8-vs-f32 contrasts are meaningful):

| run | L2 accesses (dc) | L2 demand misses | demand miss rate | L2 pf hits | pf miss -> L3 | pf miss -> L3+DRAM |
|---|---|---|---|---|---|---|
| setup only | 0.82 M | 13.6 k | 1.7% | 0.58 M | 5.1 k | 400 k |
| int8 rows=1 | 2.75 M | 30.6 k | 1.1% | 1.50 M | 0.10 M | 0.43 M |
| f32 rows=1 | 5.51 M | 40.8 k | 0.7% | 1.17 M | 2.79 M | 0.38 M |
| int8 rows=8 | 3.15 M | 72.9 k | 2.3% | 3.06 M | 1.33 M | 0.40 M |
| f32 rows=8 | 6.54 M | 81.3 k | 1.2% | 5.81 M | 5.13 M | 0.44 M |

- Prediction 2's int8 half holds: the int8 shard is served from L2, with only
  ~0.03 M net prefetch misses to DRAM at rows=1, versus ~2.8 M net L3 fills for
  f32. Its f32 half does not: the f32 shard's *demand* L2 miss rate is 0.6-1.2%,
  not >30%, because the L2 prefetcher hides the capacity misses (they appear as
  prefetch fills from L3 instead).
- IPC is 2.4-3.0 in every configuration; cycles per weight are within noise
  between int8 and f32 at equal rows. No configuration is near memory-bound.

## Quality (real decoder, real weights)

224 tokens per stream, chunk=1 (per-token logits), compared with the f32 dump.
`exact` = bit-identical logits. `parity` = max abs / max ULP. KL is
KL(f32 || int8) per position.

| mode | stream | exact | max abs | max ULP | top-1 | KL mean | KL max | KL p95 |
|---|---|---|---|---|---|---|---|---|
| all | english | 0.00e+00 | 0.9145 | 2290419072 | 0.9732 | 0.002346 | 0.039102 | 0.008860 |
| all | code | 0.00e+00 | 1.1756 | 2309834752 | 0.9866 | 0.001148 | 0.030856 | 0.004179 |
| all | bytes | 3.43e-05 | 0.3875 | 2319565824 | 1.0000 | 0.000600 | 0.017792 | 0.000181 |
| mixed | english | 0.00e+00 | 0.9056 | 2314065088 | 0.9732 | 0.002246 | 0.034874 | 0.008632 |
| mixed | code | 0.00e+00 | 1.1734 | 2297959936 | 0.9866 | 0.001093 | 0.031668 | 0.003772 |
| mixed | bytes | 0.00e+00 | 0.3784 | 2307236096 | 1.0000 | 0.000557 | 0.017062 | 0.000174 |

- `all`: per-row symmetric int8 on every matrix except `emb.weight`
  (98.8% of floats, 3.11 MB + 96 KiB scales).
- `mixed`: additionally keeps `blocks.7.*`, `pc_head`, `norm`, `slow.*` f32
  (87.1% quantized, 2.74 MB + scales). It buys only 4-7% KL, so the error is
  spread across the many 128-wide matrices rather than concentrated in the head.
- Top-1 is high but not exact, and KL is 2-4x above the finding's 0.001 target
  on natural text. The large `max abs`/`max ULP` come from rare positions with
  big logit swings, not from a systematic offset (KL mean is 3 orders below
  KL max).
- Kernel parity (one shard, rows 1 and 128): `f32_avx2` vs `f32_scalar`
  max abs 2.7e-5 (4.4e3 ULP at 1 row), `i8_fma` vs `i8_scalar` 4.8e-6
  (1.7e3 ULP), `i8_madd` vs `i8_scalar` 0.28 (activation quantization, as
  expected). No bit-identical path exists between FMA and mul+add orderings.

## Against the finding's falsifiable predictions

1. *"With an AVX2 i8->f32 kernel, the int8 shard stays >=2x at 128 rows (the
   scalar version falls to 1.23x)."* - **Not as a representation win.**
   i8_fma is 1.00x an AVX2 f32 kernel at 128 rows (0.82x at 1 row). It is 11.4x
   the f32 *scalar* kernel, but f32 AVX2 is 12.5x scalar, so the entire gain is
   vectorization. Only the integer-dot kernel beats AVX2 f32 (2.05x).
2. *"Per-core L2 demand-miss rate falls below 10% for the int8 shard and stays
   above 30% for f32."* - **Half true.** int8 is 1.1% (yes), f32 is 0.7% (no,
   prefetcher-hidden). Residency differs (L3 fill traffic 2.8 M lines f32 vs
   0.1 M int8) but throughput does not.
3. *"Mixed int8 with f16 embedding/head keeps KL < 0.001 at 3.7 MB."* -
   **Not supported on text.** With the embedding and head already f32 (a
   stronger budget than f16), KL mean is 0.00225 / 0.00109 / 0.00056 on
   english / code / bytes. Only the random-bytes stream passes.

## Residual

- Kernel activations are a fixed pseudo-random stream in [-1,1], not captured
  decoder hidden states; the decoder-side runs cover weights but not
  activation distributions.
- Shared box under load average 39-47: minima are robust, medians and the
  8-thread aggregate are not. Absolute GFLOP/s figures are contention-limited.
- perf events are multiplexed and include ~310 M instructions of weight
  parsing/quantization setup, so the counter table is used only for
  int8-vs-f32 contrasts.
- Quantization is plain per-row symmetric int8. Group scales, GPTQ or
  activation-aware schemes would lower KL; the measured KL is a baseline, not
  the best achievable for this representation.
- The `i8_madd` ceiling quantizes activations to int8; its end-to-end quality
  impact was not measured, only its throughput and its kernel-level deviation.
- The decoder quality runs are single-threaded (0.193 ms/token baseline);
  serving throughput was out of scope.
