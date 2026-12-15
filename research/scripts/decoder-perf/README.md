# Decoder perf probes

Scratch binaries from the f16 weight work (14/12/2026). They are not built by
the crate; run each with `rustc -O -C target-cpu=native <file> -o <out>`.

| file | what it measures |
|---|---|
| `f16probe.rs` | f32 vs f16 matvec on a 12.3 MB weight shape, speed and dot error |
| `kern_f16_variants.rs` | 4/6/8-row, unroll, prefetch, aligned and 32-half variants against the shipped kernel; `./kern 0 check` validates them |
| `bw_threads.rs` | 1/2/4-thread row split against 6.2 MB (L3) and 64 MB (DRAM) read controls |
| `bw_sync.rs` | cost of one `WorkerPool`-style job round-trip |
| `attr_geom.rs` | model geometry and per-token weight traffic; needs the crate, run from `decoder-rs` as a temporary `src/bin/` entry |
| `attr_cost.rs` | per-call cost of `dot_avx2`/`axpy_avx2` versus a fused 64-key attention block |
| `attr_silu.rs` | `vdivps` versus reciprocal-plus-Newton in `silu_mul_avx2` |

Conclusions these produced: the shipped 4-row f16 kernel is the fastest variant;
the remaining gap to its isolated 31.8 GB/s is the decoder's mixed call pattern
(17%) plus shared cache and host load; threading buys nothing because one matvec
call is 1-4 us while a thread hand-off is 8.5-21 us; int8 is 24-30x f16's error
against a 0.048 decision margin, so it flips answers.
