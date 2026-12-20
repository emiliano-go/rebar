# Experiments

## Test plan
1. Re-run the thread x precision matrix with the battery attached, not just the bench, so a decode win is accepted only if the answer set is unchanged.
2. Add an int8 per-row weight prototype in `research/scripts/decoder-perf/` (standalone, no product code edit) and compare it with f16 on the same 12.4 MB shape. Gate on logit drift against the f32 dump before any integration.
3. Split the f16 flag by phase: measure f16 only on the decode loop while prefill stays f32. The expected combined result is the f16 decode column with the f32 prefill column.
4. Check whether the f16 prefill regression is the batched-GEMM path by timing `rb_prefill` with a single-token prompt versus a 2048-byte prompt under each precision.

## Lightweight CPU experiment (run in this scan)

Commands:

```bash
cd /home/eclipse/Documents/GitHub/rebar
RB_THREADS=8 REBAR_RS_F16=1 taskset -c 0-7 \
  ./decoder-rs/target/release/bench models/rebar-intent-v3d.pt.rs.bin 2048 128
taskset -c 0 ./decoder-rs/target/release/bw_threads 5
taskset -c 0-7 ./decoder-rs/target/release/bw_threads 5
```

Results (host A, Ryzen 7 5800X, 8C/16T, 32 MiB L3, 12.4 MB weights):

| measurement | 1 thread | 8 threads |
|---|---|---|
| streaming read, 6 MB (L3-resident) | 41.7 GB/s | 63.3 GB/s |
| streaming read, 64 MB (DRAM) | 26.8 GB/s | 46.9 GB/s |
| f16 matvec on the decoder shape | 37.4 GB/s | 51.8 GB/s (2 threads) |
| f32 decode, implied weight traffic | 35.8 GB/s | 55.0 GB/s |

Implied traffic is 12.4 MB x 2,887 tok/s and 12.4 MB x 4,438 tok/s. That is 86% and 87% of the corresponding L3 read ceiling, so decode is already at the memory-hierarchy roofline; only fewer bytes per token can move it.
