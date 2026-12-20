# Experiments

## Test plan
1. Instrument the prefix cache under a realistic multi-turn workload and record hit rate, pages, and evictions. Cap concurrent sessions at the measured all-miss capacity to avoid thrashing.
2. Add an f16 KV prototype behind an env flag and run the battery plus logit-drift check against the f32 KV. Accept only if the answer set is unchanged.
3. Compare lazy page commit with the current reservation for a 32-slot server at the 2048 window. Expected: several times more admissible requests, with throughput gain only below CPU saturation.
4. Measure whether long KV actually evicts weights from L3 (perf stat LLC misses with and without a 2048-token request in flight).

## Lightweight CPU experiment (run in this scan)

Command:

```bash
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 0-7 env RB_THREADS=8 \
  ./decoder-rs/target/release/prefixbench models/rebar-intent-v3d.pt.rs.bin 3
```

Results: prefix restore 0.972 ms vs 67.23 ms prefill at 1024 (69x); 0.963 ms vs 124.48 ms at 2048 (129x); 1,163 pages / 4.5 MiB cached; constrained batched decode 7.512 ms/byte vs 9.104 ms/byte per-byte (1.21x); peak RSS 37.4 MiB.
