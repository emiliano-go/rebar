# Experiments

## Test plan
1. Break the cold load into IO, page faults, allocation and parse with `perf stat` and `/usr/bin/time -v`. If page faults dominate, mmap with huge pages or read the file once sequentially at startup.
2. Measure first-byte latency after a process restart, cold and warm, with the thread pool pre-spawned vs lazily spawned.
3. Re-run the thread sweep while measuring package power; the NPU study suggests frequency/energy tuning can matter more than instructions at this scale.
4. Track resident high-water by phase (load, prefill, decode, prefix cache) and remove the largest fixed allocation.

## Lightweight CPU experiment (run in this scan)

Commands:

```bash
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 0 ./decoder-rs/target/release/loadbench models/rebar-intent-v3d.pt.rs.bin
taskset -c 0-7 env RB_THREADS=8 \
  ./decoder-rs/target/release/bench models/rebar-intent-v3d.pt.rs.bin 2048 128
```

Results: warm load median 8.2 ms (7.4-10.6 ms over 5 runs); the cold bench process reports 86.9 ms, so ~90% of the first load is cold-memory cost. Resident high-water 19.7 MB in `bench` and 37.4 MiB in `prefixbench`, against 12.3 MB of weight bytes.
