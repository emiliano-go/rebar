# Experiments

## Test plan
1. Cap serving at `RB_THREADS=8` and pin to CPUs 0-7. Re-test 12 threads under a real serving workload before keeping the old "8-12 threads" guidance.
2. Raise `RB_POOL_SPIN` from 4,000 to 10,000 and measure decode latency and package power over a 60 s idle-plus-burst trace. The predicted decode gain is 3-5%, with a power cost only while idle.
3. Profile why 2 threads equals 1 thread: count dispatches and time per barrier at 1/2/4/8 threads. If barrier time is a large fraction at 2 threads, the fix is fewer barriers or larger per-worker tiles, not more threads.
4. Try a work-stealing pool only if the per-layer work is imbalanced after (3). Otherwise a static split with a cheaper barrier is the better target.

## Lightweight CPU experiment (run in this scan)

Commands:

```bash
cd /home/eclipse/Documents/GitHub/rebar
for t in 1 2 4 8 12 16; do
  RB_THREADS=$t taskset -c 0-$((t-1)) \
    ./decoder-rs/target/release/bench models/rebar-intent-v3d.pt.rs.bin 2048 128
done
for sp in 0 1000 4000 10000 100000; do
  RB_THREADS=8 RB_POOL_SPIN=$sp taskset -c 0-7 \
    ./decoder-rs/target/release/bench models/rebar-intent-v3d.pt.rs.bin 2048 128
done
```

Median decode tok/s: 1 thread 2,887; 2 threads 2,826; 4 threads 4,317; 8 threads 4,438; 12 threads 4,138; 16 threads 3,836. Spin at 8 threads: 0 -> 2,193; 1,000 -> 4,709; 4,000 -> 4,812; 10,000 -> 4,998; 100,000 -> 4,977.
