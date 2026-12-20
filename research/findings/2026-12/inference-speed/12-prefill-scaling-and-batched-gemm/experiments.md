# Experiments

## Test plan
1. Sweep prefill tile size and measure barrier count per prompt. The hypothesis is that small tiles make barrier cost comparable to GEMM work; larger tiles should raise 8-thread throughput toward 150-200 GFLOP/s.
2. Compare static row splits against a work-stealing pool at 4/8 threads. If imbalance is small, prefer a cheaper barrier instead.
3. Measure prefill with 2-4 prompts batched together against the same prompts run sequentially. Batching should amortize weight reads across prompts.
4. Do not enable the f16 weight path for prefill until a batched f16 GEMM exists; it currently loses 2.4x at 8 threads.

## Lightweight CPU experiment (run in this scan)

Command:

```bash
cd /home/eclipse/Documents/GitHub/rebar
for pre in 512 2048 8192; do for t in 1 4 8; do
  RB_THREADS=$t taskset -c 0-$((t-1)) \
    ./decoder-rs/target/release/bench models/rebar-intent-v3d.pt.rs.bin $pre 32
done; done
```

Results (median tok/s over 5 reps): 8 threads stays at ~102 GFLOP/s for 512 and 2048 and falls to ~94 at 8192; 4 threads falls from 91 to 72 GFLOP/s as the prompt grows. Scaling from 1 to 8 threads is 2.4x, leaving roughly 3x of thread scaling unrealized.
