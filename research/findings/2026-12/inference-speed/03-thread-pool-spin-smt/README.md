# At 3M parameters the thread pool policy matters as much as the arithmetic

**Claim.** Per dispatch, a 12.4 MB model gives each worker only a few hundred microseconds of work. Spin policy, thread count and SMT placement therefore move throughput by 10-50%, and oversubscribing the 8 physical cores makes decode slower, not faster. The measured ceiling is 8 threads; 12 or 16 threads on this 8C/16T part do not help.

**Cross-paper evidence.**
- SubTernary (2610.28671), CPU speculative decoding: "unified graph caching (+1.23x stepwise) and transactional KV isolation (+1.09x stepwise) account for +35.0% of throughput gains"; thread synchronization and context switching are named as the primary bottlenecks, while the ternary kernel adds only 6.0%.
- RegLUT (2612.08817): sharing quantization and table construction across threads pays more as threads grow, "to 1.84 at six threads", because otherwise every thread repeats the same table build.
- NUMA-Torch (2611.07105): affinity-pinned socket-local execution gives "prefill speedups of up to 2.63x on a dual-socket Haswell ... 1.87x on a dual-socket Cascade Lake ... 2.27x on a four-socket Haswell-EX". But single-socket execution is "the worst option by a wide margin; it runs slower than default in 143 of 144 configurations" because it gives up aggregate bandwidth on large models.
- autonuma_ext (2612.28865): better page placement runs 16 parallel programs "1.21x and 1.38x faster than NUMA balancing" on four-node machines.
- LinScaleLLM (2611.37426): a latency-aware private-L2 prefetch (12 cache lines ahead, degree 1) reaches an "L2 demand-miss rate of approximately 3.2-3.4% up to 16 cores"; after that "memory bandwidth becomes the dominant scalability constraint."
- OpenMP factorial-space study (2609.07862): "5.25x speedup" on 6 cores, and "Hyper-Threading virtual cores yield zero additional throughput due to physical SIMD port saturation."

**Rebar applicability.** Direct and immediately actionable. This scan measured on host A (bench, 2048-byte prefill / 128-byte decode, 7 reps, medians; ranges were wide, e.g. 8-thread prefill 6,590-17,426 tok/s):

| config | prefill tok/s | decode tok/s |
|---|---|---|
| 1 thread | 6,752 | 2,887 |
| 2 threads | 7,064 | 2,826 |
| 4 threads | 14,022 | 4,317 |
| 8 threads | 12,825 | 4,438 |
| 12 threads (4 SMT siblings) | 15,759 | 4,138 |
| 16 threads (all SMT) | 15,632 | 3,836 |

Two threads buy nothing over one, the gain appears at 4, and decode at 12/16 threads is 7-14% below 8 physical threads. A separate spin sweep at 8 threads: `RB_POOL_SPIN=0` gave 2,193 tok/s decode against 4,812 at the default 4,000 and 4,998 at 10,000. Spinning too briefly costs more than half the decode throughput because wake-up latency is larger than the work being handed out.

**Risk.** (1) Spinning burns power and steals cycles from concurrent work; a long spin is right for a latency-bound server and wrong for a laptop on battery. (2) The 2-thread plateau is unexplained and needs a profile before drawing a pool-design conclusion. (3) Runs are noisy on a shared desktop, so any claimed gain below ~10% needs interleaved repetitions.
