# Experiments

## Test plan
1. Adopt a fixed reporting template for decoder experiments: host, thread count and CPU set, warmup, prefill bytes, decode bytes, repetitions, median and min-max, tokens/s and ms/byte and implied GB/s.
2. Interleave configurations rather than running blocks, so frequency drift and background load hit every configuration equally.
3. Pre-declare the metric and the minimum effect size. At 8 threads the measured noise floor is ~10% on decode, so require a 15% gain before integrating.
4. Check every speed claim against the bandwidth roofline (12.4 MB x tok/s versus the measured L3/DRAM ceiling). A number above the ceiling means the measurement, not the kernel, is wrong.

## Lightweight CPU experiment (run in this scan)

Command:

```bash
cd /home/eclipse/Documents/GitHub/rebar
# 15 repetitions of the same configuration, parsed per phase
for r in $(seq 15); do
  RB_THREADS=8 taskset -c 0-7 \
    ./decoder-rs/target/release/bench models/rebar-intent-v3d.pt.rs.bin 2048 128
done
```

Results: 1 thread prefill median 6,414 tok/s (CV 0.8%), decode 2,774 (CV 3.0%); 8 threads prefill 15,729 (CV 3.7%), decode 4,809 (CV 6.6%). Earlier runs of the same 8-thread configuration produced prefill values from 6,590 to 17,426 tok/s, so outliers do occur and a single run is not evidence.
