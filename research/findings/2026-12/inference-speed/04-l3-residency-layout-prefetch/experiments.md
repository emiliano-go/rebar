# Experiments

## Test plan
1. Run the decoder at window 128 versus window 2048 with the same 2048-byte prefill, and compare decode throughput. The prediction is that the longer window evicts weights and drops decode toward the DRAM ceiling.
2. Measure L3 miss rate (perf stat -e cache-misses,LLC-load-misses) at 1/4/8 threads for prefill and decode. If LLC misses are already low, prefetch work is not the priority.
3. Prototype a next-layer software prefetch in a standalone copy of the matvec (research/scripts/decoder-perf), with lookahead 4/8/12 and degree 1, and compare against the current kernel. Do not integrate until it beats the baseline by more than the run-to-run spread.
4. Try transparent huge pages for the weight mapping (`madvise(MADV_HUGEPAGE)`) and measure load time plus decode throughput.

## Lightweight CPU experiment (run in this scan)

Commands:

```bash
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 0 ./decoder-rs/target/release/bw_threads 5
taskset -c 0-7 ./decoder-rs/target/release/bw_threads 5
```

Results: 6 MB (L3-resident) read 41.7 GB/s on one core and 63.3 GB/s on eight; 64 MB (DRAM) read 26.8 and 46.9 GB/s. Decode's implied weight traffic is 35.8 GB/s at one thread and 55.0 GB/s at eight, i.e. 86-87% of the L3 ceiling. The prediction for step 1 is a decode drop of up to 30% once KV alone exceeds L3.
