# Experiments

## Test plan
1. Measure `decode_many` throughput and per-request inter-token latency at batch 1, 2, 4, 8, 16, 32 on the same prompt set, pinned to 8 physical cores with `RB_THREADS=8`. Report tokens/s, p50 and p99 per-request latency, and KV high-water RSS.
2. Repeat at the 128 and 2048 windows. The prediction from the KV arithmetic is that batch scaling stays linear at 128 and saturates early at 2048 because KV traffic overtakes weight traffic.
3. Add a mixed workload: one 2048-byte prefill arriving every 200 ms while decodes are in flight. Compare unchunked, fixed-chunk and decode-latency-feedback chunking. Record p99 inter-token latency and TTFT.
4. Cap concurrent sessions and replay a burst of 4x the steady-state session count with the prefix cache on; check that hit rate does not collapse.

## Lightweight CPU experiment (not run in this scan)
The bench binary measures a single stream, so batch and interference numbers need the Python serving harness rather than a flag. A minimal version is a script over `organ.decoder_rs` calling `decode_many` with the existing dump and timing each request; no product code change is needed.

Expected: at the 128 window, near-linear throughput to batch 8-16; at 2048, saturation by batch 4-8 as KV exceeds L3. Risk of the experiment: timing noise on a shared desktop, so interleave configurations rather than running them in blocks.
