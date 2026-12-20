# At 3M parameters, fixed costs and measurement noise rival the arithmetic

**Claim.** For small models, latency is poorly predicted by parameter count or FLOPs; startup, cold caches, dispatch, DVFS and framework overhead are a large share of the total. The published edge studies consistently find that the best backend depends on the phase and the constant terms, not on the model size. Rebar should optimize load/cold-start and thread configuration before chasing kernel throughput.

**Cross-paper evidence.**
- MobileLLM-Flash (2603.15954): across its search, Kendall tau between real measured latency and parameter count is only 0.40 for both prefill and decode (0.46/0.55 for FLOPs). Latency-guided architecture search yields "up to 1.8x and 1.6x faster prefill and decode on mobile CPUs with comparable or superior quality."
- When NPUs Are Not Always Faster (2605.27435): CPUs outperform NPUs in compute-intensive prefill "up to 1.6x", while NPUs accelerate memory-bound decode only "1.05-1.2x"; increasing NPU offload raises energy "up to 51%."
- Is Your NPU Ready for LLMs? (2607.05475): framework-induced gaps reach "up to 10x" on NPUs; there is a "phase split" where NPUs excel at prefill and CPUs win memory-bound decode; tuning CPU frequency alone reduces energy "up to 39.7%."
- Edge continuum measurement (2609.08307): CPU-only execution is "consistently dominated in latency for our workload"; parameter count and weight-file size "do not reliably predict observed accuracy or latency."
- EdgeFlow (2604.09083): cold-start latency falls "up to 4.07x" by spending flash bandwidth on important parameters first.
- VLA-HWBench (2610.34717): parameter count explains "at most 15%" of latency variance, and after kernel optimization CPU preprocessing grows "from 12% to 39%" of the call.
- Heterogeneous edge SoCs (2612.05714): shape-aware placement improves prefill/decode "32.9%/20.2%" over FCFS and "253.8%/12.6%" over CPU-only.
- MemVanta (2611.27997) is the caution: a memory-first design can lose an order of magnitude of throughput.

**Rebar applicability.** Direct. On host A the bench reports "load 86.9 ms" on a cold process, while `loadbench` measures a median 8.2 ms warm, so most of that first number is page faults and file IO, not parsing. A cold first byte at ~48 ms plus ~87 ms of load is worth several thousand decode tokens at 2,900-4,400 tok/s. Resident high-water is 19.7 MB against 12.3 MB of weights in the bench, and 37.4 MB in the prefix-cache bench, so there is several MB of fixed allocation overhead. Thread configuration is the other constant: 8 physical threads beat 12/16 by 7-14% on decode (finding 03). These are cheap, user-visible wins compared with another kernel micro-optimization.

**Risk.** (1) Absolute gains are milliseconds; they matter for short requests, not long generation. (2) Optimizing load can trade against steady-state throughput if it changes layout. (3) Benchmark noise at this scale is large, so each change needs interleaved repetitions.
