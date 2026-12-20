# Measure phases separately, warm, pinned and with variance: several published speedups invert

**Claim.** Inference-speed claims are fragile in a specific, repeatable way: a cold or mislabeled benchmark, an aggregate metric, or an unstated connection setting can turn a loss into a win. The scan contains several cases where correct methodology reversed the conclusion. Rebar's own decoder doc records one. Every candidate experiment in this report should be judged against a pre-declared metric with reported spread.

**Cross-paper evidence.**
- What Tokens per Second Hides (2612.28002), 57 runs on one RTX 4090: "Energy per token is lowest under overload, where requests fail a latency service-level objective", and meeting the SLO costs "2.34 times the minimum energy per token for the long workload." In one session the vLLM-vs-llama.cpp comparison "differed between HTTP connection settings: with one request at a time, llama.cpp delivered 2.35 times the throughput of vLLM under connection reuse, and the two were nearly tied when each request opened a new connection."
- vSkipper (2609.37062): skipping 8 of 32 layers decoded 14.6-21.0% more slowly in a standard loop, only becoming a 36.8% latency win once the serving engine supported routing.
- MemVanta (2611.27997): 47.50% less peak memory but 45.82 -> 3.15 tok/s prompt processing; an efficiency claim based on bytes alone would invert.
- Edge continuum measurement (2609.08307): parameter count and weight-file size "do not reliably predict observed accuracy or latency", so benchmarks must be run, not inferred.
- ServeCast (2611.37708): a calibrated performance model reaches 6.4% MAPE for throughput, 11.9% for TTFT and 7.5% for TPOT, against 8.9%, 25.0% and 8.6% for Vidur, showing how much of a serving number is modeling error.

**Rebar applicability.** Direct. The decoder doc records that `bench` used to step the prompt one byte at a time and label it prefill: "0.516 ms/byte prefill against 0.456 ms/byte decode before the fix, and 0.120 against 0.560 after it (4.65x)." The doc's own rule is to warm the process before timing because the first call pays page faults and the pool's first dispatch. This scan measured the noise floor on host A over 15 repetitions (2048 prefill / 128 decode): 1 thread prefill CV 0.8%, decode 3.0%; 8 threads prefill 3.7%, decode 6.6%. Any 8-thread claim below ~10% is inside the noise unless configurations are interleaved.

**Risk.** (1) Over-fitting to noise wastes engineering time. (2) Under-reporting variance hides real effects. (3) Phase separation can be gamed by choosing the favorable phase; report both. (4) SLO-aware metrics are harder to compare across machines but are the only ones that reflect serving.
