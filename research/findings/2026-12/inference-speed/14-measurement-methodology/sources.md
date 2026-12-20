# Sources

## 2612.28002 - What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU (2026-12-17)
https://arxiv.org/abs/2612.28002
- "Energy per token is lowest under overload, where requests fail a latency service-level objective (SLO)."
- "meeting the SLO costs 2.34 times the minimum energy per token for the long workload."
- "with one request at a time, llama.cpp delivered 2.35 times the throughput of vLLM under connection reuse, and the two were nearly tied when each request opened a new connection."

## 2609.37062 - vSkipper (2026-09-29)
https://arxiv.org/abs/2609.37062
- "FlexiDepth skips 8 of Llama-3-8B's 32 layers on average, yet its standard generation loop decodes 14.6-21.0% more slowly than the base model."

## 2611.27997 - MemVanta (2026-08-25)
https://arxiv.org/abs/2611.27997
- "47.50 percent reduction in peak RSS" with "3.15 +/- 0.04 tokens/s for prompt processing and 1.52 +/- 0.02 tokens/s for token generation."

## 2609.08307 - Edge Continuum Measurement Study (2026-09-08)
https://arxiv.org/abs/2609.08307
- "parameter count and downloaded weight-file size alone do not reliably predict observed accuracy or latency."

## 2611.37708 - ServeCast: Predicting LLM Serving Throughput and Latency Across Models from Microbenchmarks (2026-11-27)
https://arxiv.org/abs/2611.37708
- "MAPE ... 6.4% for mean request throughput, 11.9% for time to first token (TTFT), and 7.5% for time per output token (TPOT), against 8.9%, 25.0%, and 8.6% for Vidur."

## Rebar internal: docs/architecture/decoder.md and this scan's measurements
- "bench.rs had a second version of the same mistake - it stepped the prompt one byte at a time and labelled the result 'prefill' ... 0.516 ms/byte prefill against 0.456 ms/byte decode before the fix, and 0.120 against 0.560 after it (4.65x)."
- Noise floor, 15 reps each: 1 thread prefill CV 0.8%, decode 3.0%; 8 threads prefill 3.7%, decode 6.6%.
