# Sources - 13 structured decoding trade-offs

## arXiv:2610.07086 - SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding (2026-10-05)
https://arxiv.org/abs/2610.07086
- "On Glaive and BFCL, SchemaFill achieves up to a 4.05x improvement in end-to-end throughput over autoregressive decoding." (Abstract)
- "Within the fixed 200-response parameter cohort, this fraction changes from 3.0% after the first slot to 49.5% after eight slots." (Section 3, AR-deviation analysis)
- "Within the fixed 270-response multi-call cohort, it changes from 6.7% after the first call to 43.3% after the third." (Section 3)
- "A prepared SIDE value can remain a private candidate if its forecast slot is still possible, but it can be used only after the realized call and field match; its local KV is never transferred to MAIN, and the value must be checked again under the corrected MAIN prefix." (Section 3, Algorithm 1)

## arXiv:2611.28349 - Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs (2026-11-20)
https://arxiv.org/abs/2611.28349
- "Across real-world JSON Schema benchmarks (JSONSchemaBench, BFCL v4 tool calling, and GSM8K JSON) ... GaaD raises acceptance length on every workload, preserves downstream task accuracy, and yields 1.05-1.58x end-to-end speedups in the Rust runtime." (Abstract)
- "On an NVIDIA A100-80GB GPU (Qwen3.5-9B), upstream vLLM reproduces the gain at 2.24x over MTP (2.97x over autoregressive decoding) at B=1, 1.23x over MTP at B=64." (Abstract)
- "An analysis of tokenization drift: why committing grammar drafts can change greedy output, confirmed against an fp32 reference." (Contributions)
- "Greedy decoding picks the single space and continues that finer tokenization (four single-space tokens, 'house' as 'h | ous | e'), emitting about 40% more tokens overall." (Section 5.4)

## arXiv:2604.13519 - ToolSpec: Accelerating Tool Calling via Schema-Aware and Retrieval-Augmented Speculative Decoding (2026-04-15)
https://arxiv.org/abs/2604.13519
- "Up to a 4.2x speedup, substantially outperforming existing training-free speculative decoding methods." (Abstract)
