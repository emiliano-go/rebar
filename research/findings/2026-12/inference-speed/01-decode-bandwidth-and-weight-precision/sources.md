# Sources

## 2612.08817 - RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs (2026-12-05)
https://arxiv.org/abs/2612.08817
- "on an Apple M1 a 4-bit multiply kernel that reads more than twice the weight bytes can beat the best batched LUT kernel on every weight shape."
- "RegLUT speeds up prefill by up to 1.69x over Vec-LUT and up to 2.97x over llama.cpp's ternary kernel across four models and four edge CPUs."
- Ablation: "Sharing quantization ... 1.05 1.18 1.38 1.64"; thread-sharing gain "grows with the thread count, to 1.84 at six threads."

## 2604.20913 - FairyFuse: Multiplication-Free LLM Inference on CPUs via Fused Ternary Kernels (2026-04-22)
https://arxiv.org/abs/2604.20913
- "16x weight compression shifts memory-bound GEMV toward the compute regime on bandwidth-limited CPUs, yielding a 29.6x kernel speedup."
- "32.4 tokens per second on a single Intel Xeon 8558P, outperforming llama.cpp Q4_K_M by 1.24x with near-lossless quality (WikiText-2 perplexity 5.52 vs. 5.47 FP16; downstream accuracy 66.0%)."

## 2609.16338 - Breaking the 1.58-bit Barrier for Ternary LLMs (2026-09-14)
https://arxiv.org/abs/2609.16338
- "zeros account for up to 51.5% of all weights"; the BITCOS layout "reaches 1.485 bits per weight on the sparsest" model.
- "decode throughput improves by up to 1.18x on CPUs and 1.27x on GPUs."

## 2611.23035 - Storing the Gemma 4 K=V Cache Once (2026-11-17)
https://arxiv.org/abs/2611.23035
- "the steady decode KV memory per request falls by a factor of 1.34 to 1.40 at 32K to 64K tokens."
- "a decode engine with a full 15 GiB pool ran 1.38 times the stock decode tokens per step for 16K-token prompts."

## 2601.14277 - Which Quantization Should I Use? A Unified Evaluation of llama.cpp Quantization on Llama-3.1-8B-Instruct (2026-01-11)
https://arxiv.org/abs/2601.14277
- Covers "3-8 bit K-quant and legacy formats"; measures "perplexity and CPU throughput (prefill/decoding) alongside model size, compression, and quantization time."

## 2611.27997 - MemVanta: Memory-Efficient CPU Inference for Quantized GGUF Language Models (2026-08-25)
https://arxiv.org/abs/2611.27997
- "peak resident set size of 3,983,412 KiB compared with 7,586,960 KiB for llama.cpp, corresponding to a 47.50 percent reduction."
- "3.15 +/- 0.04 tokens/s for prompt processing and 1.52 +/- 0.02 tokens/s for token generation, compared with 45.82 +/- 0.96 and 7.76 +/- 0.09 tokens/s ... for llama.cpp."
