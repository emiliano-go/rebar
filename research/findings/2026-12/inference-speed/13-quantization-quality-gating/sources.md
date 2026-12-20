# Sources

## 2612.24159 - The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures (2026-12-15)
https://arxiv.org/abs/2612.24159
- "At NF4, Llama loses 5.12 percentage points of BBQ accuracy, Qwen loses 0.83 points, and Mistral loses nothing (a 0.18 point gain, not significant), so the quantization tax is family specific, not universal."
- "Seven aggregate-versus-group contrasts are flagged, but each rests on a small slice and none clears Holm correction, so masking is not a confirmed finding."
- Proposes "a compression delta disclosure for model cards."

## 2601.14277 - Which Quantization Should I Use? (2026-01-11)
https://arxiv.org/abs/2601.14277
- Formats "are often evaluated inconsistently, making it hard to choose among schemes"; the study covers "3-8 bit K-quant and legacy formats" plus CPU prefill/decode throughput.

## 2612.26065 - Bit-Exact INT8 Requantization with Sparse Corrections (2026-12-16)
https://arxiv.org/abs/2612.26065
- "A single multiply and shift suffices for 1,526 of 1,794 sampled channels in four ONNX classifiers. For 141 channels, even a real slope and offset fail."
- "changes a unique winning class on 22 EfficientNet-Lite4 images and 95 MobileNetV2 images in ONNX Runtime."
- "differs from an OpenVINO CPU deployment at four codes."

## 2607.14618 - PolyQ (2026-07-16)
https://arxiv.org/abs/2607.14618
- "improves perplexity by 2.4--32.1% over prior methods at a 3 b target."

## 2611.27997 - MemVanta (2026-08-25)
https://arxiv.org/abs/2611.27997
- 47.50% peak RSS reduction at 3.15/1.52 tok/s versus llama.cpp's 45.82/7.76 tok/s.

## Rebar internal: docs/architecture/decoder.md
- `REBAR_RS_F16`: "arithmetic stays f32, eight halves widened per cvtph2ps."
- "Nothing below f16 is decision-safe: q8 per-row drifts ~10x the smallest margin and flips answers."
