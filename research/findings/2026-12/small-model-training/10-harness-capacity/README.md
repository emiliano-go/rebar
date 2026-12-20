# 10 - Put capacity in the harness: deterministic structure substitutes for parameters

**Confidence:** high for the direction (controlled CPU-only ablation with five models, a timed CPU study, and a CPU-first model), medium for the exact crossover
**Promise for Rebar:** very high - this is Rebar's own thesis, now measured by others.

## Claim

For small models on commodity CPUs, moving decisions with a deterministic specification out of the model
and into inspectable software raises accuracy far more than adding parameters. A harness - typed intent
compilation, semantic context, deterministic grounding, coverage contracts, budgeted control, and
model-free output verification - turns a 0.8-2B model's 17-37% raw text-to-SQL accuracy into 75-85%.
The gain shrinks as the model grows, so the harness is a capacity substitute, not a permanent crutch:
a harnessed 1B model beats a raw 4B model at about a quarter of the latency. The same principle appears
in next-token prediction (memory lookup plus a tiny network beats a 5x larger transformer under a 1 ms
CPU budget) and in architecture choice (a CPU-first conv/attention hybrid beats models trained on 3-6x
more data).

## Cross-paper evidence

- **Harness engineering as a capacity substitute (2612.27703)** - five open-weight models 0.8B-4B,
  4-bit, four-core CPU, no GPU, on an open synthetic warehouse with programmatic gold answers. Moving
  from raw text-to-SQL (H0) to the full six-layer harness (H5) raises accuracy from 20.3% to 75.4% for
  Qwen3.5-0.8B, 16.9% to 82.2% for Llama-3.2-1B and 37.3% to 84.7% for Qwen3.5-2B. The gain is 16-17
  points at 3-4B, and the crossover lies between 2B and 4B. A harnessed 1B model is more accurate than a
  raw 4B model at about a quarter of the latency. Deterministic temporal grounding alone lifts
  relative-date questions to 100%; richer context alone increases hallucination; residual errors
  concentrate on intent selection, where a one-line interface repair removes them.
- **Accuracy within a Millisecond (2612.28930)** - on one CPU core with a 1 ms budget, a hybrid of a
  4-token decision tree, a nearest-neighbour search over 83.7M hidden states of a frozen 14M transformer,
  and a tiny network predicts the next token with 0.333 accuracy at 0.76 ms and 48 mJ. The same
  transformer as a plain LM reaches 0.251 at 1.19 ms and 74 mJ; a model five times larger reaches 0.295
  at 7.8 ms. The memory-based structure is 8.2 points more accurate than its own encoder while 36% faster
  and 35% cheaper in energy. The gain does not carry over to grammatical-knowledge or text-inference
  benchmarks: there the hybrid follows its encoder.
- **Daedalus-150M (2608.20210)** - a CPU-first conv/attention hybrid: full attention in only 6 of 18 blocks, the other 12 using short convolutions with a two-timestep memory. Trained on 59.9B tokens, it scores 47.31 on a five-task benchmark against a pre-registered bar of 42.20, beating GPT-2 124M, Pythia-160M, OPT-125M and GPT-neo-125M (all trained on 3-6x more data) and exceeding MobileLLM-125M (1T tokens). Validation BPB is 0.8685. Against a matched all-attention twin it wins quality by 0.81%, ties downstream, ships a 6.3% smaller 4-bit file, and decodes 1.76x faster at 2048 tokens of context - while a simple bandwidth calculation predicts only 1.17x, so memory volume alone does not explain the gap.

## Synthesis

All three papers compare a structured, cheap, CPU-friendly system against a bigger or more generic
neural one and find the structure wins in its target regime. The mechanism is consistent: deterministic
software does not have to be learned from data, so it removes a class of errors from the model's job.
The limit is equally consistent: the harness helps on the distribution it specifies, and does not
transfer to general benchmarks (the 1 ms predictor), nor beyond the crossover where the larger model
can learn the structure itself (the 2B-4B crossover).

## Applicability to Rebar

- Rebar is the same bet at a far smaller model: 3.08M parameters plus a Rust organ, a rules router, typed
  tools, copy gates and a journal. This finding is evidence that the bet scales down, not just up.
- Concretely, invest in (a) the typed intent surface (each tool's slots, required fields, enum domains),
  (b) deterministic grounding (dates, units, entity resolution), (c) acceptance checks that verify every
  asserted value against the execution trace, and (d) graceful degradation when a layer is unavailable.
- The hallucination result is directly actionable: do not add context without a verifier. Richer context
  alone made hallucination worse.
- The residual-error result says where to spend model capacity: intent selection among ambiguous
  requests. That is exactly what a 3M decoder can do (classification over a small grammar), unlike
  storing facts.

## Expected gain / risk

- Gain: large and already partly realized; the finding justifies further harness work over model scaling.
- Risk: harness gains may not transfer to open-ended LME questions where the schema is not known in
  advance. The 1 ms study is the warning: structure wins on the target distribution and can lose on
  general benchmarks.
- Risk: overfitting the harness to the benchmark. The controlled ablation uses synthetic gold answers,
  which flatters deterministic layers.

## Open questions / contradictions

- Where is Rebar's crossover? At 3M, the harness should dominate by a wide margin; the question is which harness layer has the highest marginal value.
- How much of the harness gain is just constrained decoding? The paper ablates layers cumulatively; a full factorial would separate schema constraint from semantic context and verification.
