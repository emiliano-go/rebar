# 11 - Token-indexed memory tables pay only when read at many layers through channel-wise gates

**Confidence:** medium-high (one controlled ablation study at 299M-1B + one scaling-law study)
**Promise for Rebar:** high - deterministic hashing + byte n-grams is exactly Rebar's wheelhouse.

## Claim

Cheap, offloadable memory tables (n-gram indexed, per-layer) are a better capacity investment than
expert layers or single-layer memory reads. Three design choices carry the gain: reading the tables at
many layers (not one or two), gating the read channel-by-channel with the hidden state (not a scalar
gate), and keying by n-grams rather than single tokens. Scaling-law analysis adds a regime map: sparse
memory beats MoE when capacity is abundant relative to compute, and prefers higher sparsity as
capacity grows.

## Cross-paper evidence

- **Many Sites, Rich Gates / N-gram PLE (2612.13575)** - per-layer embedding tables indexed by local
  n-grams, read through per-layer context-dependent gates.
  - 1B dense backbone: downstream 11-task average +5.4 points over the dense base vs +0.7 for an
    equally-sized Engram module.
  - 1B MoE with 4B of tables: +3.5 points vs +1.3 for Engram at the same table size; loss -0.053 vs
    -0.033 with no extra accelerator memory.
  - Moving a quarter of routed-expert parameters into N-gram tables lowers loss by 0.004 below the
    all-expert model at equal training compute and raises the downstream average by 1.2 points.
  - Ablations: collapsing the tables onto one layer keeps ~2/3 of the gain, two layers 86%, sites at
    every second layer essentially all; removing the hidden-state gate costs ~1/4 of the gain, and
    Engram's scalar gate recovers only a small part; n-gram keys beat token keys at the same table size.
  - At 299M, loss keeps improving as tables grow 0.6B -> 13B.
  - Serving: a 108B-parameter table for a 27B model can live on NVMe; table lookups overlap with the
    first layers and use a small fraction of SSD bandwidth (about 70 MB/s on a Windows PC, ~2% of a
    consumer SSD).
- **Scaling Laws for LLM Memory Sparsity (2611.37471)** - 421 endpoints, 44 configs, capacities to
  21.9B, 128B tokens: PKM wins when capacity is abundant relative to compute, MoE in an intermediate
  regime, dense when compute is abundant relative to capacity. Within PKM: more capacity at fixed
  compute favors greater sparsity; more compute at fixed capacity favors more active parameters.
  A roofline estimate gives a 7.6x PKM token-throughput advantage over MoE in mobile inference.
- **PRECOG (2608.02560)** - memory-state injection helps most in the bottom half of layers (F1 72.5 for
  bottom-12 vs 65.0 for top-12), consistent with "read memory where features are generic, reason with
  it where features are specific".

## Synthesis

A memory table is a lookup, not a matrix multiply: it costs bytes read, not FLOPs. That makes it the ideal capacity store for a small, bandwidth-bound model. But the read must be injected where the residual stream can still use it (many layers), and the model must control how much of each channel enters (channel-wise gate conditioned on the hidden state). Single-layer, scalar-gated reads leave most of the value on the table. The scaling-law paper says the sparse-memory regime is the one where capacity >> compute - a 3.08M model with a large byte n-gram table is precisely that regime.

## Applicability to Rebar

- Rebar is byte-level: its n-grams are byte n-grams. A deterministic Rust hash of the last 2-4 bytes into a table, with per-layer channel-wise gates, is implementable without any learned router. The unigram slot can be exact and the bigram/trigram hashed.
- Start with a table read at every layer (the ablation says every second recovers all; one layer keeps only 2/3).
- Use a hidden-state-conditioned gate per channel; a scalar gate is much weaker.
- Grow by rows (n-gram keys) rather than width: the paper notes n-gram keys let tables grow at fixed active params and fixed bytes read per token.
- Keep the table out of the accelerator: in Rebar's CPU setting it is just RAM/disk, which is the same argument.

## Expected gain / risk

- Gain: potentially several points of downstream accuracy at a fraction of the FLOPs of dense parameters; ideal for a 3.08M model that needs capacity more than compute.
- Risk: table lookups can dominate latency on CPU if the working set misses cache; the paper's SSD numbers assume overlap with early layers.
- Risk: at 299M-1B the gains are measured on much larger backbones; a 3.08M model may not have enough depth for "many layers" to matter.
- Risk: hashed n-grams collide; the paper uses Engram's hashing scheme, which should be copied rather than reinvented.

## Open questions
- How large can Rebar's table be before lookup latency dominates on CPU?
- Do byte 4-grams carry enough signal, or does the table need word-level structure?
