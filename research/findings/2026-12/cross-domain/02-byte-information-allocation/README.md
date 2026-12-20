# Byte-level models: spend compute where the information is

Status: synthesis of 2 papers + 1 CPU proxy experiment.
Themes: tokenizer/byte-level modeling, scaling laws, context compression.

## Cross-paper findings

1. **Bytes are not a handicap at equal parameters - they are a compute-allocation
   choice.** `2610.05978` finds byte Transformers beat subword Transformers on the
   loss-parameter frontier, but subword still wins at equal FLOPs. Byte optima
   allocate about 3.2x more source bytes per parameter, and the optimal data/parameter
   ratio is 1.5-3x that of subword models.
2. **Two cheap ingredients make byte training work:** token-superposition training
   (average 4 byte embeddings, predict the next 4-token bag for the first 30% of
   training, giving 1.9x text exposure) and hash n-gram embeddings. Both help byte
   more than subword.
3. **Byte models learn their own segmentation.** Copying probes show attention
   aggregating at a small set of positions even with whitespace removed. Forcing 25%
   of intermediate layers to run on 4x-pooled local spans (G=[21,27] of 28 layers)
   retains downstream performance without retraining; the same intervention damages
   subword models.
4. **Uncertainty is concentrated at structure boundaries.** Byte BPB distributions
   have more mass at both near-zero and high values; averaging within subword spans
   closes the gap between byte and subword distributions. A draft model on byte
   models yields about 3.4x more accepted tokens per target forward pass.
5. **Fine-grained perception is where bytes pay off:** CUTE 99.19 vs 69.89 at 200M
   (and 99.93 vs 80.83 at 3B), OCRBench roughly +20% relative, TextVQA +4-5 points.
6. **Constrained-compute scaling is under-studied.** `2610.06387` (narrative review)
   argues scaling laws derived on enterprise infrastructure have not been tested
   under constrained compute, and that "parameter efficiency" lacks a standard
   operational definition - relevant because Rebar is 3.08M parameters.

## Candidate mechanisms for Rebar

- **Boundary detector organ (deterministic Rust).** UTF-8 boundaries, word starts,
  digit runs and punctuation classes are exact byte predicates; a Rust organ can
  emit a boundary mask at zero learning cost. Use it to gate where the model spends
  extra layers or a wider head.
- **Local-global layer schedule.** Let a fraction (10-25%) of middle layers operate
  on pooled spans while keeping byte resolution at the ends. At 3M parameters the
  FLOP saving is the point: bytes cost ~4x sequence length.
- **Hash n-gram embedding.** Cheap, no vocabulary, and directly targets the byte
  model's weakness (no explicit multi-byte units).
- **Speculative byte decoding.** A tiny draft head proposes continuations; accept
  full spans when the boundary mask agrees. The paper reports 3.4x acceptance, but
  that was at 50M-1B scale; at 3M the draft is nearly free but its accuracy is the
  open risk.

Expected effect: **LME small positive** (perception and exact string handling),
**BFCL positive** (arguments are byte-exact strings, JSON punctuation, identifiers),
**pretraining efficiency positive**. Risks: byte sequences are 4x longer, so at 3M
parameters the compute tax may dominate the parameter advantage; measure at equal
FLOPs, not only equal parameters.

## Executed CPU experiment (E3, proxy)

An order-3 byte n-gram (add-0.5) trained on 80% of 40 Rebar markdown docs, evaluated
on the held-out 20% (137,646 bytes). This is a weak proxy for a byte Transformer,
but it tests whether per-byte difficulty concentrates at word boundaries.

| class | share of bytes | mean NLL (bits) | share of total loss |
|---|---|---|---|
| word-start | 14.9% | 5.19 | 22.0% |
| word-internal | 56.6% | 3.12 | 50.3% |
| space | 13.1% | 2.15 | 8.1% |
| punct/other | 15.4% | 4.46 | 19.6% |

Top 5% of bytes carry 12.2% of loss; top 10% carry 23.5%; top 25% carry 49.4%.

Read: word starts are ~1.66x more costly per byte than word interiors, so a
boundary mask is a real signal. But with a weak n-gram the concentration is much
milder than the paper's byte-LM claim ("many byte positions have near-zero loss
... while substantially larger losses concentrate near the boundaries"). A stronger
model should sharpen it; this proxy cannot confirm the magnitude.
