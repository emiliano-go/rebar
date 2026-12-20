# 01 - Byte-level is a compute tax, not a capability ceiling

**Confidence:** medium-high (one 1B scaling study, one 350M matched twin, one 27B conversion, one 59M tokenizer study; different scales, same direction)
**Promise for Rebar:** high - Rebar is already byte-level; this says where the cost actually is and what to stop optimizing.

## Claim

Going tokenizer-free does not cap quality. It changes the compute/quality curve: byte models lose at
small compute and win as compute grows, because every byte costs a step and the model must learn its own
compression. At fixed raw data a good BPE twin is still ahead in bits per byte, but the gap is a
sequence-length/compute gap, not an information ceiling. Separately, tokenizer "efficiency" metrics
(tokens per word) do not predict model quality at small scale - matching the tokenizer to the model's own
text matters more than the vocabulary design.

## Cross-paper evidence

- **Breaking the Token Ceiling (2609.12303)** - layer-matched 1B models, up to 1T bytes, distillation vs
  cross-entropy. "Token-1B models outperform byte models ... in the low-FLOP regime but eventually
  plateau; byte models start worse yet surpass Token-1B models with more compute, reaching a higher
  downstream task performance ceiling." The exact End-Of-Token conversion predicts "up to 4%" better
  asymptotic average downstream score than distilled Token-1B, and matches Token-1B "using only
  one-sixth of the training data". A 256-byte vocabulary also removes top-k truncation and cuts logit
  storage to "roughly one-fifth". The <eot> variant spends "30.94% additional compute" per unit data
  (one <eot> every ~4.5 bytes).
- **Byte Patches versus BPE at Matched Data (2611.31790)** - 350M parameters, 10B bytes, identical bytes
  and order. BPE-8k leads by "-5.2%, -4.9%, -9.3%, -6.1%" BPB (overall, text, code, math). Downstream is
  mixed: CharBench favours the byte-patch model "53.7% vs 40.0%", fact200 favours BPE "16.5% vs 7.0%",
  PIQA and ARC-Easy favour BPE after Holm correction. The byte model is also "4.7% larger in total"
  parameters. Limits: one size, one seed, one vocabulary.
- **One Byte, One Token (2611.13607)** - converting Qwen3.8-27B (48 GDN + 16 attention layers) to pure
  byte input by shrinking the vocabulary to 384 and continued training on 4.77G supervised bytes keeps
  4/7 evaluated capabilities inside the paired bootstrap interval, but C-Eval drops 4.5 and non-thinking
  IFEval 4-6. Character manipulation improves (CUTE 75.2 -> 84.0, EXECUTE-zho 81.6 -> 93.9) while lookup
  knowledge degrades (strokes 69 -> 34, pinyin -11) and thinking does not recover it. The price is
  throughput: about 1/4 the Chinese characters per second and 6.5x slower 64K-byte prefill.
- **Fewer Tokens Are Not Enough (2612.03368)** - 59M models, three seeds, only the tokenizer varies. "A
  Nepali-only tokenizer needs 6% fewer Nepali tokens, yet Ancoda's model has 4% lower bits per byte."
  The best models "came from the two tokenizers trained on text like the models' own"; the protected
  letter-unit design "added nothing to bits per byte".

## Synthesis

The byte/token gap behaves like a compute-efficiency gap with a higher asymptote, not a quality wall.
At Rebar's scale the practical consequences are: (a) sequence length dominates cost, so local
hierarchy/patching is the lever, not vocabulary; (b) evaluation must be in bits per byte with consistent
byte denominators, because bits/token and token counts are not comparable across schemes; (c) small-scale
tokenizer comparisons mostly measure how well the tokenizer matches the model's training text.
The 27B conversion shows byteification is mechanically possible but buys character-level skill at the
cost of lookup knowledge and throughput - a bad trade for a model whose job is exact values.

## Applicability to Rebar

- Rebar is already byte-level at 3.08M parameters with an 11.8 MiB checkpoint and a 128-byte shipped
  attention window. The byte interface costs nothing in capability at this scale; it costs context
  length, which Rebar already solves by keeping the archive outside the window.
- Do not spend effort on a tokenizer. Spend it on the byte-level local model (patch/hierarchy or
  strided/dilated convolutions) that lets 128 bytes cover more structure.
- Report BPB with a fixed denominator in every architecture comparison; the 350M study documents three
  evaluation pitfalls (context extrapolation past the BPE pack, bits/token reported as BPB, inconsistent
  byte denominators) that changed its conclusions.
- The 27B result is a warning for any "byteify the base model" plan: character tasks improve while
  lookup knowledge regresses. Rebar's strength is copying values from evidence, so prefer the organ for
  lookup and keep the network for repair/format.

## Expected gain / risk

- Gain: avoids a dead-end tokenizer program; focuses capacity on local byte modeling and memory placement.
- Risk: the 350M matched twin is a single seed and the 1B study is distillation-heavy; the asymptote claim
  is an extrapolation. Do not treat "bytes eventually win" as established at 3M, where compute is fixed
  and tiny - at 3M the BPE twin would likely win on matched bytes. Rebar's answer is the organ, not scale.

## Open questions / contradictions

- 350M matched data: BPE wins BPB overall; 1B with distillation: bytes eventually win. These differ in
  scale, objective and logit conversion, not just tokenization. The honest statement is that no study
  settles the 3M-30M regime.
- CharBench vs fact200 flip in opposite directions in the same study, so "byte models are better at
  character tasks" is task-specific, not general.
