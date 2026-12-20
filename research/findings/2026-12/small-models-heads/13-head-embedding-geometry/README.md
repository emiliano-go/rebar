# 13 - Head/embedding geometry is a first-order budget item for tiny models

**Confidence:** medium (one controlled SLM study, one vocabulary-trimming paper, one byte-vs-BPE comparison)
**Promise for Rebar:** medium-high - Rebar's byte-level vocab avoids the tax but the head design still applies.

## Claim

In small language models, the token embedding and unembedding matrices can consume 50-94% of
parameters, and tail words get too little gradient, so rare-word perplexity explodes. Replacing free
lexical lookup with a frozen, whitened semantic manifold (plus a small adapter, learned temperature and
a bias MLP) lets a 4.77M-parameter model outperform a 4.6x larger scratch model. A byte-level model
avoids the vocabulary tax by construction, but the underlying lesson - that the input/output interface,
not depth, is the binding constraint at small scale - still applies to the head that maps hidden states
to bytes or to organ decisions.

## Cross-paper evidence

- **Vocabulary-Free Output Heads (2612.17062)** - IsoLM replaces free lexical lookup with a frozen
  semantic manifold from a contrastive encoder (embeddinggemma-2), applying float32 ZCA whitening,
  L2 hypersphere normalization, a learned logit temperature, a lightweight semantic adapter and an
  embedding-conditioned bias MLP (raw contrastive embeddings collapse into an anisotropic cone, so
  naive cosine prediction is poor).
  - TinyStories (V=24k): IsoLM Pure 2L, 4.77M params beats a 4.6x larger Scratch 2L (22.00M) on
    validation perplexity (5.53 vs 5.60), top-1 (58.25% vs 57.57%) and tail rare-word perplexity
    (21,440.8 vs 32,060,876.2, a 1,495x reduction).
  - WikiText-103 (V=100k, 40M tokens): 4.77M trainable params (16.9x smaller than Scratch 80.44M)
    improves top-1 (32.67% vs 31.94%) and rare-word perplexity by 75.5x.
  - Controlled 4-layer (d=512, V=30k): InOutStruct128 (15.67M) narrows the closed test gap to 1.77 PPL
    (56.14 vs 54.37) with 2.8x fewer parameters; HybridLex32 (16.66M) beats Scratch (43.60M) on
    WikiText-103 official test (47.14 vs 54.37 PPL).
  - Dynamic zero-shot encoding of unseen words raises BLiMP 6-suite accuracy from 54.3% (Scratch) to
    70.0% (Pure) and 76.5% (HybridLex32) without retraining.
- **Byte Patches versus BPE (2611.31790)** - the byte-level model trades a tiny vocabulary for longer
  sequences; at 350M params, BPE leads overall by 5.2% relative, but downstream is mixed. The head
  geometry question for bytes is different: 256 outputs are trivially cheap, so the gain from IsoLM's
  approach would come from *semantic structure* in the output space, not parameter savings.
- **The Vocabulary Tax (2611.19913)** - (scanned) trimming unused tokens from LLMs safely for
  on-device use; supports the same premise that vocabulary size is a dominant cost at small scale.

## Synthesis

At small scale, the interface matrices dominate capacity, and a structured (frozen, whitened,
normalized) interface is a better use of parameters than a free lookup table. For a byte-level model
the interface is already minimal, so the transferable part is the geometry: normalize hidden states,
use a temperature, and condition the output bias on the input embedding. The tail-starvation problem
also applies to byte n-grams - rare byte sequences get noisy gradients - which argues for smoothing
via n-gram memory (finding 11) rather than more embedding rows.

## Applicability to Rebar

- Keep the byte embedding/unembedding small (it already is), but consider tying them and adding a
  learned temperature plus an embedding-conditioned bias to the output head. These are a handful of
  parameters and were part of what made IsoLM work.
- Normalize the hidden state before the output head (L2) - cheap and stabilizes small-model logits.
- For organ-decision heads (verify / abstain / call), the same geometry applies: a frozen semantic
  space plus a small adapter may beat a free linear head at 3.08M parameters.
- Use dynamic encoding of unseen byte sequences: a byte-level model already handles any byte, so this
  advantage is native.

## Expected gain / risk

- Gain: possibly +1-3 points of top-1 or reduced tail perplexity for a few thousand parameters.
- Risk: the 1,495x tail-PPL number is dominated by a pathological scratch baseline; the top-1 gain is only +0.7 points (58.25 vs 57.57). Do not over-read it.
- Risk: ZCA whitening requires a pretrained encoder; Rebar has none. A random-projection whitening is a cheaper substitute but unproven.

## Open questions
- Is there a semantic manifold for bytes worth freezing (e.g. from a small pretrained byte model)?
- Does tying embedding and unembedding help or hurt at 3.08M?
