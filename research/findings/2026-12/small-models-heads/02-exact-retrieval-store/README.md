# 02 - Exact retrieval needs an addressable store, not a bigger recurrent state

**Confidence:** high (3 independent papers + 1 theoretical framing, 340M-9B)
**Promise for Rebar:** high - argues for Rebar's deterministic Rust archive organ over scaling the transformer.

## Claim

A fixed-size recurrent/compressed state cannot be the substrate for exact recall. Even when the
answer is linearly decodable inside the state, its effect on the output margin shrinks by ~10x once a
few exact-attention layers exist, and sparse *addressable* storage plus replay recovers long-context
retrieval at negligible FLOPs. The right division is: recurrent state for computation and global
properties, an explicit archive + addressing + replay for facts.

## Cross-paper evidence

- **NoteBank (2610.15715)** - on Gated DeltaNet 1.3B at 1M tokens, mean RULER retrieval is 1.7%
  without and 70.3% with training-free sparse episodic memory (top-2 replay), adding <=0.025%
  analytical FLOPs and using ~1/2,600 of a Transformer MHA KV cache at matched width/depth/precision
  (74.5 MiB vs 192 GiB). Archive writes happen before the question is seen; addressing uses the
  backbone's own features; the reader is the backbone via replay.
- **Hybrid-LM memory study (2612.28608)** - with softmax attention to the fact masked, 8 of 24
  softmax layers cut the recurrent state's effect on factual recall to 0.05-0.15 of a pure
  linear-attention model, while the answer stays linearly decodable (probe accuracy 0.55-1.00 of the
  n=0 level in the two probed series) - the signal is *diluted*, not erased. Attention drives exact
  copying and formatting; recurrent buffers carry language/style.
- **Anchor (2611.04327)** - TTT state recall is concentrated in a few layers and 26 of 32 layers can
  drop their TTT update with unchanged perplexity - the state is not where exact recall lives, it is
  a write memory that must be read through attention.
- **PRECOG (2608.02560)** - state injection is *exact* only because an SSM state is position-agnostic
  and time-translation invariant; the paper notes the analogous Transformer KV-cache mechanism is
  precluded by position entanglement and O(L) storage. Top-3 composition is already inexact
  (SQuAD F1 71.8 vs 73.6 for top-1 / in-context).
- **Unwrite (2612.04321)** - linear attention mixes every token into the state, so no part of the
  state belongs to one record; deletion needs a maintained record-free state and a low-rank difference
  (1.4 ms, up to 739x faster than checkpoint replay on GDN 1.3B).

## Synthesis

The mechanism is information-theoretic: a d x d state has finite rank; exact recall over N items needs
Omega(N) space (Arora et al., cited by both NoteBank and the selective-memory paper). What a state *can*
do is carry the query-relevant transform and global context. Sparse storage plus the model's own forward
pass as reader is the cheap way to get exactness back without a second model.

## Applicability to Rebar

- Rebar already has deterministic Rust organs; treat the note archive as one: span selection (write),
  compact address construction (hash of native features), exhaustive match, top-R selection, and
  replay. All are deterministic and CPU-cheap; the only learned part is what to write and how to read.
- The important negative result: do **not** spend Rebar's 3.08M parameters trying to make a recurrent
  state remember facts. Spend them on the write policy, the address function and the read/compose step.
- The read stage is where gains concentrate: NoteBank's LongBench overall is 16.07 training-free vs
  23.03 with read-stage LoRA trained on <9.3M tokens (GDN), 13.43 vs 17.10 on Mamba-2. That is a
  concrete ratio for Rebar: memory interface alone ~+1-6 points, adapted reader ~+7-10.

## Expected gain / risk

- Gain: large long-context recall gains at near-zero FLOP overhead; storage is linear in history but
  tiny per token; enables exact LME-style evidence lookup.
- Risk: exhaustive address matching grows with archive size (O(N_T)); the paper's 1M-token runs use
  A100-class GPUs. On CPU, matching must be capped or indexed (the inverted index in 2612.00790 takes
  1.2 ms over 312 MB).
- Risk: replay budget R is backbone-dependent (Mamba-2 gains little from R>1 in some settings).

## Open questions
- How small can the archive's address dimension be before routing degrades? NoteBank uses d_rho=16 per
  channel and still routes well.
- Does a byte-level backbone (Rebar) produce usable addressing features at 3.08M parameters, or is a
  separate cheap hashing organ better? This is the main empirical question for Rebar.
