# 06 - Depth-split memory: write shallow, commit late, read at the top

**Confidence:** medium-high (one production-scale inference study with proofs, one causal study, one representation-geometry study, one looped-memory study; consistent but different scales)
**Promise for Rebar:** high - placement of organ reads/writes and the composer is a free architectural choice at 3M.

## Claim

Memory in a transformer is not uniform across depth. Writing a token's memory into a deep layer needs
much less computation than predicting the next token, so deep memories can be emitted from a shallower
anchor layer. The recurrent state is dominated by a rank-one "sink" along a fixed direction, with a
small low-rank working memory orthogonal to it. Meanwhile the actual commitment of information to the
readout happens late: representations compute off-axis for most layers and only become aligned with the
output direction near the end. The practical decomposition is: shallow layers encode and write, middle
layers compose, late layers commit and read.

## Cross-paper evidence

- **Shallow Encoding Emits Deep Memories (2611.06084)** - on five production hybrids (30B-300B), trained
  emitters reproduce deep layers' memory writes from the residual stream at an anchor layer at 63-89% of
  depth, moving the next-token distribution by a KL below 0.1 nats per token with no training. All
  prompt tokens but the last then run as few as 63% of layers and 71% of the FLOPs. The state sink is
  rank-one and holds 69-99.7% of state energy (median GDN head 85%); replacing it with its prompt mean
  costs only 0.002 nats/token. Storing sink+low-rank factors is exact for GDN/KDA/Mamba-2 updates and
  makes the state 2.0-3.9x smaller, with 63/66 exam cells within two standard errors and 1.2-1.4x
  per-GPU throughput.
- **Compute, Commit, Retrieve (2612.23920)** - the recurrent block computes during prefill, attention
  commits to KV, and the query retrieves. The committed signal is in value vectors at the evidence token
  in a few deep attention heads; keys alone recover nothing. This is a depth story: computation early,
  commitment in deep attention, read at the end.
- **Off-Axis, On Purpose (2608.10251)** - in 12-layer GPT-2-small-class models, attention writes stay
  about 83 degrees off the readout direction at every depth, and the answer arrives on-axis late (first
  top decoded token at layer 9 of 12 on average; 39% of positions only at the final layer). Rotating
  values onto the readout is 64-84x more damaging than a matched random rotation. Pressing all layers
  onto the readout - what early exit does - matches baseline perplexity/LAMBADA/BLiMP while cutting the
  concept workspace from ~25 to 14 effective dimensions: the benchmarks do not register the change.
- **Light the Corners (2612.19736)** - plain looped residual streams explode (spectral norm grows with
  each pass) and lose planning success; slot memories with GRU updates, masked-cross-attention pointers
  and layer-wise controllers restore stability and gain 1.5-4.3% success, robust across horizons 5-20.

## Synthesis

Four different measurements point to the same functional depth profile. Writes are cheap and can be
factored out of deep computation; the state is mostly a fixed bias plus a low-rank remainder; the
answer's direction is only committed late; and uncontrolled residual accumulation across depth is
harmful. For a small model this suggests spending depth on composition and commitment, sharing memory
state across layers, and storing state as bias + low-rank rather than dense.

## Applicability to Rebar

- Put organ writes/reads early or at a boundary, keep the composer/verifier/decision late. The 128-byte
  window means "early" is relative: with a handful of layers, reserve the last 1-2 for commitment.
- Store the slow state as sink + low-rank factors. At 3M parameters this is a real parameter saving that
  the SEED results say is nearly lossless (2.0-3.9x state reduction at 30B; the bound is architecture-level).
- If loops or iterative refinement are added, add explicit gates/controllers (Spinner) rather than plain
  residual looping.
- The 2608.10251 result is a caution for any early-exit or "compress the middle" plan: benchmarks may not
  see the damage. Use probes, not only perplexity.

## Expected gain / risk

- Gain: smaller state, fewer FLOPs in prefill, clearer placement; all directly testable at 3M.
- Risk: anchor depth is model-specific. At 3M with few layers the "shallow write / deep read" split may
  not exist; measure rather than import indices. The rank-one sink may be an artifact of large models
  trained on long contexts.

## Open questions / contradictions

- SEED says the sink holds most energy but "not the prompt"; 2612.23920 says the value vectors at the
  evidence token carry the answer. These are compatible (sink = bias, content = orthogonal residual) but
  the relative size of the content at 3M is unknown.
- 2608.10251's "press onto readout" result says the geometry can be changed without benchmark change;
  whether that helps or hurts downstream tasks beyond the ones tested is open.
