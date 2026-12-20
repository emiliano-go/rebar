# 02 - Attention is the addressable memory; recurrence is the computer

**Confidence:** high (three independent causal-intervention studies across GDN, Mamba-2, Qwen3.5 4B-32B, Granite; same conclusion from different tests)
**Promise for Rebar:** very high - this is the architectural principle Rebar already bets on (organ outside the window, small network inside).

## Claim

In hybrid models the recurrent state does not hold retrievable facts. It computes and transforms, then
writes its results into the attention KV cache, and the query reads them out from there. Mask the softmax
prefix and exact recall falls to zero even though the model was accurate with the cache intact; swap the
final recurrent state and no answer changes; replace the recurrent block's prefill contributions and
every answer flips. The recurrent state is a lossy working memory that feeds attention, not a store.

## Cross-paper evidence

- **Do Linear Layers Really Remember? (2612.20573)** - across eight distilled 75%-hybrid Qwen3-4B
  models, pretrained Qwen3.5-4B and 90%-Mamba2 Granite-4.0-H-Micro, "every model drops to zero
  standalone exact recall when softmax prefix caches are masked despite strong intact-cache accuracy".
  The authors name this softmax free-riding. After a distillation that masks the softmax prefix (FK2R)
  and a whitened key delta memory (CW-KDN), 16-fact recall reaches 85.2% and prefix recall 87.5% at a
  quarter of the KV cache; RULER-8K rises 8.52 points over FLA GDN to 73.37, MMLU 7.31 to 57.40, GSM8K
  10.84 to 54.36.
- **Attention Spoils Recurrence (2612.21548)** - across Qwen3.5 0.8B-27B, "recurrent keys collapse into
  roughly 4 effective dimensions out of 128, 767/768 heads on 4B fail a modeled retention screen, and
  capping attention at W=256 collapses distant recall to 3.1%-15.6%". Swapping only the 24 recurrent
  state matrices between paired prompts flips the answer to the donor in 100% of cases (32/32 at 4B,
  24/24 at 9B) - so the state carries something, but it is a compressed working memory, not a fact
  store.
- **Compute, Commit, Retrieve (2612.23920)** - four hybrids (Qwen3.5-9B, Mamba-2, dense, Nemotron). On
  exact retrieval, swapping the final state flips none of the answers; replacing recurrent-block
  contributions during prefill flips all. Keeping only the modified KV preserves 70-93% of the prefill
  shift; keeping only the modified state flips no answer. The shift sits at the evidence token, in the
  value vectors of a few deep attention heads: installing keys alone recovers none (-0.14 to 0.02
  logits), values recover most.

## Synthesis

Three different interventions - masking the cache, capping the window, swapping memories - converge:
the exact-recall pathway runs through attention, and recurrence's contribution is upstream computation
that must be committed into KV. This also explains why "the recurrent state has X capacity" arguments
fail: capacity is not addressability. A fixed state can be linearly decodable yet have no effect on the
margin once exact attention exists.

## Applicability to Rebar

- Rebar's Rust organ is the addressable store; the 3.08M network is the computer/reader. Keep it that
  way. Any proposal to make the slow path hold facts should be rejected unless it also shows standalone
  recall with the organ/attention unavailable.
- The compute-commit-retrieve pathway suggests a concrete design: the network computes a query/plan,
  the organ writes exact spans into the active context, and a late layer reads them. That matches
  Rebar's `ContextPackage` + span assembly. Do not ask the recurrent summary to carry the value.
- For BFCL, argument values must come from the tool schema/context spans, not from a recurrent summary;
  for LME, the answer span must be mounted, not remembered.

## Expected gain / risk

- Gain: avoids wasting Rebar's 3M parameters on memory that cannot do exact recall; directs capacity to
  routing/repair/verification.
- Risk: these are 4B-32B hybrids with dozens of recurrent layers. At 3M with a 128-byte window, the
  "attention" may be too small to be the store - which is exactly why Rebar has the organ. The risk is
  the opposite: removing the organ at inference and expecting the state to cover it (see finding 03).

## Open questions / contradictions

- The recurrent state does carry global properties (language, style, entity identity) and can be
  causal for answers when swapped in pairs (2612.21548). "Not a store" is not "not used".
- 2612.20573's zero-recall result is for masked prefixes only; it does not say the recurrent path is
  useless when attention is present, only that it has not learned to substitute for it.
