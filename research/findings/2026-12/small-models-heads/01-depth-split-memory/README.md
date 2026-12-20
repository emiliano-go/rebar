# 01 - Depth-split memory: early/boundary layers aggregate, late layers reason

**Confidence:** high (4 independent papers, 3 model families, 1.2B-8B)
**Promise for Rebar:** high - directly changes where organs are placed and how many memory states are kept.

## Claim

Long-context memory in a transformer is not uniformly distributed across depth. A small number of
layers carry most of the retrieval/memory function - the bottom layers act as context aggregators and
a few boundary layers (first 1-2 and last 2-4) carry the recurrent write - while the interior and upper
layers are query-conditioned reasoners that need the memory only as a read-only signal. Consequently:
(1) memory state can be shared across layers with per-layer read maps at small cost, and (2) organs
that *store* should sit low/boundary, organs that *decide* should sit high.

## Cross-paper evidence

- **Anchor (2611.04327)** - on Llama-3.1-8B, debiased CKA between TTT states is 0.92 among anchor
  layers {0,1,28..31} vs 0.49 among interior layers. Disabling the TTT update in the interior 26 layers
  leaves WikiText PPL unchanged (10.01 vs 10.19) and shrinks the persistent state 5.3x (37.7 MB vs
  201.3 MB); disabling it in the 6 anchor layers explodes PPL to 487.56. One shared state + per-layer
  read maps keeps 12.6 MB instead of 201.0 MB (16x) and raises throughput 3.41 -> 7.25 k tok/s.
- **PRECOG (2608.02560)** - injecting a pre-computed SSM state only into the *bottom* 12 of 24 layers
  keeps 99% of full-stack F1 (72.5 vs 73.4) at half the storage; top-12 injection gets 65.0 and top-6
  58.0, close to the no-context floor of 35.0. "the lower SSM layers act as context aggregators while
  upper layers perform query-conditioned reasoning".
- **Gordian (2612.18111)** - when RoPE is removed during upcycling, attention does all exact retrieval,
  so placement matters more; CARVE selects layouts by a teacher-forced retrieval objective and "keeps
  early layers linear". Final hybrids stay within 3 points of RoPE twins in 22/24 cells and match/beat
  them at 256k (4x trained length) with 3% of the KV cache.
- **Depth-MOPD (2612.28238)** - RL specialists diverge from their shared base most at intermediate
  layers, where output-only distillation leaves large gaps; interior KL reaches 2.3x the output-layer KL
  (1.5B/7B) and 6.3-9.1x (3B). Fusing specialists at dynamically selected intermediate layers closes
  ~90% of the base-to-specialist gap and beats domain-routed output-only MOPD by 8.2-14.5 pp, with
  39.7% less training compute than full-depth supervision. Fusion weights are balanced early and
  domain-specific deeper.
- **Hybrid-LM memory study (2612.28608)** - in 1.3B hybrids with 0-8 of 24 softmax layers, the
  recurrent state's effect on factual recall (net of a random control, softmax attention to the fact
  masked) falls below 0.5 after two softmax layers and to 0.05-0.15 at eight, even though the answer
  remains linearly decodable from summed linear-attention outputs. Attention supports exact copying;
  recurrent state carries global properties such as output language.

## Synthesis

Four mechanisms produce the same shape from different angles: a recurrent state is a *low-rank
summary* whose value is highest where features are still generic (bottom), a small number of
*boundary* layers own the write because they sit at the interface between local and global
computation, and the deep layers need the memory only through a query-conditioned read. The
practical consequence is that memory capacity should be spent once (shared state) with cheap
per-layer read maps, not duplicated per layer.

## Applicability to Rebar

- Put the deterministic memory-read organ (byte n-gram / archive fetch) at the **bottom half** and a
  shared recurrent state at the **boundary** layers; keep the composer/verifier/tool-selection heads
  late. This is a placement change, not a new mechanism, and is CPU-testable.
- Anchor's read-map trick is the right shape for a 3.08M model: one shared state `A` plus per-layer
  `chi_l(A)` (a learned stretch+rotation) instead of L independent states. Parameter cost is O(L*d^2)
  for the maps vs O(L*d^2) for states - but the *state* itself is halved or more because only anchors
  need a write path.
- Expect a small perplexity cost (Anchor loses a few points of commonsense accuracy: LAMBADA 72.27
  vs 75.28 baseline) traded for a large state/throughput win.

## Expected gain / risk

- Gain: 5-16x smaller persistent state; 2-4x throughput on memory-bound decode; possibly better
  long-context recall per parameter.
- Risk: anchor layers at 8B may not be anchor layers at 3M; the bottom-12 result is from SSM state
  injection into a 1.2B model. Verify placement empirically on Rebar rather than importing the indices.
- Risk: sharing one state across layers can entangle gradients; Anchor needed identity-initialized maps.

## Open questions / contradictions

- Anchor says retrieval is concentrated at *both* ends (0,1,28-31); PRECOG says the *bottom* half is
  sufficient. These differ because Anchor's state is TTT (a write memory) while PRECOG's is an injected
  initial condition. Rebar should test both "bottom-only" and "bottom+top-boundary" layouts.
