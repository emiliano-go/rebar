# Cross-paper synthesis: what 983 records and 39 deep reads say about a 3.08M byte-level decoder

Scan date 2026-12-20. Every claim below is either marked **[M]** (measured locally on the shipped arm,
numbers in `research/prototypes/super-transformers/results/`) or cites the arXiv ids that carry it.
"New" means not already in this repository's `research/findings/2026-12/` tree.

## The corpus

983 unique records from 28 arXiv API queries (2025-12 to 2026-12 prioritized, foundational included),
39 papers read in full text, 12 checked at abstract level, the rest triaged by title/date/category.
Full table: [papers-read.md](papers-read.md). The queries covered byte-level/tokenizer-free modeling,
small-model scaling, MoE, attention variants, state-space/recurrence, positional encoding and length
generalization, distillation, quantization/tying, long context, data/curriculum, inference efficiency,
n-gram memory and induction-head mechanisms.

## Ten conclusions

### C1. Byte patching is a compute optimization with a quality tax, not a capacity win at 3M

Hierarchical byte models lose to flat byte models on character manipulation (2609.00463), the mechanism is
patch lag - within a patch, predictions use a stale representation until the patch closes (2605.09630) -
and flat byte transformers with token-superposition training and hash embeddings overtake subword models as
size grows (2610.05978). **[M]** At a 128-byte window the decode cost is already bounded and the window
curve saturates at 128 (CE 7.1125 at 128, identical at 192/256/512), so sequence-length compute is not
Rebar's binding constraint. *New relative to the repo's byte-level finding* (which established that BPE
leads at 350M matched data and bytes win asymptotically): the architectural consequence at 3M is to keep
the flat byte stream and spend the parameter budget on capacity, not to import a patchifier.

### C2. The tied byte embedding/head is a capacity bottleneck and must not be compressed

**[M]** `emb.weight` (260x128) is the single most sensitive tensor: rank-50% truncation gives KL 10.1 and
7-8% top-1, and at int8 it accounts for 0.0024 of the total 0.0036 KL (67%) while stable rank is 43/128.
The LM-head study (2608.16671) separates the geometry from the causal claim: reducing *backward* rank
hurts, and an equally ranked *factorized forward* head hurts much more, so the projection is real but the
harm comes from how it is restricted, not from tying per se. At a byte vocabulary V=260 is only ~2x the
width, unlike a 50k-vocab LLM, so Rebar's tied head is mild. *New*: the repo has no embedding/head finding,
and the practical rule - protect `emb`, never factor it - is opposite to the usual "compress the embedding"
instinct.

### C3. Capacity demand is middle-heavy on three independent axes, so reallocation beats addition

**[M]** FFN input intrinsic dimensionality (k90 of 512): 35, 82, 167, 218, 242, 247, 224, 84.
**[M]** RoPE-off KL by layer: 0.70, 1.42, 2.83, 1.24, 0.61, 0.32, 0.18, 0.11.
**[M]** Expert routing entropy: 1.21, 1.20, 1.15, 1.07, 1.18, 1.20, 1.10, 0.82.
Width demand, positional demand and routing diversity all peak in the middle and collapse at the ends, and
the paper literature reports the same FFN profile across 58 LLMs (2611.32782) and heterogeneous per-layer
positional demand (2610.39223). *New*: the three-axis agreement on one model and the reallocation rule
(edge layers narrow/NoPE/fewer experts, middle layers wide/rotary/many experts) at fixed parameters.

### C4. A 4-expert top-2 pool is over-parameterized and under-routed at 3M

**[M]** The pool is 790.5k params (25.7%), L7 routing is nearly collapsed (e1 3%, e3 5%), and disabling any
single expert at any layer changes the output by only 0.001-0.017 nats. The literature points the other
way from "few large nonlinear experts": single-neuron *linear* experts with product top-k win isoflop
comparisons (2606.07414), scalar-entropy routing with 400 router parameters beats hidden-state routing on
byte patches (2608.06398), and pruning beats merging when experts are compressed (2611.12240). *New*: the
concrete redesign - many small linear experts, low-dimensional byte-level routing signal, acceptance
judged by routing entropy and expert-off KL rather than loss alone.

### C5. Attention reach beyond the local band is not where capacity should go; the state is

**[M]** Extending the window past 128 changes nothing bit-for-bit, and 32 bytes already recover all but
0.08 nats on 800-byte documents. Hybrid-model interventions split memory cleanly: softmax attention drives
exact retrieval and formatting while the recurrent state carries global properties such as language
(2612.28608), and full attention actively suppresses recurrent learning - "attention spoils recurrence" -
with stochastic attention capping recovering it (2612.21548, already in the repo as 03-cap-the-shortcut).
*New*: at 3M the measured saturation means the next marginal parameter belongs in the carry/slow state or
in depth, not in a longer window; and if the carry is to learn, attention should be capped stochastically
during training.

### C6. Looped depth needs an external workspace and should be served elastically

Matrix-state recurrence fails associative recall near chance while a parameter-matched transformer succeeds
(2604.25930); memory tokens are necessary for a single-block Universal Transformer, with depth and memory
substituting (2604.21999); and an anchored, workspace-augmented loop beats anchored-loop controls in 5 of 6
byte-level settings at 0.918M and 101.7M (2610.22796). Dory shows the serving form: one looped checkpoint
with elastic depth and a difficulty-aware loop curriculum (2611.03998), and LoopMax makes looped decoding
cheap by drafting at shallow depth (2612.11533). *New for Rebar*: the loop is a parameter-reallocation
device (69.5% of Rebar's params are in the 8 blocks), but its gain must be attributed to the workspace, and
it should be trained at R=2 while serving at R=1.

### C7. Position should be a per-layer budget, and the deep tail can be NoPE

**[M]** Positional demand falls ~27x from L2 to L7. Layer-wise RoPE allocation shows heterogeneous demand
and transferable profiles (2610.39223), while the length-extrapolation study warns that even NoPE can
overfit absolute-position patterns learned inside the training window (2611.40623). *New*: with head_dim
32 there are only 16 rotary pairs, so allocation is a real budget; the tail layers are the donors and the
early-middle layers the recipients. A conv stem (2608-MultiHeadPalette uses causal conv k=4 as its only
position mechanism, 2612.26243) is the natural complement for short-range order.

### C8. At 3M, 8-bit weights are safe, 4-bit is unproven, and the error is local

**[M]** int8 per-row gives KL 0.0036 and 98.1% top-1 agreement; the error concentrates in the embedding.
**[M]** rank-50% truncation of every block matrix is destructive (KL 0.3-0.7, top-1 65-82%), while the slow
path, `pc_head` and the exact-path `sq` matrices are exactly redundant at rank 64 (zero KL) on ordinary
text. SinkRound finds the sink position is what learned rotations actually act on (2612.21533). *New*: the
compression order is (1) idle slow-path/pointer matrices, (2) 8-bit block weights, (3) never the embedding;
the dense blocks have no free low-rank factor.

### C9. Rebar is the ideal student for cross-tokenizer distillation, and the curriculum is the method

Byte-level distillation from token-trained teachers works by aligning byte representations to teacher
embeddings and then byte-level SFT, using ~125B bytes (2602.01007); a byte-level interface plus a
lightweight byte decoder head is a competitive cross-tokenizer distillation baseline (2604.07466); and the
byte-clock distillation finding already in the repo establishes the subword-endpoint objective. *New*:
because Rebar is already byte-level, no vocabulary alignment is needed - the entire difficulty of
cross-tokenizer distillation disappears, leaving teacher availability and the two-stage curriculum as the
only open issues.

### C10. Speed levers are substitutes; pick one measured bottleneck

Super-decode's row-packed band sweeps gave 4.66x locally, its speculation finding is negative on CPU, and
its conclusion is that row packing and speculation are substitutes. **[M]** Copy-drafting with the exact
n-gram candidates accepts only 0.47 bytes per verification (upper bound, n=2), below the ~1 byte
break-even. Multi-byte prediction amortizes the same weight traffic as speculation. *New*: the ordering -
row packing first, then multi-byte prediction only if the step is still weight-bound, speculation last -
and the measured negative for the zero-parameter drafter.

## Cross-reference with super-memory and super-decode

Read against `research/findings/2026-12/super-memory/` (7 + 5 candidates) and `super-decode/` (14 findings).

- **Division of labour.** Super-memory supplies structure for *state* (admission, clocks, supersession,
  provenance); super-decode supplies *bandwidth* levers; this scan supplies *capacity* levers inside the
  network. The three do not compete: a workspace slot bank (LoopReBar) is exactly where super-memory's typed
  units would live, and its write/read gates are the same admission question at 128 bytes.
- **Super-decode's substitution law applies to MBP-Byte.** Its conclusion 2 (row packing and speculation
  are substitutes) predicts MBP-Byte's speed gain shrinks after row packing. The quality half of MBP-Byte
  (multi-token auxiliary objective) is independent and should be evaluated separately.
- **Super-decode already owns the quantization speed case.** SinkGate-Precision keeps only the
  quality/sensitivity angle, and its finding that quantization is a per-behavior gate is consistent with
  the local KL measurement being dominated by one tensor.
- **Super-memory's C5 ("structure is scale-conditional: explicit state substitutes for reader capacity at
  small scale")** is the memory-system version of C6 here: at 3M, explicit workspace state is the cheaper
  form of depth.
- **No overlap** with super-memory or super-decode on FFN-Profile, RoPE-Budget, ConvByte-Stem, SGAT-Pool or
  LoopReBar; those are the five to assign first.

## Where the papers disagree

| Question | Pro | Con | Resolution |
|---|---|---|---|
| Byte hierarchy? | 2603.03583, 2605.09630 (efficiency) | 2609.00463 (quality), 2610.05978 (flat wins) | compute-bound vs capacity-bound regime; at 3M capacity binds |
| MoE at tiny scale? | 2606.07414, 2608.06398 | local pool redundancy | many small routed experts, not few large ones |
| Loops? | 2610.22796, 2611.03998 | prior Rebar "loops refine", 2604.25930 recall failure | loops need workspace; do not expect reasoning or recall |
| Longer window? | long-context literature | local saturation, carry/slow path | state, not window, at 3M |
| Speculation? | LoopMax, EAGLE | super-decode negative, local copy-draft 0.47 | substitutes with row packing; defer |
