# Super-transformers: architecture and training levers for Rebar's 3.08M byte-level decoder

Scan date: 2026-12-20. Corpus: 983 unique arXiv records harvested across 28 topic queries
(2025-12 to 2026-12 prioritized plus foundational), 38 papers read in full text, 1 at
abstract level ([papers-read.md](papers-read.md)). Cross-paper synthesis:
[synthesis.md](synthesis.md). Ranked by promise x confidence for Rebar (3.08M params, byte-level,
d128/8L/4H/hd32/ffn512/4 experts top-2, carry-window 128+band, ~5.6k B/s decode,
~20k B/s prefill, LME EM .2617/F1 .3497, BFCL ~28%).

Local evidence in this directory comes from probes on the shipped arm
(`models/rebar-intent-v3d.pt`, 3,079,826 params) run CPU-only; raw numbers are in
`research/prototypes/super-transformers/results/`.

Companion artifacts: prototypes and probe scripts in
`research/prototypes/super-transformers/` (README there lists the commands), and the
MBP factorization proof plus its numeric check in `research/proofs/super-transformers/`.

**Pass 2 (after the first round of tests): [pass2/README.md](pass2/README.md).** Seven of the eight
first-pass candidates came back null or weak; the one that justifies a larger test is
[SpanDecode](pass2/09-span-decode.md) - an extractive output space over spans plus a template grammar,
backed by two local probes: 99.7% of target bytes are copy-or-template coverable, and a 32k-parameter
pointer head on frozen hidden states recovers the copy source at 94% top-1 while the arm's own attention
is at chance.

**Cycle 3 (after the second round of tests): [pass3/README.md](pass3/README.md).** SpanDecode's pointer
head reproduces (94.3% top-1) but the learned template trie transfers badly (fallback 48.7% BFCL / 36.9%
LME against a 5% prediction); BlockDiffuse's forward amortization is measured (10.6x at B=16) while its
quality needs training. Four new candidates: SelectorFirst (cross-encoder selection), SchemaSpanDecode
(schema-derived templates), BlockRefine (train only the refinement head), PrefixLedger (typed multi-turn
state).

## Measured facts about the shipped arm (new this scan)

| Measurement | Value | What it implies |
|---|---|---|
| Parameter budget | blocks 2.14M (69.5%), pool 790.5k (25.7%), slow path 98.6k, emb 33.3k, head 16.4k | The 8 dense-ish blocks and the shared pool are where any capacity decision happens |
| Expert routing, top-2 share | L0 e0=.50; L7 e0=.39 e2=.53, e1=.03 e3=.05 | Boundary layers are near-collapsed; 2 of 4 experts are nearly dead at the last layer |
| Expert-off ablation KL | 0.001-0.017 nats everywhere | The 790k-param pool is nearly redundant on intent-style inputs |
| Routing entropy | 0.82 (L7) to 1.21 nats (L0) of max ln4=1.386 | Middle layers route broadly, edges collapse |
| Window ablation, 800-byte docs | CE 7.1896 at w=32, 7.1715 at w=64, 7.1125 at w=128; w>=128 bit-identical | Only ~0.08 nats separate 32 from 128 bytes; nothing beyond 128 is used |
| SwiGLU activation sparsity | <0.13% of activations below 1e-3 | No free sparsity: activation pruning/early exit is not available |
| int8 (per-row) all weights | KL 0.0036, top-1 agreement 98.1% | Robust to 8-bit, but `emb.weight` alone accounts for most of the error (KL 0.0024) |
| Low-rank r=50% per tensor | Every block matrix destructive (KL 0.3-0.7, top-1 65-82%) | No free low-rank factor in the dense blocks |
| Low-rank r=50% on slow path | `slow.wq/wk/wv/read_proj/write_g/erase_g`, `pc_head`, `sq` at L3/L7: exactly 0 KL | These are dormant on ordinary text; parameters are not earning their keep there |
| Slow-path level gates | 0.925 / 0.300 / 0.274 / 0.123 | Only the local level is heavily used |
| Embedding stable rank | 43 of 128 (rank-90% at 86) | The tied byte embedding/head is dense and load-bearing |

## Ranked candidates

| # | Candidate | One-line mechanism | Expected effect | Evidence | Confidence |
|---|---|---|---|---|---|
| 1 | [MBP-Byte](methods/01-mbp-byte.md) | Predict 2-4 bytes per forward with a hierarchical head (full byte-1 head, low-rank byte-2+ heads), grammar-masked | decode 1.6-2.4x bytes/s at k=2-4, PPL neutral to slightly better | LCA-MBP Pareto front; scratchpad patching; MTP literature; measured 5.6k B/s decode | high (speed), medium (quality) |
| 2 | [LoopReBar](methods/02-looprebar.md) | Apply the block stack twice with a learned loop embedding and 4-8 latent workspace slots; elastic depth at inference | capacity up at zero parameter cost: PPL -3-8%, LME/BFCL +1-3pp | Causal Latent Workspace beats controls at 0.918M; UT memory tokens necessary; Dory loop curriculum | medium |
| 3 | [SGAT-Pool](methods/03-sgat-pool.md) | Replace the 4-expert SwiGLU pool with many single-neuron linear experts, product top-k, routed by a low-dim entropy/byte-class signal | recover the pool's 790k params: PPL -2-5% at equal params, routing entropy up | sgatlin isoflop wins; EntropyMoE routes on scalar entropy with 400 params; measured collapse + redundancy | medium-high |
| 4 | [FFN-Profile](methods/04-ffn-profile.md) | Allocate FFN width non-uniformly by depth from measured intrinsic dimensionality (middle-heavy) at fixed total params | PPL -1-3% at equal params, or -10% params at equal PPL | 58-LLM middle-heavy profile; Rebar's per-layer FFN sensitivity | medium |
| 5 | [RoPE-Budget](methods/05-rope-budget.md) | Measure per-layer positional demand, then allocate rotary pairs (or NoPE layers) under a fixed budget | PPL -0.5-1.5% at zero params; better length extrapolation | Layer-wise RoPE allocation; NoPE overfits absolute positions; hd32 has only 16 pairs | medium |
| 6 | [ConvByte-Stem](methods/06-convbyte-stem.md) | Depthwise causal conv (k=3-5) before attention to supply local n-gram features cheaply | PPL -1-3%, speed -1-3% | MultiHeadPalette uses causal conv k=4 as its position mechanism; PheromoneLM conv backbone; measured locality | medium |
| 7 | [SinkGate-Precision](methods/08-sinkgate-precision.md) | Post-SDPA output gate plus sink/embedding-priority mixed precision | stability + small PPL; int8 KL cut | Sink spectral analysis; SinkRound; measured emb-dominated quant error | medium-low |
| 8 | [CopySpec](methods/07-copyspec.md) | Draft from the existing copy/engram candidates, verify in one forward | **measured negative**: 0.47 accepted bytes per verify (upper bound) | local `probe_copy.py`; super-decode speculation findings | high (negative) |

## Cross-cutting conclusions

1. **The pool is the cheapest capacity target and the weakest link.** 25.7% of parameters,
   collapsed boundary routing, and per-expert ablation KL an order of magnitude below the
   quantization noise floor of a single tensor. Any pool redesign should be evaluated by
   routing entropy and expert-off KL, not only by loss.
2. **Attention reach beyond ~64-128 bytes is not used.** The measured window curve saturates
   at 128 and is flat beyond it, so parameter spend should go to state/memory/depth, not to
   longer attention. This is consistent with hybrid-model evidence that softmax attention
   does exact retrieval while recurrent state carries global properties.
3. **The model is compression-hostile below ~75% rank but quantization-tolerant at 8 bits.**
   The tied embedding/head is the single most quantization-sensitive tensor; the slow path is
   idle on ordinary text and is the one place with exact low-rank zeros.
4. **Zero-parameter reallocations (FFN width profile, rotary budget) are the only levers
   that cannot lose on capacity**; they are cheap to ablate and should be tried before any
   parameter-adding redesign.

## Contradictions and tensions

- **Loops help or not?** Causal Latent Workspace and Dory report gains from shared-depth
  recurrence; the earlier Rebar finding "loops refine not reason" and the UniMatrix
  associative-recall failure say recurrence alone does not add reasoning or exact recall.
  Resolution: loops need an external memory/workspace to be worth it, and should not be
  expected to replace attention for recall.
- **MoE helps or not?** EntropyMoE and sgatlin report isoflop wins; Rebar's own pool is
  nearly redundant. Resolution: the win comes from many small, well-routed experts, not
  from four large ones with a hidden-state router.
- **Byte patching helps or not?** Hierarchy is an efficiency tradeoff; pure byte-level wins
  on character manipulation, patching wins at scale where compute dominates. At 3M params
  with a 128-byte window, compute is not the binding constraint, so hierarchy should not be
  imported for its own sake.
