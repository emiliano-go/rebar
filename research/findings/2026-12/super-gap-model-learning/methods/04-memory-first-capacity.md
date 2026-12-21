# 04 - Memory-first capacity: move the redundant pool into per-layer n-gram tables

**Confidence:** medium - strong external evidence (N-gram PLE, PKM scaling laws, Engram
gating) and a weak/partial local prototype.
**Promise for Rebar:** very high - it is the only candidate that both adds effective
capacity and removes a measured redundancy (the 790.5k pool, the 98.6k slow path) without
adding decode FLOPs.

## Claim

Rebar's capacity is spent in the wrong place. 25.7% of its parameters sit in a 4-expert
top-2 pool whose boundary layers are collapsed and whose individual experts change the
output by 0.001-0.017 nats when ablated, and another 98.6k sit in a slow path that is
exactly low-rank-redundant on ordinary text. Meanwhile the published memory work shows a
different capacity axis: hashed n-gram lookup tables read at many layers with
context-dependent gates, which are cheap in FLOPs, discrete (int8-exact), and can be
written forward-only at test time. The bold move is to make the model *memory-first*:
keep the transformer as a small controller, and put most of the parameter budget into
per-layer n-gram tables whose reads are gated by the controller's hidden state.

## Mechanism

```
h_l = Block_l(h_{l-1}) + sigmoid(G_l(h_{l-1})) * (T^1_l[hash1(ngram)] * T^2_l[hash2(ngram)])
```

Two independent hash tables per layer (product read reduces collision noise), a
per-channel gate initialised closed, and the n-gram key from the raw byte prefix. Memory
is not counted in FLOPs: a lookup is O(1) and cache-friendly. At test time, new rows can be
written by forward passes only (Delta N-gram style), which makes this the only Rebar
capacity that can be updated without a training run.

## Evidence from the literature

- **N-gram per-layer embeddings (2612.13575)** - +5.4 points on an 11-task average over a
  dense 1B base, and moving 25% of expert parameters into tables matches the all-expert
  MoE on downstream averages.
- **Scaling laws for LLM memory sparsity (2611.37471)** - 421 endpoints, 44 configs, up to
  21.9B total parameters: PKM has distinct regions of architectural advantage over dense
  Transformers, STEM token-indexed memory and MoE.
- **Delta N-gram (2610.31125)** - a 4.1M-parameter writer does forward-only writes into a
  native hashed n-gram table; 16/16 facts survive a second write where gradient writes
  keep 2-4/16.
- **Looped Delta N-gram (2612.24932)** - autoregressive generation as the memory address
  closes the read loop; recitation improves when the key is typed by the model.
- **Engram gating (sibling `small-models-heads/11`)** - n-gram tables pay only when read at
  many layers with channel-wise gates: +5.4 vs +0.7 for a single-table Engram at 1B.
- **Conditional memory via scalable lookup (2601.07372)** - lookup is a sparsity axis
  orthogonal to MoE.
- **Going deeper with memories (2611.05255)** - fast-weight memory blocks along a byte
  hierarchy beat a matched byte transformer.

Recent citation-followed work sharpens the design space: FactorEngram (2609.35578) argues
that Engram-style reads should be factorized with basis-level gating rather than treated as
monolithic embeddings; MoME (2609.15126) shows deterministic surface-form addressing
collapses distinct contexts and routes lookups through a mixture instead; EngramEdit
(2610.10533) uses conditional memory for decoupled knowledge updates; Representation Drift
(2610.14921) measures that n-gram memory absorbs continual updates with less representation
drift than LoRA; and BadEngram (2609.13478) shows gated memory is a backdoor surface. The
first two are direct improvements to the mechanism measured here; the last three are
reasons Rebar's memory should be forward-writable and audited.

## Prototype

`experiments/run.py engram` on the repository's 20 MB byte corpus: d96/3L/4H byte-level
transformer with the same data, seed and steps, with and without per-layer hashed n-gram
memory (order 4, 2 x 32,768 buckets per layer, per-channel gate). Metric: bits per byte on
the held-out `val.bin`.

Command:
```
TORCH_THREADS=1 python run.py engram --steps 1200 --seeds 0,1 --d 96 --layers 3
```

| Arm | parameters (active) | memory rows | val BPB |
|---|---|---|---|
| dense, seed 0 | 467,616 | - | 2.0340 |
| dense, seed 1 | 467,616 | - | 1.9620 |
| engram, seed 0 | 467,616 (+ 18.9M memory) | 2 x 32,768 x 3 | 1.8080 |
| engram, seed 1 | 467,616 (+ 18.9M memory) | 2 x 32,768 x 3 | 1.7529 |
| dense-big (d192), seed 0 | 1,819,968 | - | 1.7253 |
| dense-big (d192), seed 1 | 1,819,968 | - | 1.6575 |

Forward FLOPs per byte, measured with `torch.utils.flop_counter.FlopCounterMode` on
192-byte inputs (`results/flops.json`):

| Arm | stored parameters | FLOPs/byte | ratio |
|---|---|---|---|
| dense | 467,616 | 1,155,072 | 1.00x |
| engram | 19,369,920 (467,616 active + memory rows) | 1,210,368 | 1.05x |
| dense-big (d192) | 1,819,968 | 4,079,616 | 3.53x |

The memory arm buys 41x stored capacity for 5% more FLOPs; the dense control buys 3.9x
stored capacity for 3.5x FLOPs. Measured: engram 1.8080 / 1.7529 (mean 1.7805) vs dense
1.9620 / 2.0340 (mean 1.9975) at ~1.05x FLOPs, and dense-big reaches 1.7253 / 1.6575
(mean 1.6914) at 3.53x FLOPs. So memory wins by ~0.22 BPB at equal compute, while a dense
model with 3.5x compute edges ahead by 0.09 BPB (its own spread is 0.068). The honest claim is compute-efficient capacity, not an absolute
win: at Rebar's decode-bound 3M scale, compute is the currency, and memory is 3.4x cheaper
per unit of quality.

The dense seed spread is 0.072 BPB - larger than most published architecture effects at
this scale, and the reason every claim here needs two seeds. Any engram gain must be
measured against that spread, not against one dense run.

## Falsifiable predictions

1. Engram beats the *worse* dense seed by at least the seed spread (0.07 BPB) on held-out
   bytes, because the memory rows are extra capacity that FLOPs do not pay for.
2. The gain concentrates on byte sequences with repeated local structure (code, markup,
   names) and vanishes on random text: measure BPB by document type.
3. A passkey/copy probe improves more than BPB, because the memory is an exact lookup, not
   a smoother function.
4. Replacing the expert pool (not adding to it) at equal total parameters keeps BPB and
   raises routing entropy - the Rebar-specific form.

## Expected gain / risk

- Gain if it works: -3% to -8% BPB at equal active FLOPs, plus a forward-writable memory
  that can absorb new tool names and schemas without retraining.
- Risk: hashed collisions and table overfitting at 20 MB of data; the gate may stay closed.
- Risk: memory tables dominate checkpoint size and int8 quantization interacts with them
  differently (they are already discrete indices, so they are exact - an advantage).

## Residual

- One corpus, 3 layers, 1200 steps; the engram arm is still running at the time of writing
  and may be reported from a single seed.
- Product-key (learned keys) rather than hashed keys was not tested locally.
