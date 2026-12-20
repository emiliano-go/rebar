# 03 - SGAT-Pool: many small linear experts with a low-dimensional router

**Status:** candidate, not trained. **Evidence:** strong local measurements (routing collapse, expert-off KL,
pool parameter share) plus sgatlin / EntropyMoE / REAP. **Promise:** high. **Confidence:** medium-high.

## Claim

The shared pool is 790.5k parameters (25.7% of the model), its boundary-layer routing is near-collapsed
(L7 top-2 mass: e0 .39, e2 .53, e1 .03, e3 .05), and turning off any single expert at any layer changes the
output by only 0.001-0.017 nats. A pool of many single-neuron *linear* experts, selected by a
low-dimensional signal, is a better use of the same parameters.

## Mechanism

- Experts: `M` linear neurons, each `y_m = (w_out,m · x) w_in,m` - no nonlinearity between selection and
  output (sgatlin). With `M = 256` at width 128, that is 256 x 2 x 128 = 65.5k params, or `M = 512` for
  131k.
- Gating: product top-k over the selected neurons (`prod_k g_m`), as in PEER/sgatlin.
- Router input: a low-dimensional feature `r_t` instead of the 128-d hidden state:
  `[byte-class one-hot (letter/digit/space/UTF-8 continuation/punct), local entropy proxy, layer id]`
  projected to `M` scores. EntropyMoE routes 25 layers with 400 router parameters total, using only scalar
  patch entropy, and beats hidden-state routing.
- Keep one shared dense SwiGLU expert so the always-on path is unchanged.
- Reinvest the freed parameters: widen the dense FFN per the profile in finding 04, or raise `M`.

## Novelty versus prior work

- Rebar's pool: 4 SwiGLU experts, top-2, per-layer router over the hidden state, shared across layers.
  sgatlin (2606.07414) shows single-neuron linear experts with product top-k beat dense FFNs in isoflop
  comparisons, and that removing the expert nonlinearity is what makes both efficiency and interpretability
  work.
- EntropyMoE (2608.06398) routes byte *patches* on scalar entropy with a 400-parameter router; here the
  routing signal is byte class plus a local entropy proxy, at 3M parameters and per byte, and the
  acceptance criteria are routing entropy and expert-off KL rather than BPB alone.
- REAP (2611.12240) finds expert *pruning* beats merging; the pool here is pruned-by-construction from
  4 large experts to many small ones, with the freed budget explicitly reallocated.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -2% to -5% at equal total params | more experts, better routing, budget reinvested |
| LME EM/F1 | +0.5 to +2pp | capacity recovered where the pool was redundant |
| BFCL | +0.5 to +1.5pp | expert specialization on tool families |
| decode speed | neutral to +10% | top-k over many tiny experts is fewer FLOPs; gather cost rises |
| routing entropy | +0.5 nat per layer | measured target, not a guess |
| mean expert-off KL | >=0.1 nats (from 0.017) | experts become individually necessary |

## Falsifiable predictions

1. After training, per-layer routing entropy is >=1.2 nats at every layer (today L7 is 0.82).
2. Mean expert-off KL rises by at least 5x over the current pool at matched loss.
3. At matched total parameters, the SGAT pool lowers held-out BPB by >=2% versus the 4-expert SwiGLU pool.
4. Byte-class routing matches or beats hidden-state routing at matched router parameter count - if it
   does not, the entropy signal is not the mechanism and the claim is wrong.

## Implementation sketch

- Python: new `SharedPool` variant; router features computed from ids (byte class is free) and a running
  local entropy estimate; product top-k with the existing load-balancing auxiliary loss.
- Rust: experts are rows of a matrix; top-k selection is a partial sort over M scores; the product gate is
  k multiplications. The existing `pool` op in `decoder-rs/src/model/block.rs` already does a top-k gather
  (`sel = &order[..pool.top_k.min(e_n)]`), so the change is a shape change plus a gate formula, not a new
  kernel.
- Keep the router's output dimension `M` a multiple of 16 for the SIMD path.

## Risks

- Tiny experts are memory-scattered: each selected neuron reads two 128-float rows; at k=4-8 that is
  8-16 rows per byte per layer, still small against the dense FFN's traffic.
- Load imbalance and dead neurons are likelier with many experts; use the same entropy/load metrics as the
  acceptance test.
- At 3M parameters the pool may simply be too small for specialization; the measurement is the arbiter.
