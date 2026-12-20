# 07 - Not decode levers at 3M parameters: KV compression, layer skipping, memory savings

**Rank last (negative result). Expected: <=1.0x decode, sometimes slower.**

## Claim
At 3.08M parameters and a few hundred KB of KV per row, the decode bytes are weights. KV compression, layer skipping and RSS reduction are capacity/quality levers; sold as decode-speed levers they are neutral or negative.

## Cross-paper evidence
- Gemma 4 K=V (2611.23035): exact 37.5% global-KV reduction gave 1.30x/1.11x in one path but the runtime prototype was 4-9% *slower* at equal batch because weights are ~85% of decode bytes.
- Write, Return, Reserve (2612.02487): KV concurrency only helps below CPU saturation; no detectable difference once saturated.
- MemVanta (2611.27997): -47.5% RSS, 1.52 vs 7.76 tok/s generation (5x slower).
- vSkipper (2609.37062): FlexiDepth skipping decodes *slower* than the base model in a standard loop; gains need route-guided cohort execution.
- RegLUT (2612.08817): speculation itself was slower (0.41-0.62x) for a small model.

## Novelty vs prior work
These are already in `inference-speed` as individual findings; the new synthesis is the ordering rule: at this scale, optimize weight sweeps per row first (01), then branch/structured work (04), then admission (05), and only then bytes. Byte-level compression is fourth because it is compute-bound after packing.

## Mechanism
Weight traffic per row = params x bytes; KV traffic per row = 2 x layers x heads x head_dim x window x bytes. For 3.08M params the first term is MBs and the second is hundreds of KB at 2k window.

## Expected effects
- KV compression: decode ~1.0x, capacity up, quality risk.
- Layer skipping: FLOPs down, latency flat or worse without cohort routing.
- Quantization after row packing: <10% (compute-bound), quality risk.

## Falsifiable predictions
1. Halving KV bytes changes decode step time by <5% at 128 rows.
2. Skipping 25% of layers without row-cohort grouping is <=1.0x.
3. After 8-row packing, int8 weights give <15% over f32 (compute floor).

## Implementation sketch and risks
Do not implement as a speed change; keep KV compression for capacity and quality projects. Risk: a benchmark at batch 1 makes KV compression look like a decode win.
