# 39 - Pre-scaled epilogue: exact by Lean, only 1.01x faster in the probe

**Cycle 57. Code probe + Lean check. Mechanism closed on its own bar.**

## Claim
If each weight row's scale is a power of two, the dequantization epilogue is an exact integer shift instead of a per-row f32 multiply. That is mathematically exact, but it is not a speed lever: the measured epilogue cost is 0.04836 ms per 65,536 elements for the f32 scale+offset and 0.04783 ms for the integer shift (1.01x), against a pre-registered >=2x.

## Cross-domain evidence
- intdot-l2 closure (31/32/34/35): the integrated path lost to the epilogue/scalar tail, not to the dot.
- Maddwd.lean and Exact8.lean: exactness bounds for the i16 and nibble paths.
- RegLUT/FairyFuse: kernel wins come from instruction count, but only when the removed instruction is on the critical path.

## Novelty vs prior work
Pre-scaling is standard fixed-point practice; this pre-registers the epilogue-share claim and measures it on the exact kernel rather than assuming it.

## Mechanism
`Prescale.lean` (headless, exit 0): for `0 < 2^e`, `(k * 2^e) / 2^e = k` - a power-of-two row scale is invertible exactly, so the epilogue can be a shift. `prototypes/super-decode/rust-dispatch/src/bin/epilogue.rs` times the two epilogues per accumulator element over 65,536 elements, 200 reps.

## Expected effects
- Predicted: epilogue instruction share falls >=2x.
- Measured: 1.01x. Both variants autovectorize to one arithmetic op per element and are load-bound; removing the f32 multiply does not shorten the loop.

## Falsifiable predictions
1. The shift epilogue is <1.1x the f32 epilogue (measured 1.01x) - confirmed, so the >=2x claim is rejected.
2. Any e2e gain from pre-scaling is <1.2x, below the kill line - the mechanism is closed unless the integrated epilogue shows otherwise.
3. The integer epilogue's benefit would appear only if the multiply were a dependency in a longer chain, not in this throughput loop.

## Residual
The probe measures the epilogue in isolation; the integrated kernel could still differ, but with a 1.01x ceiling the pre-registered bar cannot be met. Closed. Fresh ingestion this cycle: 15 papers.
