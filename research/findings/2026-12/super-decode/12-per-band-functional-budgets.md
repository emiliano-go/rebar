# 12 - Per-band budgets: schedule bands by measured cost and function, not uniformly

**Second pass. Rank 6. Expected: 5-10% from a cost-proportional budget; more only if precision sensitivity is measured.**

## Claim
Bands are not interchangeable: memory/write work concentrates low, reasoning high, and attention cost grows with position while MLP cost does not. A uniform thread count, precision and prefetch distance across bands over-serves cheap bands and under-serves expensive ones. Give each band a budget row `{threads, precision, prefetch distance, order}` derived from its measured time share and its quality sensitivity.

## Cross-domain evidence
- `small-models-heads` finding 01 (depth split) and cross-cutting observation 1: four independent papers find memory/aggregation sits low and a few boundary layers carry the write; depth is functional.
- `cross-domain` finding 02 (byte information allocation): bytes are a compute-allocation choice; spend layers at boundaries and pool the middle.
- VALSE (2610.07606): per-layer sub-batches by argsort cut gather/scatter overhead; layer skipping is orthogonal to width.
- vSkipper (2609.37062): route-guided cohort execution turns skipped layers into latency; skipping alone can decode slower.
- super-decode 02 (dispatch fusion) and GPUFreeLinScaleLLM (2611.37426): prefetch timeliness is per working set; a band with a different working set needs a different distance.
- RegLUT/FairyFuse: register blocking and fusion gains are kernel-shape specific.

## New conclusion
Uniform per-band scheduling is an implicit assumption that bands have equal cost and equal sensitivity. The depth-split evidence says they differ functionally, and the kernel evidence says the optimum block/prefetch shape depends on the working set. The new method is a **budget table with two independent axes**: time share (where to spend threads) and quality sensitivity (where to spend precision). A band can be expensive but insensitive (spend threads, not bits) or cheap but sensitive (the reverse). No scanned paper builds this table for a 3M CPU decoder.

## Novelty vs prior work
VALSE/Vskipper skip or group layers at serving time; thread pools are sized globally. The budget table is per band and two-axis (time share vs quality sensitivity), which neither line of work does.

## Mechanism
Profile per-band time and L2 misses at 1/4/8 threads; measure a sensitivity proxy per band (decision margin change under perturbation, or output divergence under precision cut). Budget threads proportional to sqrt(time share) (diminishing returns), precision by sensitivity, prefetch distance by working set. Recompute offline, store as a table.

## Expected effects
- 5-10% from better thread allocation if per-band times are heavy-tailed (attention at long positions vs MLP).
- Precision cuts in low-sensitivity bands: >10% only if they are also bandwidth-heavy; after row packing (compute-bound) <10%.
- CPU/RSS unchanged.

## Falsifiable predictions
1. Per-band time is heavy-tailed: the slowest band is >=3x the median at 2k context.
2. A cost-proportional thread budget beats uniform by 5-10% in decode, and the gain grows with context length.
3. Cutting precision in the lowest-sensitivity quartile costs <1% on the battery while saving >10% of bytes in those bands.
4. Skipping the cheapest bands does not improve latency (they are not the critical path) - a negative that distinguishes "functional" from "expensive".

## Implementation sketch and risks
A profiling harness per band (time, misses, margin), a table in the decoder config, and a scheduler that reads it. Risks: per-band thread counts fragment the pool and add dispatches; sensitivity proxies may not transfer to the benchmark; the table overfits one context length.
