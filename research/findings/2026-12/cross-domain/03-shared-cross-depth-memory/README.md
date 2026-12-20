# One shared memory across depth beats per-layer private memory

Status: synthesis of 3 papers + 1 partial CPU experiment.
Themes: fast weights/adapters, MoE routing, hybrid memory.

## Cross-paper findings

1. **Memory ownership need not follow depth.** `2610.05484` shares one fast-weight
   pool across all layers, so the memory recurs over time *and* depth: a deep layer's
   write in one chunk can be read by a shallow layer in the next. At equal state and
   active compute this adds 2.6 and 2.1 RULER points at 124M and 760M over
   layer-private TTT, and trains up to 1.39x faster because all layers' writes merge
   into one chunk update.
2. **Cross-layer routes are real, not accounting.** A read-output Jacobian probe
   reaches all 7 earlier deep-layer write locations in uTTT-MoE and none in
   layer-private TTT-MoE; freezing writes costs 7.98 mnat in the full model.
3. **Routing is what makes a shared pool work.** Without load balancing the busiest
   expert gets 5.9x (124M) / 9.6x (760M) its even share; removing balancing costs
   4.6 RULER points at 124M. `2605.12476` explains why naive balancing is risky:
   router and expert gradients align geometrically, and auxiliary load-balancing
   losses break that coupling, making distinct router directions "nearly three
   times more similar". A parameter-free online K-Means centroid router achieved the
   lowest load imbalance with only a modest perplexity increase in an 11B SMoE.
4. **Hybrids already re-allocate memory by depth.** `2609.33093` shows that when
   full-attention blocks exist, identity recall migrates to the KV layers, so a
   shared workspace must include an addressable component, not only fast weights.

## Candidate mechanism for Rebar

**Shared workspace organ with routed slots.**

- One bounded workspace (e.g. 32-64 slots) visible to every layer; layers keep
  private projections but share the slot contents.
- Slot assignment by deterministic centroid routing (running mean of hidden states
  per slot, cosine top-k) in Rust, plus a tiny learned residual score. No auxiliary
  balancing loss; balancing comes from the assignment geometry.
- Write gating per slot, read gating per layer, and a provenance field per slot so
  the fusion can cite which organ wrote what.
- Keep one or two full-attention-like addressable slots for identity recall
  (see `01-token-addressable-memory`).

Expected effect: **BFCL moderate positive** (multi-step state carried across
depth), **LME small positive** (only with the addressable slots), **training speed
positive** (fewer separate memory updates). Risks: interference when many layers
write one pool, collapse of slots onto frequent patterns, and the fusion learning
to ignore the workspace. Mitigate with write gating, slot usage logs, and the
ablation protocol in `09-fast-weight-attribution`.

## Partial CPU experiment (E2)

`e2_routing.py`: 8 Gaussian clusters in 32 dims, 16 experts, a linear router trained
with cross-entropy to 20%-noisy cluster labels, with Switch-style auxiliary loss
weights {0, 0.01, 0.1, 1.0}, versus k-means centroid routing. Metric: load CV,
max/mean load, purity against true clusters.

Observed: aux=0 gave load CV 1.00, purity 1.000, 8/16 experts used; aux=1.0 gave
CV 0.95, purity 0.997, 16/16 used; centroid routing gave CV 0.83, purity 1.000,
11/16 used. The toy saturates (clusters are trivially separable), so the aux-loss
effect is weak and this experiment is **inconclusive**. It does reproduce the
qualitative fact that a centroid router reaches perfect purity without a balancing
loss. A proper test needs a token stream where cluster identity and expert utility
diverge (see experiments.md).
