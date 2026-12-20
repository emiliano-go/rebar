# Route by geometry, not by auxiliary pressure

Status: synthesis of 2 papers + 1 partial CPU experiment.
Themes: mixture-of-experts, routing, scaling.

## Cross-paper findings

1. **Router and expert are geometrically coupled.** `2605.12476` shows that for each
   token the router weights of the selected expert and that expert's input-side
   weights receive gradients along the same input direction, differing only in
   scalar coefficients. Matched router-expert pairs therefore accumulate the same
   routed-token history; in an 11B SMoE trained for ~50B tokens, higher router
   scores predict stronger expert neuron preactivations.
2. **Auxiliary load balancing breaks that coupling.** The auxiliary loss sends
   input-directed gradients to every router weight on every token, so distinct
   router directions become "nearly three times more similar". Balancing fixes
   collapse but erodes specialization.
3. **A parameter-free centroid router recovers much of the geometry.** Online
   K-Means per expert (running mean of routed hidden states, cosine assignment)
   achieves the lowest load imbalance with only a modest perplexity increase on the
   11B setup, compared with auxiliary-loss and loss-free balancing.
4. **But load balancing is still necessary in shared-memory designs.**
   `2610.05484` reports the busiest expert at 5.9x/9.6x its even share without
   balancing, and a 4.6 RULER point cost at 124M when it is removed. The resolution
   is that balancing should come from assignment geometry and capacity, not from a
   gradient penalty that homogenizes router directions.

## Candidate mechanism for Rebar

**Centroid routing organ (deterministic Rust).**
- Each expert/slot keeps a running centroid of the hidden states assigned to it
  (exponential moving average, stored as fixed-point).
- Assignment: cosine similarity top-k, with a capacity cap per slot and a
  deterministic tie-break (stable hash of the token position).
- A small learned residual score may break ties, but the centroid term is not
  trained by an auxiliary loss.
- Log assignment entropy and centroid drift; if a centroid collapses, reset it to
  the furthest token (k-means++ style) rather than adding a balancing loss.

Expected effect: **small positive** on effective capacity and training stability,
**neutral to positive** on BFCL (tool selection may benefit from specialized
slots). Risks: centroid staleness under distribution shift, and deterministic
routing interacting badly with batching - but Rebar is small and CPU-served, so a
stable tie-break is affordable.

## Executed CPU experiment (E2, partial)
See experiments.md. The toy is too easy to discriminate aux-loss effects; the
centroid router reached perfect purity with lower load CV. Treat as weak evidence.
