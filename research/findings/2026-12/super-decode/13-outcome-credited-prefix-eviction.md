# 13 - Outcome-credited prefix eviction

**Second pass. Rank 5. Expected: higher answer-preserving hit rate at fixed capacity; effect largest under memory pressure.**

## Claim
Evict cached prefix pages by their counterfactual contribution to preserving the next answer, not by hit count or recency. A page that is frequently hit but never changes an answer is worth less than a rarely hit page that decides a tool call.

## Cross-domain evidence
- `super-memory` OCM: credit memories by leave-one-out contribution to correct answers, confidence-gated and per-query normalized, instead of access count or similarity.
- Mark Now, Sweep Later (2612.28038): LazySweep prices retained context and stays within 6.8% of the offline optimum; masking cuts cost but halves hit rate.
- Prefix-Cache Thrashing (2612.29390): hit rate is a stability property, not just a cost metric.
- super-decode 05 (prefix admission): capacity split between prefix pages and rows determines throughput; over-reserving KV collapses it.

## New conclusion
Prefix eviction is currently a caching problem (LRU/reuse distance). The memory findings reframe it as a *credit assignment* problem: the unit of value is a preserved answer, not a served token. A counterfactual page value can be approximated cheaply by replaying the next turn with and without the page's session prefix and checking whether the answer changes. Under memory pressure this should beat LRU on the metric that matters (answers preserved per page), while matching it on hit rate.

## Novelty vs prior work
Prefix caches evict by LRU or reuse distance (Premix, MarkNow, Prefix-Cache Thrashing); OCM credits memory items by counterfactual contribution. This applies counterfactual credit to KV page chains with a replay proxy and a confidence gate.

## Mechanism
On eviction pressure, for candidate pages compute `Δ(page) = score(answer | page) - score(answer | without page)` on a small replay set, using the judge or a support-set proxy. Maintain `w(page)` with decay and per-query normalization; gate updates when confidence is low. Evict lowest `w` first, with an exploration bonus. Approximate by grouping pages per session chain (evict a suffix, not a random page).

## Expected effects
- At fixed capacity, preserved-answer hit rate up; raw hit rate may be flat or lower.
- Prefill tokens per preserved answer down.
- CPU: replay is offline; eviction metadata is small. RSS unchanged.

## Falsifiable predictions
1. Under a tight capacity (2000-3000 pages in the local simulation), outcome-credited eviction preserves more answers than LRU at the same hit rate.
2. The gain disappears when the counterfactual Δ is noise (test with shuffled credits) - the null control.
3. Sessions with rejected turns have low-credit pages; evicting them first costs nothing.
4. The effect is small when capacity is ample (6000 pages), because nothing is evicted.

## Implementation sketch and risks
Offline replay over saved sessions, a side table keyed by page chain, an eviction hook. Risks: replay cost, judge noise and feedback loops, overfitting to the 120 labeled cases, and credit that rewards answer templates rather than memories.
