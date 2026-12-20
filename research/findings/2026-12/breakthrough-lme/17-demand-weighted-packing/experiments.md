# Experiments

## Prototype: greedy demand pack vs relevance pack

**Purpose.** Test whether packing by marginal demand coverage per token beats packing by retrieval rank at the same token budget.

**Design.**

1. On the 120 judged cases, derive demand slots by rule (finding 04) and mark each saved evidence record with the slots its text can support (type match + entity overlap).
2. Build two packages at the same token budget (e.g., 2k): (A) rank order, (B) greedy marginal coverage per token with a per-source cap of 2.
3. Measure supported-slot count, package size, and whether the gold-bearing record is included.
4. Where the deterministic answer path can re-run on a package, compare answers.

**Metrics.** Slots covered per 1k tokens; gold record included; answer accuracy on the re-runnable subset; number of demands left unsupported.

**Controls.** Same records, shuffled support labels; uniform value per record (reduces to rank-by-cost).

**Leakage.** Support labels come from question/record text only; gold is used only to score.

**Falsifiable prediction.** B covers >= 1.5 more slots per 1k tokens and includes the gold record at least as often as A. If B does not beat A, the demand support estimate is too noisy and the ledger (finding 04) must precede packing.

## Prototype: stopping rule from replay value

**Purpose.** Replace fixed k with a measured marginal value.

**Design.** Using the leave-one-source-out replay from finding 03, estimate the accuracy change from adding one more retrieval round. Stop when the expected gain is below the cost of the tokens. Sweep the cost weight and plot accuracy vs average tokens against fixed k in {3,5,8,12}.

**Metrics.** Accuracy-token Pareto front; average rounds; cases where stopping early loses.

**Falsifiable prediction.** The replay-based rule dominates fixed k on the Pareto front by at least 2 points at equal tokens. If not, retrieval rounds are mostly redundant and the fixed budget is fine.
