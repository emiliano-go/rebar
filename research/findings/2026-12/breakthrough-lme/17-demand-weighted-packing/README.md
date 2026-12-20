# Pack evidence by marginal demand coverage per token

## Claim

Set-level evidence selection and the typed demand ledger are two halves of one algorithm. If a question is a set of demands, then a record's value is not its relevance but the number of *still-unsupported* demands it supports, and its cost is its tokens. Selection becomes a knapsack: greedily take the record with the highest marginal demand coverage per token, stop when the best remaining ratio falls below the value of abstaining or of another retrieval call. This unifies BFR's requirement decomposition, Vernier's set head + knapsack, and Rebar's source-normalized budget under one objective, and it gives a principled stopping rule that neither relevance top-k nor fixed k provides.

## Mechanism

- Requirement decomposition first: FCA-MS selects a compact subset that jointly covers the question's requirements, then budgeted completion acquires unseen records until the budget is spent (BFR).
- Set-level joint scoring beats pointwise top-k: a bidirectional set head scores the set, and an expected-utility knapsack packs it. Vernier beats a same-family pointwise reranker by 2.6 points on LME-S at fewer prompt tokens, with the knapsack taking 0.22 ms CPU.
- Budget must be normalized to source units, not raw tokens: a long session otherwise consumes the budget of five short ones. The source-normalized budget with a cap of 2-3 per source was a finding of the sibling QA scan.
- Complementary evidence is not redundant evidence: many retrieved records repeat one requirement while another falls below the cutoff. The failure is set-level, and Gold Hit / Turn Hit cannot see it (BFR).
- Evidence recall and answer accuracy rank methods differently, so the packing objective must be evaluated downstream, not by recall alone (CoRA-Bench).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.09348 BFR | LME-S judged 72.4 -> 82.2, Turn Hit 91.4 by requirement-aware composition + budgeted completion. |
| 2611.40954 Vernier (via sibling `qa-retrieval-composition/02`) | Set head + knapsack: LME-M +2.76 at 50-57% fewer tokens; beats a pointwise reranker of the same family by 2.6 points on LME-S average; knapsack 0.22 ms. |
| Sibling `qa-retrieval-composition/03` | Normalize budget to source units; cap 2-3 per source rather than 1; set-valued gold. |
| Sibling `memory-organs/06` | Set-level evidence selection is the remaining structural input after reader-view compilation measured neutral. |
| 2611.10238 CoRA-Bench | 0.993 answer-bearing-turn recall at 64K yet different method rankings between evidence recall and answer accuracy. |
| Local probe, finding 13 | Gold in the fused pool only 17.8%, so packing cannot fix supply; it applies after the pool exists. |

## Recurring pattern and effect sizes

- Requirement-aware selection: +6 to +10 points on LME-S.
- Set-level packing: +2.76 points at half the tokens.
- Budget normalization: avoids source starvation; the measured benefit is in the sibling scan.

## Contradictions and limits

- Gains assume the required records are reachable; packing over a pool with 18% recall is capped.
- Demand support is estimated by an LLM in BFR and BiDE-Mem; Rebar's rules must estimate it deterministically or accept uncertainty.
- Knapsack objectives need calibrated values; a wrong demand decomposition packs the wrong set confidently.
- The token-budget framing ignores position effects (middle-of-context loss), which can matter as much as which records are included.

## Transfer to Rebar

**Organ:** `pack(demands, records, budget)` in `consumer_plan_exec`:

1. Each record declares `supports(demand_ids)`, `tokens`, `authority`, `validity`.
2. Drop inadmissible records (authority gate, finding 14).
3. Greedy by `marginal_coverage / tokens`, with a per-source cap of 2-3.
4. Stop when the best ratio < `lambda`, where `lambda` is the marginal value of another retrieval round (measured from replay, finding 03) or of abstaining.
5. Order the packed set by demand, not by rank, so the reader sees one block per demand.

**Expected effect:** more demands covered at the same tokens, and an explicit reason for every record in the package. On the 120 probe, 54 covered-but-wrong cases are exactly the ones where a demand-weighted pack could replace redundant same-session records with a missing complementary one.

**Risks:** demand support errors; greedy is not optimal but is explainable; per-source caps can exclude a needed second span from one session.
