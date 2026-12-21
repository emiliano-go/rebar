# Contradiction synthesis: each failure becomes a mechanism

The value of a cross-benchmark hybrid is not that it averages components; it is
that one component's failure specifies another's job. This table is the shortest
form of the argument: left column is a measured contradiction, right column is
the mechanism that only exists because of it.

| # | Contradiction (both sides measured) | Mechanism it forces |
|---|---|---|
| S1 | **Agreement is evidence vs agreement is shared error.** Multi-view agreement stratifies error and lifts LME (.268 -> .294 in the earlier organ run; pool recall .178 -> .383 here), but agreement-based signals cannot see a unanimous mistake, and support-multiplicity tiers order by judge accuracy as T1 .59, T2 .74, T0 .40. | **Premise-collapsed witnesses (WAMVA).** Two views that agree because they read the same session count once. Disagreement becomes a query for the separating evidence, not a vote. |
| S2 | **Grounding is verification vs a wrong argument is grounded.** The provenance FSM admits 69.5% of gold args, rejects none of the 109 wrong-args calls, and buys zero calls over baseline; but the tolerant FSM beats the post-hoc copy gate by 8 calls. | **Typed derivations (CCTC).** The certificate must state *how* the value was derived (span, unit, enum, range, default), not merely that bytes came from the text. Contract invariants check the derivation, not the substring. |
| S3 | **Hit rate is value vs hit rate is not value.** LFU has a higher hit rate than LRU and preserves fewer correct answers (.408 vs .473); outcome credit preserves .979 but the shortest-first oracle still reaches .817 with a lower hit rate; scoped restores lose 7.7-10% of hits and remove 100% of stale answers. | **Value per byte per deadline (TCCMF).** Retention is scored by restore-counterfactual answer preservation, discounted by when the consumer needs it; validity is a scope certificate, not a hit counter. |
| S4 | **Speculation helps vs speculation hurts.** Band-major speculation is 3.2x at R=128 before packing and 0.58x after packing; the n-gram copy draft accepts only 0.47 bytes per verify, yet the full CopySpec measured 1.12-1.23x at exact parity. | **Draft only what is exact (EPCD).** Copy and grammar drafts are exact by construction; free-form drafts are not. The freed bandwidth buys margin-gated verification, the one place acceptance is guaranteed. |
| S5 | **Capacity is in width/experts/depth vs capacity there is wasted.** LoopReBar is within +-0.08% PPL, the SGAT pool recovers cosine .665 vs a .842 control, the FFN "middle-heavy" premise is falsified (L0 +2.71 vs L4 +.06 nats), while a zero-parameter RoPE reallocation is -0.54% PPL and a ConvByte stem is -1.64%. | **Reallocate before adding (EPCD).** Spend on measured per-tensor structure and state, not on depth, expert count or a bigger FFN; keep the embedding/head wide (67% of int8 KL). |
| S6 | **Memory gates work vs every gate is a null.** CAG (.2574 vs .2617), VSR (+0.0000), TCEA (identical), CEA (5% coverage), OCM (NDCG +.0031) all fail as filters; AAP improves utility (+.052) while losing EM; JAME shows the triple is measurable; PCR's retrieval works while its certificate does not. | **Route, do not filter (CCSQA).** A certificate level chooses answer/qualify/ask/abstain under a calibrated risk; the weakest failing level routes the next action instead of vetoing the answer. |
| S7 | **EM is the metric vs EM is not the metric.** Judge-yes EM-no is 37/470 in the baseline and 46/470 with multi-view; preference-type rows are EM 0 and judge .70; T2 has the best judge and the worst EM. | **Dual reporting with a commitment target (CCSQA/WAMVA).** Report EM for the benchmark and judge accuracy for the answer, and make the policy's objective explicit. A qualified answer is scored by whether either value is accepted. |

## What the table rules out

- A **stack of filters**: four independent memory gates moved LME down or not at
  all. Composition has to change the *generator*, the *ranking* or the
  *decision*, not add another veto.
- A **support-count certificate**: the same inversion appears in memory (T2 >
  T0) and in tools (C0 anchor < C2 order). Counting agreement or evidence is not
  a certificate.
- A **multiplier story**: f16, row packing and speculation all amortise the
  same weight traffic. Any hybrid that claims their product without measuring
  the regime is double-spending.
- A **bigger backbone**: at 3.08M parameters, loop, MoE and FFN width all
  failed while zero-parameter reallocations succeeded.

## What the table leaves open

- Whether a *learned* premise/adjudication model can be trained on synthetic
  corruptions without benchmark labels and transfer to LME (WAMVA P1, CCSQA P1).
- Whether a contract-typed binder with a synthetic-trained slot ranker reaches
  the 38% text-grounded oracle (CCTC P2).
- Whether deadline scheduling beats outcome credit on a joint memory+KV trace
  (TCCMF P1) - no such trace exists yet.
- Whether f16 and 16-row packing multiply in the bandwidth regime (EPCD P1);
  each is ~3x alone, and the product could be 3x or 6x.
