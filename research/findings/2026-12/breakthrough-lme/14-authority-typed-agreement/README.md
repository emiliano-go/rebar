# Agreement must span authority and time, not just representation

## Claim

The decorrelated-readings pattern (finding 01) treats views as symmetric witnesses. They are not. A user-stated fact, an assistant-stated fact, an inferred claim and a model-written summary have different authority, and a record's authority changes with time (superseded, revoked, out of scope). Two low-authority views agreeing is not certification; a high-authority view disagreeing with a low-authority one is not a tie. Agreement should be computed over an authority lattice with an explicit recency/supersession coordinate, and admissibility should be a hard gate rather than a score.

## Mechanism

- Authority is a hard predicate (current, in scope, not revoked, not superseded), separate from utility. A finite penalty on an unnormalized utility can be overwhelmed by a monotone reparameterization; rank-normalized control and hard exclusion cannot. Hard exclusion produced 4.04% balanced construct error vs 19.66% for a tuned finite penalty (sibling `memory-organs/01`).
- Stale-but-active memory is worse than no memory: under a regime reversal, append-only and last-write-wins scored 0.210 against 0.309 for no memory, while revocable evidence memory scored 0.950. Replacing one unrelated statement with an obsolete competing one dropped accuracy from 100% to 44.6% (Qwen2.5-7B).
- Supersession breaks score invariance: a later utterance invalidates an earlier commitment while the earlier record keeps its retrieval score. All revisions stored was not enough (2/37 correct); an explicit state machine reached 100% (2612.28115).
- Composition breaks per-item admission: each artifact can be admissible while the combination violates policy. Track provenance, authority and identity across artifacts (sibling `eval-continual/14`).
- Repositories of leaderboard rows are not audits: the delivered context may omit gold turns entirely (2612.25039).
- In Rebar's own rows, citing a gold session is common in the hardest types and does not raise accuracy: cited-session rows have EM .179 vs .238 and judge 5/21 vs 54/99. Authority at the session level is not authority over the value.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| Sibling `memory-organs/01` | Hard exclusion 4.04% vs 19.66% construct error; stale active memory 0.210 below no-memory 0.309, revocable 0.950; obsolete evidence 100% -> 44.6%; zero-learning "newest wins" resolver 80.25% on conflict items. |
| 2612.28115 MRP | Superseded value served in 46% of eight-relation conversations; all revisions stored but 2/37 correct; explicit state machine 100%. |
| Sibling `eval-continual/14` | Per-item admission passes systems that violate policy in combination; provenance, authority and identity must be tracked across artifacts. |
| 2612.25039 | Leaderboard rows are not an audit; 509 PersonaMem-v2 gold turns absent from one delivered context. |
| Local probe, cited session | 117/500 rows cite an answer session (all gold); EM .179 vs .238; judge 5/21 vs 54/99; multi-session cited EM .038. |
| 2612.21999 DGMA | Agreement between views stratifies error 14.5% vs 70.9%. |

## Recurring pattern and effect sizes

- Hard authority gates: 15.6 points over a tuned penalty in one measurement.
- Stale evidence: can cost more than having no memory at all.
- Supersession state machine: 46% stale service -> near zero.
- Authority-typed agreement is the missing axis of the agreement gate: representation diversity is necessary but not sufficient.

## Contradictions and limits

- Authority labels are themselves uncertain; user-stated is not always correct, and assistant-stated can be the only record.
- The sibling numbers come from other models and benchmarks; they transfer as mechanism, not magnitude.
- Hard exclusion can hide useful evidence when the authority label is wrong; keep a provenance trail and an appeal path.
- Rebar's session-level citation is type-confounded, so it argues against session authority, not against value-level authority.

## Transfer to Rebar

**Organ:** extend the agreement tier map with two coordinates:

1. `authority`: user-stated > assistant-stated > retrieved-verbatim > extracted-fact > summary > inferred.
2. `validity`: current / superseded / revoked / unknown, with the effective date.

Rules: an answer backed only by views of authority <= extracted is not locked; agreement across two summaries is not agreement; a superseded value is excluded even if three views repeat it. The tier becomes `(agreement, min_authority, validity)` and repair routes to the missing authority level rather than to another view.

**Expected effect:** prevents the failure where multiple derived views repeat a stale or inferred value. In the 120-case probe, the local judge's 43 correct accepts are mostly high-authority verbatim answers; the 16 judge-yes/EM-no cases are where authority typing should help.

**Risks:** authority labels may be wrong, and hard exclusion can drop the only correct record; require a provenance trail and an explicit unknown level.
