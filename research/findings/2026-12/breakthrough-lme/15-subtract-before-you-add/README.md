# Subtract before you add

## Claim

When a memory system is wrong, the reflex is to add: a rescue span, a corrective note, an extra retrieval round. The evidence says addition is the weaker move. Label-free content edits to memory lost 3.5-3.9 points at full scale because added material displaced useful retrieved facts (DGMA). Hard exclusion of inadmissible records beat a tuned penalty by 15.6 points (memory-organs). Append-only retention beat overwrite memory by 4.09 points on WebArena Lite (AMBER). Deletion is the right primitive - but only if it is a set-level operation over derivation routes, audited by reconstructability, not a record delete.

## Mechanism

- Retrieval dilution: an added record competes for the same budget; even correct additions can push out the record that answered.
- Hard exclusion is non-compensatory: removing a candidate cannot be outvoted by a high relevance score, while a finite penalty can.
- Stale active memory is worse than no memory: keeping a superseded record "available" actively pollutes the prompt (0.210 vs 0.309 no-memory in the sibling scan).
- Append-only retention is different from deletion: keeping raw history and never overwriting wins, because overwrite must carry every fact through every rewrite. The repair move is to *suppress at read time*, not to rewrite the store.
- Real forgetting is route-complete: a fact is reconstructible from redundant inferential neighbours. Native deletion leaves data in the backing store; retrieval audits falsely report success (Uproot).
- Execution-state unlearning: after a forget request the agent must behave as if it never saw the target; plaintext deletion leaves summaries, plans and KV intact. Instruction-based forgetting collapsed under elicitation (Leak@probes = 1.00), source redaction still acted on a revoked preference in 80% of episodes, and selective replay matched a full reset with up to 9x fewer recomputed tokens.
- In weight space the analogous rule is null-space-preserving edits: edits collapse at hundreds of facts without preserving what must not change (sibling `cross-domain/08`).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2612.21999 DGMA | All tested label-free memory-editing operators lose 3.5-3.9 points at full scale through retrieval dilution; read-access repair gains +5.9 on LoCoMo and +5.8 on LME. |
| Sibling `memory-organs/01` | Hard exclusion 4.04% vs 19.66% construct error; stale active 0.210 vs no memory 0.309 vs revocable 0.950. |
| 2610.07118 AMBER | Append-only memory bank beats trained overwrite memory by 4.09 points average success on WebArena Lite; +4.8 points on tasks solved in 5 runs. |
| 2609.04875 | Memory deletion left leakage unchanged; instruction forgetting Leak@probes = 1.00; source redaction still acted on a revoked preference in 80% of episodes; selective replay indistinguishable from full reset at up to 9x fewer recomputed tokens. |
| 2612.21492 Uproot | Greedy deletion by retrieval rank destroyed a protected record on nearly 1 in 4 requests; Uproot matched completeness and destroyed one; native deletion left data in graph storage on both backends. |
| Sibling `eval-continual/13` | Deletion is a set-level property: cut every derivation route, audit by reconstruction, identity and path coverage. |

## Recurring pattern and effect sizes

- Addition: negative (-3.5 to -3.9) when it competes for context.
- Hard exclusion: +15.6 points over a soft penalty.
- Append-only vs overwrite: +4.1 points.
- Route-complete deletion vs record deletion: the difference between an audit that passes and a fact that is still recoverable.

## Contradictions and limits

- Append-only retention and deletion pull in opposite directions: keep raw evidence, but suppress or revoke what is inadmissible. The resolution is read-time suppression plus store-level revocation, not a single operation.
- Deletion in a memory store is expensive to audit and can destroy protected records; Uproot needed adversarial re-probing.
- The weight-space result is from other models; Rebar's edits are small and deterministic.
- None of this directly raises LME accuracy; it prevents regressions and protects precision.

## Transfer to Rebar

**Two distinct operations, never conflated:**

1. `suppress(span, reason)` at read time: a reversible mask with a provenance note, applied to distractors, superseded values and conflicting records. This is the repair action for the second-opinion gate.
2. `revoke(record)` at store time: a set-level operation that must cut every derivation route (source spans, imprints, merged summaries, cached answers) and pass a reconstruction audit.

**Organ:** a negative-evidence ledger. For each wrong answer, record which source was the negative influence (leave-one-source-out replay, finding 03); suppress those sources in the next read instead of adding a rescue span. Measure precision and cost against the additive baseline.

**Expected effect:** avoids the measured addition penalty and should raise precision on the covered-but-wrong tier (54 cases, 75.9% error in the 120 probe), where the current answer is confidently grounded in a distractor.

**Risks:** suppression can remove the only correct record; require the postcondition that a supported answer still exists after suppression, else fall back to abstention.
