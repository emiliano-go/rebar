# Manufacture the pool before ranking it

## Claim

Rebar does not have a candidate pool to select from. On the saved run, the
emitted answer equals a fused candidate value in 3 of 421 rows (0.7%), the
fused stage leaves the answer unchanged (pred equals `before` in 358/421 and
`after` in 366/421), and the gold answer appears in the fused pool in only
17.8% of rows. A selection head, verifier or ranker trained over that pool is
capped at the pool's recall - about 18% EM even with perfect selection - and
cannot see the answer Rebar actually emits. The first organ is a multi-view
answer *generator*; ranking is second.

## Mechanism

- Candidate supply and answer selection are separate levers: a correct answer
  is often already generated while the system reports a wrong one, so
  selection-only changes can gain ~7 points (2608.25937). That presupposes a
  pool that contains the answer.
- When the reader abstains on the chunk, no ranker helps; the first non-empty
  answer is a strong baseline (2609.29828). Pool recall, not ranking, is the
  binding constraint.
- Heterogeneous readings manufacture diversity that one reading cannot
  (DGMA): the views must differ in representation, not merely in rank.
- Composition scaffolds change what reaches the reader at all (MAPE): routing
  to extraction, computation or deliberation is a supply decision.
- Specialist composition depth (sibling `small-models-heads/08`) points the
  same way: more specialists help only when they are composed.
- Source authority is not a substitute for a pool: 117 rows cite a session
  source and every one is a gold session, yet those rows have lower EM (.179
  vs .238) and a lower judge rate (5/21 vs 54/99). Multi-session rows with a
  gold session cited have EM .038. Being in the right session does not yield
  the right value.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| Local probe, 421 fused rows | Answer equals a fused candidate 0.7%; pred equals before/after 358/366; gold in any fused candidate 17.8%. |
| Local probe, gold in pool by type | knowledge-update .243, multi-session .234, single-session-user .238, single-session-assistant .091, temporal .121, preference .000. |
| Local probe, cited session source | 117/500 rows, all gold sessions; EM .179 vs .238 without; independent judge 5/21 vs 54/99; multi-session cited EM .038. |
| 2608.25937 | Frequency + judge selection 63.82 -> 70.82-70.95 when the correct answer is already in the pool. |
| 2609.29828 ChunkRank | No content ranker reliably beats first non-empty answer; abstention on chunks is the cause. |
| 2612.21999 DGMA | Multi-view agreement stratifies error 14.5% vs 70.9%; +5.8 LME. |

## Recurring pattern and effect sizes

- Pool recall is an upper bound on any selector; Rebar's is ~18%.
- Selection-only gains of +7 points exist only where pool recall is high.
- Multi-view reading is the mechanism that raises pool recall without a
  bigger reader.

## Contradictions and limits

- Lexical gold matching in the probe is a lower bound: a paraphrase in the
  pool is counted as absent.
- The 0.7% answer-in-pool number says the answer path is not the fused path;
  it does not say the fused values are useless as features.
- One run, one reader; candidate construction may differ in other
  configurations.
- The cited-session rows are type-confounded (only KU/MS/temporal have them),
  so the EM difference is not a clean authority effect.

## Transfer to Rebar

**Organ:** a `pool` stage before selection. Three views emit answers with
provenance: (a) the verbatim span reader, (b) the claim/ledger record, (c) the
whole-session read. Each returns `{value, span, view, score}` or abstains.
Pool recall (gold among values) is the primary metric, measured before any
ranker. Only when pool recall clears ~50% does the ranker (finding 06) have
headroom.

**Expected effect:** pool recall 18% -> 40-60% with three views, turning a
dead selection path into a live one. The ranker's `+2 to +4` is then on top.

**Risks:** more views cost tokens and can add correlated noise; measure
pairwise error decorrelation (finding 16) before adding a fourth.
