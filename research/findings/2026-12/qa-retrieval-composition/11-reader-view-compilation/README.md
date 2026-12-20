# Same evidence, different rendering: compile an answer-ready reader view

## Claim

Once evidence is selected, how it is presented to the reader is a separate and
large design variable. Identical retrieved sources scored 57.01 vs 80.52 judge
depending on whether the reader saw a single representative claim, the raw
packet, or the full claim bundle. Moving standing rules into a labeled block at
the top lifted rule application from 52.6 to 94.7 with storage and retrieval
unchanged. Distilled summaries can improve utilization over raw sessions
(17 -> 86 grounding) but can also launder attribution if the reader cannot
see which source supports which claim. Rebar should treat reader-view
compilation as its own organ, not as prompt formatting.

## Mechanism

- The reader has a limited attention budget; irrelevant tokens dilute it
  ("lost in the middle"), and implicit requirements are missed.
- A compiled view: (1) puts standing rules/preferences first in a labeled block,
  (2) groups claims by source with stable IDs, (3) keeps relations and
  qualifiers around each answer value, (4) stamps dates per unit, (5) states
  explicitly when no evidence exists.
- Compression is not free: a summary that drops provenance makes citation
  scores look better while grounding gets worse.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.23313 MemCompile | At identical packet recall 85.50%: representative claim judge 57.01 / F1 40.68; raw SourcePacket 75.32 / 53.00; full claim bundle 80.52 / 55.94. |
| 2611.22179 RAG in a Trenchcoat | Rule retrieved in all 20 RA+ scenarios and present as raw text in 12/13 failures; one call extracting standing instructions into a top block: 52.6 -> 94.7 (original) and 42.1 -> 78.9 (hardest); generic-summary control 40.0 / 66.7. |
| 2609.09664 PRAGMA | Oracle-Session (gold sessions) 17 grounding vs Oracle-Summary 86 on Trajectory-Align; alignment 78 vs 99. |
| 2609.07093 MemLoc | QA judge LME-S: evidence-only 56.60; +MMR 65.60; +Extract 66.00; +Extract+Rerank 66.60; +ID Cue 67.20. |
| 2609.14245 Attribution frontier | RECOMP at nominal 0.25: citation precision 0.86 against its summaries vs 0.12 against source spans; unsupported claim rate 0.17 (summary check) vs 0.88 (recovered-source check). |
| 2611.40954 Vernier | Session dates omitted: up to -2.74 pp; turns rendered chronologically. |

## Recurring pattern and effect sizes

- Rendering effects: +3 to +42 points, often larger than retrieval changes.
- Claim bundle vs single claim: +23.5 judge points at fixed recall.
- Standing-rule block: +42 points on rule application.
- Summary vs raw session: +69 grounding points when the summary is the only way the reader can digest the evidence, but -0.74 citation precision against sources.

## Contradictions and limits

- Raw is not always best: raw packets beat summaries on citation grounding, but
  distilled summaries beat raw sessions on personalized-guidance grounding. The
  difference is whether the summary preserves task-relevant structure and
  provenance.
- The rule-block probe uses 20 scenarios per probe; one scenario = 5 points.
- Reader-view effects are reader-specific; Rebar's reader may differ.

## Transfer to Rebar

**Organ:** a `reader_view` compiler between packing and generation:
`[standing rules/preferences] [per-source evidence blocks with id, date, claim bundle] [explicit no-evidence note] [question restatement]`.
Keep IDs for citation, keep dates per message, and never replace a source block
with a summary unless the summary retains source IDs.

**Expected LME effect:** this is the most promising answer-side organ. If Rebar's
reader is currently given raw retrieved turns, the claim-bundle + standing-rules
changes could plausibly recover 5-15 judge points on preference, multi-session
and temporal categories. EM gains will be smaller.

**Risks:** over-compression, lost provenance, prompt-length growth, and
overfitting the view to LME's answer style.
