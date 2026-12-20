# Compose answers at atomic-fact level, but keep the clause structure

## Claim

Non-extractive answers should be decomposed into atomic facts for verification
and editing, while the surrounding clause structure is kept so edits can be
mapped back to the original answer. Verifying against the system's own summary
rather than against source spans inflates support; and a verifier with an
explicit "irrelevant -> expand and re-retrieve" action beats a binary
supported/not verdict.

## Mechanism

- Long answers mix several claims with different evidence; a single answer-level
  verdict cannot say which part failed.
- Atomic facts are low-entropy and retrievable; molecular clauses preserve the
  intent and the mapping back to positions.
- Per-fact verification returns supported / irrelevant / contradicted; only
  irrelevant triggers re-retrieval with an expanded query; contradicted facts
  are edited.
- Edits are backtracked into the original answer via the clause-fact relation,
  preserving everything that was not edited.
- Attribution must be checked against original source spans, not against a
  compressed summary that the compressor produced.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2410.16708 ARE | Ablations on NQ: removing atomic facts -23.9% Attr_r and -11.8% Attr_p; removing the edit module -4.2% Attr_r / -2.2% Attr_p; removing re-retrieval on "irrelevant" -8.1% Attr_r / -6% Attr_p; removing molecular clauses improves attribution but costs intent preservation (Pres -32.5% NQ, -30.1% StrategyQA, -35.6% ExpertQA). Mintaka GPT-3.5: ARE Attr_r .716 / Attr_p .807 / Pres .914 vs RARR .646/.06/.850. |
| 2611.15538 QDRAG | Decompose into atomic subquestions to surface implicit entities; rerank to prune distractors; fine-tuning the decomposition sub-skill generalizes better than fine-tuning the end task; 2h vs 28h of feedback cost. |
| 2609.14245 Attribution frontier | Summary-checked unsupported rate 0.17 vs 0.88 against recovered source spans (RECOMP ASQA); declared-span checking is structural (1.00) when no provenance is emitted. |
| 2610.26401 One Fact Many Places | 19.5% of test questions have a strict copy outside gold; 41-56% of correct answers survive masking the gold when a copy exists, but fail when all annotated instances are masked. |
| 2611.38395 ESV | Free-form adjudication by a strong checker beats the structured verification form by 0.6/3.7/9.2 points; the form's value is an interpretable failure label, not accuracy. |

## Recurring pattern and effect sizes

- Atomic-fact verification: +12 to +24 points attribution over answer-level or no-fact verification.
- Keeping clause structure: +30 to +36 points intent preservation at a small attribution cost.
- Source-span verification vs summary verification: unsupported rate rises from 0.17 to 0.88 (RECOMP ASQA).

## Contradictions and limits

- ESV suggests elaborate structured forms can hurt versus free-form adjudication; the distinction is that ARE's structure is for *editing and backtracking*, not for the checker's verdict format.
- Atomic decomposition adds LLM calls and can itself introduce errors; the clause mapping is essential.
- Attr_p-style metrics can be gamed by returning less evidence; pair with Attr_r and intent preservation.

## Transfer to Rebar

**Organ:** a compose-verify-edit loop: decompose the draft into clauses + atomic facts, verify each against source spans with a 3-way verdict, re-retrieve on irrelevant, edit on contradicted, reassemble via clause mapping. Pair with a set-valued evidence view (finding 03) so a fact supported by a copy is credited.

**Expected LME effect:** largest on questions whose answer is a composed sentence (temporal, multi-session, preference). Judge gains expected; EM gains only when the final answer is normalized to the gold form.
**BFCL:** per-argument verification (each argument is an atomic fact) with schema checks.

**Risks:** cost (many calls), decomposition errors, intent drift during editing.
