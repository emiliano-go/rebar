# Preferences need applicability, not just retrieval

## Claim

A preference can be valid (supported by history) and still not applicable to
the current request. Systems that retrieve preferences by similarity alone
import them into unsuitable contexts, while systems that model the current
setting/topic/target/goal trade recall for precision. The practical fix is an
explicit applicability stage between memory access and response planning that
can apply, restrict, omit, or ask for clarification, plus a presentation layer
that surfaces applicable standing preferences as a labeled block.

## Mechanism

- Separate explicit preferences (stated) from implicit ones (inferred from
  behaviour); attach evidence and scope to each.
- Represent the current context along a few dimensions (setting, topic,
  target, goal) and score each candidate preference for applicability.
- Emit a use-decision per preference: apply / restrict / omit / clarify.
- Render the selected preferences as a standing-rules block at the top of the
  reader context; this is a presentation change, not a storage change.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2612.10557 Setting/Topic/Target/Goal | 756 CUPID instances. Scene-guided retrieval precision 60.24%, F1 56.78% (+20.62 precision, +7.59 F1 over raw memory), lowest cross-context mismatch 3.97%; but recall lower than all alternatives. Current-context identification alone improves precision/recall/F1 modestly. Evidence-based retrieval shows cross-context contamination. |
| 2612.05422 GAPMem | 3 CUPID cases (exploratory): scenario-aware F1 0.8235; evidence-based strict checklist coverage 1.0000; raw + scenario-aware F1 0.3333 -> 0.4667. Authors state it does not validate graph constraints or end-to-end personalization. |
| 2609.09664 PRAGMA | Corrective queries: Event-Correct alignment 2-8 across practical systems; models over-accommodate wrong user assumptions. Two-stage (identify inconsistency, then respond) lifts alignment near-perfect but grounding stays low. |
| 2611.25705 STARK | Insight graph (behavioural signals scored by supporting events) improves LME information extraction by 1.48 judge points and LoCoMo open-domain by 0.93 over SOTA; cross-user transfer +0.7 judge / +3 ROUGE-L at 5% sparsity on LongLaMP. |
| 2611.22179 RAG in a Trenchcoat | Moving standing rules into a labeled top block, with storage/retrieval unchanged, lifts rule-application pass rate 52.6 -> 94.7 (original) and 42.1 -> 78.9 (hardest); a generic summary control gets 40.0 / 66.7. |

## Recurring pattern and effect sizes

- Applicability modeling: +7.6 F1, +20.6 precision (one 756-instance study), at a recall cost.
- Presentation of standing rules: +42 points pass rate (20 scenarios per probe), the largest preference-side effect.
- Profile/insight memory: +0.9 to +1.5 judge points.

## Contradictions and limits

- Applicability filtering and content consistency are separate: the scene-guided system has the lowest mismatch but not the lowest contradiction rate (2612.10557).
- GAPMem is exploratory with 3 cases and should not be weighted like the others.
- The rule-block gain is measured on adversarial probes with a strong reader; its size on LME is unknown.

## Transfer to Rebar

**Organ:** a preference/applicability head over profile memories: scope fields
(setting, topic, target, goal), evidence links, a 4-way use decision, and a
standing-preferences renderer. This directly targets the preference-composition
wall (rubric .70, EM 0): EM is the wrong metric for free-form preference
answers; judge/rubric is.

**Expected LME effect:** preference questions gain from applicability and
presentation; expect judge gains of several points, small EM change (answers
are free-form). BFCL multi-turn may gain when user preferences constrain tool
choice.

**Risks:** over-filtering (coverage loss), preference conflicts, and stale
preferences without valid-time (see finding 06).
