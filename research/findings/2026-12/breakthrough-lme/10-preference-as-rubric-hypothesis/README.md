# Preference answers are rubric synthesis, not memory lookup

## Claim

A preference question ("what should I do given what you know about me?") is not
answered by retrieving one user turn. It asks for a recommendation that
satisfies a set of applicable criteria, some positive and some negative. The
right object is a preference hypothesis - a short, revisable statement of what
the user wants in this setting - plus a rubric plan that the answer must satisfy.
Retrieval supplies evidence for the hypothesis; it does not supply the answer.

## Mechanism

- Applicability is not validity: a preference stored from one setting may not
  apply to another (setting, topic, target, goal). Selection must condition on
  the current scene, not only on similarity.
- PRefine keeps the user's latent preference as a textual hypothesis revised by
  a generate-verify-refine loop over multi-session histories. It outperforms
  memory systems that archive turns, and is the only method that surpasses
  full-history prompting on preference transfer.
- PARL induces preference-aware rubrics from raw user histories and validates
  them against the user's own responses, using a discriminative objective
  between user-authored and model outputs.
- Rubric conditioning helps preference optimization when the rubric is
  instance-specific: rDPO's checklist filtering reached 82.69 macro average vs
  75.82 for outcome-based filtering (and 81.14 base).
- Rubrics are also an attack surface: benchmark-validated rubric edits shifted
  judge preferences and dropped target-domain accuracy by up to 9.5%
  (helpfulness) and 27.9% (harmlessness), and those labels propagate into
  training (RIPD).
- RubricOpt lets the policy revise its own rubric during DPO, with the rubric
  removed at evaluation; incremental gains were mixed, which argues for a
  fixed, audited rubric rather than self-editing at Rebar's scale.
- Rulers shows the reliable recipe: lock a task-level rubric, execute it with
  evidence-grounded judgments, calibrate to human score boundaries.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2604.17886 PRefine | 4,695 instances over 459 multi-session histories; three challenges (recall, induction, transfer); only method to surpass full-history prompting on preference transfer across five LLMs. |
| 2605.31545 PARL | Learns rubrics from raw history; self-validation against user preferences; generalizes across users and tasks. |
| 2604.13029 rDPO | Rubric filtering macro average 82.69 vs 81.14 base vs 75.82 outcome filtering; rubric prompt brings a 30B-A3B judge close to GPT-5.4 on reward benchmarks. |
| 2602.13576 RIPD | Benchmark-compliant rubric edits reduce target accuracy by up to 9.5% (helpfulness) and 27.9% (harmlessness); bias is internalized by downstream training. |
| 2610.29491 RubricOpt | Rubric conditioning can improve over ordinary DPO, but gains/regressions vary by model and dataset; matched continuation shows mixed incremental effect. |
| 2601.08654 Rulers | Fixed rubric + evidence-grounded execution + calibration beats prompt-level scoring under equivalent rubric perturbations. |
| `research/lme_llm_judge/REPORT.md` (20 preference cases) | Independent judge yes 16/20 = .80; local rubric proxy pass 12/20 = .60; mean rubric coverage .525; criteria hit 13/28; local violations 0. Cross-tab: 11 both yes, 1 rubric-pass/judge-no, 5 rubric-fail/judge-yes, 3 both no. |

## Recurring pattern and effect sizes

- Hypothesis-style preference memory beats turn archival on transfer
  (PRefine), while full-history prompting is a strong baseline on recall.
- Rubric-conditioned preference optimization: +7 points over outcome filtering
  in one report, mixed in another.
- Rebar's own preference block: judge says 80% of fragment answers are
  acceptable, but EM is 0 and the rubric proxy accepts only 60%. The judge is
  rewarding topical relevance; the rubric is asking for a recommendation.

## Contradictions and limits

- The local judge and the rubric proxy disagree on 6/20 cases; neither is
  ground truth, and there is no human adjudication.
- RubricOpt's mixed result warns that self-revised rubrics can overfit the
  evaluation set.
- Rubrics can be gamed by style; RIPD shows they can also be manipulated on
  purpose.
- Preference benchmarks (PersonaMem-v2, CUPID) differ from LME's 30 preference
  items; numbers do not transfer directly.

## Transfer to Rebar

Rebar already has a preference profile, slot-based supersession, a
question-conditioned selector, a rubric plan (including the no-positive case), a
grounded composer and a preference judge proxy (`docs/architecture/preference.md`).
The gap is the *answer shape*: 14/30 cases returned a user-turn fragment, 12 of
14 bare quotations, so EM is structurally 0.

**Organ:** a preference answer assembler:

1. Applicability filter: setting, topic, target, goal; drop criteria that do not
   apply and record why.
2. Hypothesis: one sentence "in this setting the user wants X over Y".
3. Rubric: 2-5 positive criteria, at least one negative criterion, each with a
   source span or an explicit "inferred".
4. Compose a direct recommendation, not a quotation.
5. Verify each criterion by citation; if any positive criterion is unmet, revise
   or say what is missing.

**Expected memory from the saved report:** the proxy says 5 cases already have a
rubric-passing answer that the judge accepts; 5 more pass the judge but not the
rubric. A composer that satisfies the rubric should convert several of the
12 rubric-passing fragments into EM-creditable recommendations.

**Risks:** over-personalization from weak preferences; negative criteria can
suppress useful answers; the proxy judge is not the official one.
