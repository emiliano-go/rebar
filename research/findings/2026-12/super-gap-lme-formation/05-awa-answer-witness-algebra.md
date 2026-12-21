# 05 - AWA: Answer-Witness Algebra for absence and preference

## Claim

Absence and preference are not failed lookups. They are answer acts whose
correct output is a **witness structure**: for absence, the nearest mention and
what is missing (`asked entity E is absent; X was mentioned instead`); for
preference, a set of positive and negative criteria with the profile evidence
that supports each. Rendering that structure in the benchmark's answer style is
the difference between "no answer" and a credited answer.

## The wall it targets

From 500 saved rows:

| Block | n | current | Why |
|---|---|---|---|
| abstention golds | 29 | EM 0, judge 0, 10/29 abstained | the system either answers wrongly (19) or emits a bare refusal, while the gold names the missing entity and the nearest mention |
| preference | 30 | EM 0, judge 21/30 | the gold is a rubric sentence with positive and negative criteria; the system returns a user-turn fragment |

Together this is 59/500 = 11.8% of the benchmark at essentially zero EM. The
preference block already has judge credit, so the gain there is EM-shaped
output, not new knowledge.

## Mechanism

**Absence witness.** Parse the asked entity `E` and attribute `a` from the
question. Search the evidence for `E`: if absent, find the nearest mention `M`
by entity similarity within the same type; emit the benchmark-shaped response
naming `M` and the missing `E`. If `E` is present but `a` is absent, name the
attribute, not the entity. If both are present but conflicting, emit a qualified
answer (super-memory AAP).

**Preference witness.** Mine profile features from the history (activities,
tools, constraints, dislikes, goals) with evidence links. Select the features
that the question's setting/topic/target makes applicable. Build a criterion
plan with at least one positive and one negative criterion (the golds average
2.53 criteria, 58 words). Realize the plan under a template grammar that states
preference, reason, and applicability; verify that every criterion has a profile
link and that no criterion is contradicted by a later turn.

## Novelty versus specific prior work

| Prior | What it does | AWA adds |
|---|---|---|
| Sibling finding 10 (preference as rubric hypothesis) | staged profile -> selection -> rubric plan -> composer, 23/30 under a proxy judge | the **negative criterion** as a required slot, evidence links per criterion, and an applicability check; measured against the real judge's 21/30 baseline |
| Super-memory AAP (3.5) | answer/update/qualify/abstain with preconditions | the absence witness is a *content* schema, not just an action label |
| PARL (2605.31545), PRefine (2604.17886), HabitusMem (2611.25855) | rubric induction and belief memory for preferences | a CPU-only deterministic plan and a coverage check, no training |
| consumer_preference / preference_plan (engine) | existing preference path | AWA is a measured extension (negative criteria + witness), not a new module |

## Expected LME effect

- Preference: EM 0 -> .10-.20 if the rubric renders in a gold-like form; judge
  21 -> 24-27.
- Absence: EM 0 -> .05-.12 if the witness template matches the gold's shape;
  the larger gain is judge credit for correct abstention (0 -> 10-20 of 29).
- Overall: +1.5 to +4 EM, +2 to +4 judge. This is the smallest of the four
  candidates in EM terms and the most certain in judge terms.

## Falsifiable predictions

1. Adding a negative-criterion slot raises proxy-judge coverage from 23/30 to
   >= 26/30 on the preference block without lowering precision.
2. Among the abstention golds whose question parses to an entity (15/29 in a
   first probe), the asked entity is absent from the evidence in >= 8. The
   probe found it present in 13 of all 29 and unparsed in 14, so entity absence
   is not yet the majority: if the parsed subset does not show absence, the
   witness schema must be attribute-first.
3. A witness-shaped refusal scores higher than a bare refusal on the judge for
   >= 60% of abstention golds.

## Prototype evidence

- Preference rubric pipeline: prior sibling work reaches 23/30 under a
  deterministic proxy judge, 24/30 with oracle selection (recorded in memory,
  `architecture:lme`).
- Absence probe (this session, 29 abstain golds): asked entity present in 13,
  absent in 16 (14 questions had no parseable entity); the gold's witness entity
  is present in the evidence for 11 of the 15 golds that name one. So the
  witness is usually grounded, but entity parsing from the question is the
  weak link.
- No renderer was run; the template grammar is specified.

## Risks

- EM on preference is structurally hard: the rubric is long and free-form. The
  honest target is judge credit plus a short canonical form of the criteria.
- The judge may reward verbosity; report length-matched comparisons.
- The absence template can be gamed into generic refusals; the witness must be
  specific (named entity) and checked against the evidence.
