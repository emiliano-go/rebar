# Experiments for 14-reasoning-organ-blueprint

## Goal

Sequence the blueprint so that each component is measured before the next is built, with a paired benchmark and a
stop rule.

## Design

One factor at a time, each behind a flag, on the composed probe (133 cases) and the 400-case BFCL subset:

| Stage | Change | Gate to keep it |
|---|---|---|
| 0 | Step ledger rendered into the prompt, rules only | no regression on battery; plan steps fewer or equal |
| 1 | Verifier bus (all exact checks, refutation only) | accepted-wrong rate falls; no accuracy loss |
| 2 | Required-call set from the registry | BFCL missing-call category improves |
| 3 | Argument provenance ledger | hallucinated argument rate falls |
| 4 | `accept_head` / `repair_head` / `stop_head` | beats rules on paired cases; step count falls |
| 5 | Semantic plan keys + counterfactual retry priority | duplicate retries fall; accuracy flat or better |
| 6 | Recovery curriculum | multi-turn completion rises |
| 7 | Byte-clock distillation | BPB falls; LME-style reading rises without a format gain |
| 8 | LoRA/OPD | only if stage 6 is below the competence floor |
| 9 | RLVR | only if pass@16 >> pass@1 and mixed groups exist |

Each stage: >=3 seeds for sampled arms, paired McNemar with BH, report calls and steps, and a full evaluation card
(finding 13).

## Procedure

1. Run stage 0 and 1 first; they need no training and are the cheapest.
2. Freeze the gate thresholds before looking at test results.
3. After each stage, re-run the battery, abstention and BFCL suites; a regression reverts the stage.
4. Stop adding stages when two consecutive ones fail their gate.

## Controls and leakage

- Held-out cases by problem; no BFCL question in trace SFT.
- Same tool budget per arm; report calls when it differs.
- Heads trained on a by-problem split, validated on another, tested on a third.
- No gold answer in the ledger or in the semantic key.
- Two judge families for any judge-scored metric.

## Cheap CPU pre-check

Stage 0-1 can be evaluated with the current organ binary and no training: render the ledger, run the exact checks, and compare the 133-case probe and battery. If the ledger alone changes nothing and the bus never refutes a step that the rules would have accepted, the blueprint's first two stages are already satisfied by the current code and the effort should move to stage 3 (arguments).

## Expected gain / risk

- Gain: stages 0-3 are low risk and target the largest funnel losses; stages 4-5 are the novel heads; stages 7-9 are conditional.
- Risk: too many knobs; enforce one flag per stage and delete failures.
- Risk: the probe is small; a stage that only helps a handful of cases is not worth a permanent code path.

## Expected outcome

Stages 0-3 should clear their gates if the funnel analysis is right; stage 4 is a coin flip at 3M; stages 8-9 are unlikely to clear and should be abandoned quickly if they do not.
