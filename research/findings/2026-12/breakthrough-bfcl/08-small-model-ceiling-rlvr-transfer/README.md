# The small-model evidence says: externalize competence into rules; RLVR is for models that already succeed sometimes

**Claim.** Every training lever in the 2026 tool-use literature assumes a model
large enough to occasionally solve a multi-turn task and to receive a mixed
reward group. A 3.08M byte-level model is far below the smallest model studied
(0.8B), and the controlled small-model result is that notes and retrieval teach
almost nothing to a model that cannot already solve the task - only fine-tuning
does, and its benchmark gains shrink sharply. At 3M, the transferable levers are
rules, not RL.

## Mechanism

- RLVR needs reward disagreement within a rollout group; all-fail groups give
  zero advantage (the same problem GRPO curricula attack by replaying a
  successful prefix).
- Small models have a competence floor: the skill must exist before practice
  helps.
- At fixed tiny scale, capacity is better spent externalizing structure
  (planning, state, validation) than fitting it.

## Evidence

- [2612.28037] Six small models (0.8-1.7B) practising 1,200 multi-turn BFCL-tool
  tasks with perfect feedback: three that could not already solve a multi-turn
  task learned almost nothing from self-written notes or retrieved examples,
  but fine-tuning taught them. Of the rest, LFM2.5-1.2B learned most reliably
  and Qwen3.5-0.8B most. Only fine-tuning taught much; gains up to 56 points on
  practice-like tasks shrank sharply on the benchmark.
- [2610.07816] StepGate: a Qwen2.5-1.5B local controller with step-level
  escalation to 7B reaches 69.0% multi-turn trajectory success at 30% cloud
  actions, versus 48.0% local-only, 60.0% random escalation, 57.0% query-level
  routing; strong-only is 82.0%. The gap between 48 and 82 is the small-model
  ceiling, and escalation buys back 21 points.
- [2610.18459] SeTPO: selective teacher guidance with bidirectional KL improves
  SLM tool learning on BFCL-v4 and API-Bank - distillation-shaped, not
  outcome-RL.
- [2611.38108] StateForge-4B: 27.25 BFCL-v3 multi-turn after SFT + RL.
- [2610.16867] Davinci-Tool-30B: 30.4 -> 62.8 BFCL v4 multi-turn.
- [2608.13179] CREST: 52.0% average BFCL v3 with Qwen3-4B using hierarchical
  verifier-anchored credit.
- [2611.16304] StateAlign-8B: 45.5 -> 55.2 BFCL v4 multi-turn.
- [2612.11826] 1B -> 70B raises single-turn AST 75.0 -> 96.2 but lowers
  enterprise irrelevance 67.3 -> 40.38 and leaves missing-parameter abstention
  at 14.50%: scale is not monotone across sections.

## Why it matters for Rebar

The 80% target is arithmetically out of reach with multi-turn capped at the best
documented 4B result (27): even with non-live and live at 100 the overall is
75.7. It is reachable only if the harness itself supplies multi-turn state
tracking and live-API grounding, or if the model class changes. Within this
environment (no training, CPU only), the harness path is the only one that can
move the score at all.

## What transfers to 3M Rebar+rules, what does not

- Transfers: externalizing planning/state/validation into rules; a step-level
  escalation *inside* the rules layer (try deterministic resolution first, fall
  back to the model only for residual slots).
- Does not transfer: GRPO/RLVR, curriculum-guided starts, privileged traces,
  teacher KL, LoRA - all require training and a model that sometimes succeeds.
- If training were ever allowed: distillation from a stronger tool-calling
  teacher on verified trajectories is the best-evidenced route (SeTPO, OPD,
  ToolWeave), not outcome RL.

**Confidence:** high. **Effort:** S (decision), L (any training).
