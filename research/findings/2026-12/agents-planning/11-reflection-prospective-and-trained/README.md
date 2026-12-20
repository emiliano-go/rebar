# 11 - Reflection must be prospective or evidence-grounded, and it must be trained

**Claim.** "Reflect on your mistake and try again" is the weakest form of reflection in the literature. It helps only when (i) the reflection happens *before* an irreversible action, or (ii) it is grounded in a verified error signal and treated as an explicit, trained action (`Reflect -> Call -> Final`) rather than free-form self-critique. Pure retrospective self-critique tends to repeat the same misconception, and reflection learned in one domain can transfer negatively to another.

## Cross-paper evidence

- **MAR (2512.20845, 2025-12).** A replication of Reflexion finds that single-agent self-reflection repeats earlier misconceptions and reinforces confirmation bias on difficult examples: the same model acts, judges and reflects. MAR replaces it with persona-diverse critics plus a judge that synthesises a unified reflection, separating acting / diagnosing / critiquing / aggregating. HotPotQA EM **44 -> 47**; HumanEval pass@1 **76.4 -> 82.6**. Reflexion itself lifts GPT-3.5 HumanEval 67.1 -> 76.4, so the baseline is real and the extra +6.2 comes from diversified critique.
- **PreFlect (2602.07187, 2026-02).** Moves reflection from retrospective to *prospective*: critique and refine the plan before execution, using planning-error patterns distilled from historical trajectories, plus dynamic re-planning on deviation. GAIA **58.18% (GPT-4.1) / 59.39% (Gemini-2.5-pro)**, +17.14% / +11.68% average over baselines; Level 3 +14.29% average. Removing prospective reflection drops Level 3 from **38.46% to 23.08%**. Cost $54.48 vs Smolagents $46.31 (+17.64%), far below HAL $74.19 / HF-ODR $109.88 at lower accuracy.
- **Agent-Reflex (2610.17953, 2026-10).** Trains reflection under realistic noise: mine matched success-failure pairs from perturbed tool feedback, turn them into reflective SFT, then combine agentic RL with reflection-guided on-policy distillation. Qwen3-8B: **58.6 overall** on five long-horizon tool-use benchmarks and **29.1 on AgentNoiseBench** (NoisyAgent-8B 25.9); tau2 62.1 vs EnvScaler 54.6; ACEBench 78.0 vs 52.0; VitaBench 17.5 vs Reflexion-8B 6.8. Derailed rollouts **28.5% vs 44.8% (EnvScaler) and 56.1% (backbone)**. Ablation: the skill library alone is insufficient; the token-level reflection signal is what trains the behaviour.
- **Failure makes the agent stronger (2509.18847, 2025-09).** Makes `Reflect -> Call -> Final` an explicit trainable action with a multi-dimensional tool-calling reward (format executability, tool-name accuracy, parameter correctness, semantic consistency) on a DAPO+GSPO objective, and releases Tool-Reflection-Bench. Repair@1/3/5: Llama-3.1-8B **0.7/5.1/6.8 -> 4.7/20.5/26.4**; Qwen2.5-7B 2.4/6.1/8.0 -> 9.3/10.3/11.4; Qwen3-4B 9.6/10.6/10.6 -> 14.9/18.5/19.5. BFCL v3 multi-turn overall (Qwen2.5-7B): DAPO 13.75, GSPO 13.25, this method **14.88**. Open baselines are weak at one try (Repair@1 <= 9.6%).
- **Agentic On-Policy Distillation (2611.19244, 2026-11).** A caution on where reflection/adaptation data comes from: ALFWorld-domain on-policy distillation drops tau2 accuracy from **41.5% to 6.6%**, with dependency violations in **55.8%** of ALF student trajectories vs 0.50% for the base. Selective distillation retaining the top 95% of positions raises tau2 from 11.5% to 29.9% with a source-domain trade-off.

## Recurring pattern

- **Reflection needs a critic that is not the actor.** MAR's personas, Agent-Reflex's mined failure pairs, and PreFlect's distilled planning errors all inject information the actor did not have.
- **Timing matters.** Prospective reflection prevents irreversible mistakes; retrospective reflection can only repair.
- **Grounding matters more than eloquence.** A verified postcondition failure is a better reflection trigger than a vague "something went wrong".
- **Train the behaviour.** Prompt-only reflection is weak; explicit `Reflect` actions with rewards move repair rates by 2-4x.
- **Domain match matters.** Negative transfer is large and measurable.

## Contradictions and failure modes

- **Self-critique can reinforce errors.** Reflexion's replication is the clean statement: the same model repeats its misconception.
- **More reflection can cost more than it saves.** PreFlect's +17.64% cost is only justified by its accuracy gain; a reflection loop without a stopping rule burns budget.
- **Reflection on noisy feedback can teach the wrong lesson.** Agent-Reflex exists because clean-feedback training does not transfer to noisy MCP tools.
- **Cross-domain transfer can be catastrophic.** 41.5 -> 6.6 in the OPD case.

## Applicability to Rebar

1. **Reflect at plan boundaries, before irreversible actions.** In the plan ledger, a `reflect` node runs before `commit`/external write, not after.
2. **Use deterministic evidence as the trigger.** A failed postcondition, a schema mismatch, or a contradiction in the fact ledger is a reflection trigger; low confidence is not.
3. **Typed reflection record.** `{diagnosis, error_kind, responsible_node, admissible_repairs, expected_cost}`. This feeds the recovery router (finding 05) instead of producing prose that the 3.08M model must re-parse.
4. **Train it as an action if at all.** Rebar's tiny model benefits more from a structured `reflect` token/step with a reward on repair success than from a longer "think about it" prompt.
5. **Isolate the critic.** A verifier context without the actor's conversation history avoids the echo chamber (MAR's result).
6. **Match the domain.** Do not reuse a reflection skill learned on one tool family for another without an evaluation; the OPD negative transfer is the warning.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +3 pp | +8 pp | trained reflect-repair |
| BFCL non-live | ~39.5% | +1 pp | +3 pp | error grounding |
| Overall BFCL v3 | ~24.5% | +1 pp | +3 pp | section means |
| LME | ~24.9 EM | 0 | +0.4 EM | plan-boundary checks |
| Cost | - | -5% | -15% | fewer wasted loops |

## Risk

- **Reflection loop.** Cap reflections per node and require a new fact or a changed plan to continue.
- **Critic echo.** If the critic sees the actor's history, it repeats the actor's reasoning; isolate it.
- **Overfitting to clean feedback.** Train and evaluate with noisy tool responses, not only clean ones.
