# 04 - Process signals are for repair and low budgets; outcome signals win final selection

**Confidence:** medium-high (theory + PRM fusion studies + credit-assignment audit)
**Promise for Rebar:** high - it says what a step checker is for and what it is not for

## Claim

Step-level feedback helps most when the budget is small and the goal is to *localize and repair* a trajectory.
As rollouts grow, an unbiased outcome signal overtakes it, because a biased process model has a non-zero regret
floor that more compute cannot remove. Multiple process signals built differently are complementary and should be
fused, and the most useful step label is assigned in hindsight, from what the full trajectory revealed. But
self-derived step signals from a small policy are close to worthless, so the process signal that works is an
external, deterministic check.

## Cross-paper evidence

- **The Price of Imperfect Process Rewards (2612.01277)** - process feedback has lower minimax regret at small
  budgets and outcome feedback at large ones, with crossover Theta(H^2/b^2) in horizon H and maximum process regret
  b. Under unknown transitions the process learner is stuck at a bias floor, and a hybrid objective's bias is
  proportional to the PRM weight.
- **Understanding Complementarity Among PRMs (2612.19505)** - nine PRMs on one frozen policy and shared pools reach
  similar selection accuracy (.650-.712) but rank differently and place their signal at different steps; all 36
  pairs hold 5.7-10.5 points of headroom above the stronger member. Learned step fusion reaches .730 on MedQA
  (+2.3 over the best member, 95% CI [0.8,3.9]); adapting only the fuser reaches .670 on PubMedQA against .590 for
  the best member, and fusing two math PRMs gives .817 against .804 on MATH-500. The practical rule: build with
  different supervision, average first, then select the fusion on training questions.
- **Duet-PRM (2612.02167)** - factorizing a step reward into *plan reliability* and *step correctness* beats either
  alone. Best-of-8 average 63.4%, closing 14.0% of the majority-to-oracle gap against 7.4% for the strongest
  competing PRM, and the two scores also drive replanning and local step repair during generation.
- **Hindsight Process Reward Modeling (2612.25436)** - labels assigned after seeing the whole trajectory are more
  effective than causal-prefix labels for multi-turn agent RL. Matching the PRM's reading to that labeler (a
  modified attention mask) raises F1 on ALFWorld/ScienceWorld/Endless-Terminal at half the compute of BiPRM; the
  policy gains +11.7 points over sparse reward and +2.6 over BiPRM, and the PRM's agreement with the labeler holds
  as the policy evolves while a causal PRM degrades.
- **CA-VAL (2612.23691)** - among ten self-derived step signals, the best correlates 0.246 with Monte-Carlo step
  advantage and reaches at most 54.5% balanced accuracy on its sign; specialized signals are no better than plain
  likelihood at identifying erroneous steps. End-to-end gains of such methods may come from something other than
  accurate credit assignment.
- **Curse of Corpus (2612.29403)** - step-level AUROC can be dominated by position and corpus shortcuts, so a
  process signal's apparent quality must be tested against text-blind controls before it is trusted.

## Synthesis

Process and outcome signals are not competitors; they answer different questions at different granularities.
The process signal's comparative advantage is *where* an error happened, which is what repair needs. Its weakness
is bias: it is trained on a proxy, so its ordering can be wrong in ways that more samples cannot average away.
The outcome signal has the opposite profile. The strongest practical recipe in this corpus is therefore: fuse
several differently-built process signals for diagnosis, use the outcome to accept or reject the final answer,
and assign step labels in hindsight.

## Applicability to Rebar

Rebar is unusually well placed here because its process checks are exact within their domains:
- plan reliability: the plan compiler's resolved-fraction and stage check (`tool_system/rebar_plan.py`);
- step correctness: exact rational arithmetic (`tools/calculator_cmd.py`), facts-graph hop check
  (`core_py/reason_chain.py`), echo/provenance of field values;
- outcome: the final tool result and the official checker.
Treat them as separate heads (Duet-PRM's split), fuse them for *repair* decisions, and let the outcome decide the final answer. Use hindsight: label a step by whether the final verified answer depended on it, which a deterministic replay can compute exactly.

## Expected gain / risk

- Gain: medium-high on multi-step tool cases (the dependent slice is where repair matters); low on single turns.
- Risk: the exact checks cover only part of the grammar; an unchecked step can be wrong while all checks pass.
- Risk: process scores can be position artifacts (2612.29403); include the position-only control.
- Risk: a process-guided policy can learn to satisfy the checker rather than the task; keep the outcome gate.

## Open questions

- What fraction of Rebar plan steps are covered by at least one exact check?
- Does the plan score predict final success better than the step score, or vice versa?
- Can a hindsight step label be computed from a deterministic replay at acceptable cost?
