# Sources for 04-process-vs-outcome-signals

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.01277 | The Price of Imperfect Process Rewards: Bias Floors and Finite-Budget Reversals | 2026-12-01 | https://arxiv.org/abs/2612.01277 |
| 2612.19505 | Understanding Complementarity Among Process Reward Models | 2026-12-11 | https://arxiv.org/abs/2612.19505 |
| 2612.02167 | Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models | 2026-12-01 | https://arxiv.org/abs/2612.02167 |
| 2612.25436 | Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents | 2026-12-15 | https://arxiv.org/abs/2612.25436 |
| 2612.23691 | CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals? | 2026-12-14 | https://arxiv.org/abs/2612.23691 |
| 2612.29403 | Curse of Corpus: Do Models Reason Beyond Counting and Composition? | 2026-12-17 | https://arxiv.org/abs/2612.29403 |

## Exact quoted numbers

**2612.19505 PRM complementarity**
- Abstract: "The PRMs reach similar selection accuracy but behave differently in how they rank candidates ... and they are complementary, erring on substantially different questions."
- Abstract: "all 36 pairs hold 5.7 to 10.5 points of headroom above their stronger member."
- Abstract: "learned step-level fusion of the Correctness and Progress PRMs performs best, reaching 0.730 accuracy, 2.3 points above the stronger member (95% CI [0.8,3.9])."
- Abstract: "adapting only the fuser reaches 0.670 on PubMedQA, versus 0.590 for the stronger member ... on MATH-500, fusing two public math PRMs reaches 0.817 versus 0.804."
- Abstract: "build PRMs with different supervision, average them first, and select the pair and fusion method on training questions."

**2612.02167 Duet-PRM**
- Abstract: "Duet-PRM achieves the highest average Best-of-8 accuracy of 63.4% among the evaluated PRMs, closing 14.0% of the remaining gap between majority voting and oracle accuracy, nearly twice the 7.4% achieved by the strongest competing PRM."
- Abstract: "we further use the two scores to guide replanning and local step repair during generation, improving final-answer accuracy on trajectories with accepted interventions."

**2612.25436 Hindsight PRM**
- Abstract: "process rewards are more effective for RL when labeled in hindsight by observing the full trajectory."
- Abstract: "the policy trained with rewards provided by HPRM achieves an average success rate improvement of 11.7 percentage points over sparse rewards and 2.6 percentage points over BiPRM."
- Abstract: "HPRM maintains better agreement with the labeler as the policy evolves during RL training, whereas Causal PRM becomes increasingly unreliable."

**2612.01277 Price of Imperfect Process Rewards**
- Abstract: "process feedback has lower minimax regret at small positive budgets, while outcome feedback has lower minimax regret at large budgets."
- Abstract: "the crossover budget scales as Theta(H^2/b^2)."

## Notes on reliability

- 2612.19505 evaluates on medical multiple-choice and two math PRM pools; the fusion gains are a few points with
  wide confidence intervals.
- 2612.02167's labels are automated from multiple executions, so the plan score inherits the executor's failure modes.
- 2612.25436's hindsight labeler is a strong external model (Gemini-3.5-Flash); Rebar has no equivalent judge, but a
  deterministic replay can supply the hindsight signal for verified turns.
- 2612.01277 is asymptotic theory; the constants are not calibrated to LLM training.
