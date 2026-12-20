# Sources - 10 budget as signal and confound

## arXiv:2611.26172 - Budget Internalization: Fixed-Budget RLVR Trades Test-Time Scaling for In-Budget Accuracy (2026-11)
https://arxiv.org/abs/2611.26172
- "We find that this cap changes model behavior, not only training cost. After training, models use few additional tokens beyond the training budget. They outperform the base models near that budget, but their accuracy stops improving and falls below the base model at larger budgets." (Abstract)
- "For Qwen3.5-4B trained with a 4k rollout cap, the model moves from a large gain over the base model at the matching evaluation budget to a large deficit when given more tokens (4K: +34.8 pp; 64K: -30.2 pp, averaged over three training seeds)." (Results)
- "Across all six checkpoints, gains over the base model range from +11.7 to +46.7 pp at the training cap, while deficits at the largest evaluation budget shown for each model range from -17.2 to -35.0 pp." (Results)
- "Nemotron shows a smaller in-budget effect: its 2k-trained checkpoint gains only 2K: +0.6 pp, but it then saturates at 49.4% while the base model reaches 60.0% at 16k (16K: -10.6 pp)." (Results)
- "Increasing the penalty preserves more high-budget accuracy but reduces the in-budget gain (beta = 0.01: 8K: +23.2 pp; 64K: -8.6 pp)." (Ablations)

## arXiv:2609.38699 - Budget Boundary Effects in Test-Time Mathematical Reasoning (2026-09)
https://arxiv.org/abs/2609.38699
- "A cumulative token cap can fall inside a mathematical derivation, forcing a test-time controller to choose between stopping at the cap (strict) and allowing the current attempt to finish (advisory)." (Abstract)
- "In low, advisory 4k achieves 50.13% at 7,485 mean tokens, exceeding strict 8k's 46.96% at 7,940 tokens." (Results)
- "In high, advisory 4k achieves 61.58% at 18,729 tokens: 14.38 pp above strict 16k at 16,000 tokens, and 0.42 pp below strict 32k's 62.00% at 31,867 tokens, using 58.77% of its mean cost." (Results)
- "Third, increased candidate coverage does not guarantee higher answer accuracy: a log-probability selector loses accuracy while coverage rises, including after a source-grade consistency repair." (Abstract)
- "Same-cap majority-accuracy differences shrink below 1.3 percentage points at 32k." (Results)
- "Budget curves should jointly state the cap, realized cost, eligible candidates, stopping rule and selector information." (Abstract)

## arXiv:2602.03814 - Conformal Thinking: Risk Control for Reasoning on a Compute Budget (2026-02)
https://arxiv.org/abs/2602.03814
- "We re-frame the budget setting problem as risk control, limiting the error rate while minimizing compute." (Abstract)
- "Our framework introduces an upper threshold that stops reasoning when the model is confident (risking incorrect output) and a novel parametric lower threshold that preemptively stops unsolvable instances (risking premature stoppage)." (Abstract)
- "Given a target risk and a validation set, we use distribution-free risk control to optimally specify these stopping mechanisms." (Abstract)
- "Empirical results across diverse reasoning tasks and models demonstrate the effectiveness of our risk control approach, demonstrating computational efficiency gains from the lower threshold and ensemble stopping mechanisms, all while adhering to the user-specified risk target." (Abstract)

## arXiv:2609.03436 - It's the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories (2026-09)
https://arxiv.org/abs/2609.03436
- "Applied to 178 problem-model cells (89 MATH problems x two small open models, an outcome-blind but difficulty-targeted cohort), exactly 1 of 178 cells survives as prefix-limited." (Abstract)
- "Wherever the matched budget lies inside the restart grid, continuing the model's own prefix beats restarting (9 of 9) - predominantly compute compression rather than expanded reachability." (Abstract)
- "A trace-blind difficulty proxy reaches AUROC 0.873 on 192K DeepSeek-R1 generations - inside the published probe range - and a closely matched reconstruction of the closest published early-window positive recovers a comparable pooled result (0.849) while within problem it is statistically indistinguishable from chance at all ten anchors (0.496 at t=4)." (Abstract)
